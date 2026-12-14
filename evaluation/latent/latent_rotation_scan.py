"""Change of the latent of ImmuVis-768 under a rotation and a flip of the input, tile by tile
(fig:latent-rotation-examples).

Question: on which tissue does the latent of ImmuVis-768 change most and least when the input tile is rotated by
90 degrees or flipped horizontally, and does the change reach the spatial mean (what the clinical probe and the
cell-typing readout use)? "mean" columns are the mean over these two transformations.

Unit = 128-px tile on a centred grid of the image (cords: 5 x 5 tiles = 640 px; danenberg: the largest centred
n x n grid that fits, n >= 3). Each tile and its transformed copies are encoded; the latent of a transformed tile
is transformed back as a scalar map (np.rot90 / flip on the 8 x 8 grid, channels kept) and compared with the
latent of the original tile.

Measures per tile and transformation t (L = latent of the tile, D = latent of t(tile), transformed back):
  rel_l2         ||D - L|| / ||L||  over 768 x 8 x 8
  err_spread     mean over the tile's 64 positions of ||D - L||_channels / total spatial spread of the latent of
                 the whole grid of the image
  pooled_rel_l2  ||mean(D) - mean(L)|| / ||mean(L)||, spatial means (768 numbers)
  pooled_cos     cosine of the two spatial means
  linear_resid   ||D - P(L)|| / ||L||, P = ridge map between the channels per transformation, fitted on the first
                 7 large-enough images of the cohort (marked fit = 1, never ranked)
Covariates (from the input, not used for the choice): mean of DNA1 / panCK / Collagen Type I / SMA, foreground
share, structure-tensor coherence of collagen and SMA, latent spread of the tile.

The measure of the thesis (MEASURE = spread_rel_mean) is ||D - L|| / ||L - mean over positions||, the change
relative to the variation of the latent over the positions of the tile, mean over the two transformations. It is
derived in ``read_scan`` from the stored columns (latent_spread = ||L - mean|| / 8).

modes
  scan      python -m evaluation.latent.latent_rotation_scan scan --cohort cords --threads 2
            python -m evaluation.latent.latent_rotation_scan scan --cohort danenberg --threads 2
            -> latent_rotation_scan_<cohort>.csv, latent_rotation_scan_<cohort>_chan.npz
  pick      python -m evaluation.latent.latent_rotation_scan pick      (pandas and scipy only)
            -> latent_rotation_scan_picks.json, latent_rotation_scan_summary.txt
  examples  python -m evaluation.latent.latent_rotation_scan examples  (both models on the picked images)
            -> latent_rotation_scan_examples.npz
"""
import argparse
import os
import time

import numpy as np

from evaluation.latent import common

PATCH = common.PATCH
NT_MAX = {"cords": 5, "danenberg": 5}
NT_MIN = {"cords": 5, "danenberg": 3}
N_FIT = 7
FIT_EXCLUDED = "6291.tiff"      # left out of the fit set of the linear map (the stored scan used this rule)
COV = ["DNA1", "panCK", "Collagen Type I", "SMA"]
COH = ["Collagen Type I", "SMA"]
FG_THR = 0.10                   # foreground: max over markers of the preprocessed input (0..1) above this
T_NAMES = ["identity", "rot90", "hflip"]
MEASURE = "spread_rel_mean"
PCTS = (5, 50, 95)
RGB = ["Collagen Type I", "panCK", "DNA1"]
DEVICE = "cpu"


def fwd(a, name):
    """D4 element on arrays whose last two axes are (row, col); rot90 counter-clockwise as torch.rot90(x, 1, (-2, -1))."""
    k = {"identity": 0, "rot90": 1, "rot180": 2, "rot270": 3}.get(name.replace("_hflip", "").replace("hflip", "identity"), 0)
    if "hflip" in name:
        a = np.flip(a, -1)
    return np.rot90(a, k, (-2, -1))


def inv(a, name):
    k = {"identity": 0, "rot90": 1, "rot180": 2, "rot270": 3}.get(name.replace("_hflip", "").replace("hflip", "identity"), 0)
    a = np.rot90(a, -k, (-2, -1))
    if "hflip" in name:
        a = np.flip(a, -1)
    return a


def derot_scalar(Lr):
    """Latent of the rotated input (C, h, w), rotated back spatially; channels untouched."""
    return np.rot90(Lr, -1, (-2, -1)).copy()


def derot_equiv(Lr, nF=256):
    """Latent of the input rotated by 90 degrees counter-clockwise, rotated back with the law of its field type.

    Per field [trivial, sign, psi1 a, psi1 b, psi2 a, psi2 b] (pairs as (row, col)): the forward law maps a psi1 pair
    (vr, vc) to (-vc, vr) and negates a psi2 pair; the inverse maps (vr, vc) to (vc, -vr) and negates psi2 again.
    """
    D = derot_scalar(Lr).reshape(nF, 10, *Lr.shape[1:])
    for a in (2, 4):
        vr, vc = D[:, a].copy(), D[:, a + 1].copy()
        D[:, a], D[:, a + 1] = vc, -vr
    for a in (6, 8):
        D[:, a] *= -1
        D[:, a + 1] *= -1
    return D.reshape(Lr.shape)


def grid(img, cohort):
    H, W = img.shape[-2:]
    nt = min(NT_MAX[cohort], min(H, W) // PATCH)
    if nt < NT_MIN[cohort]:
        return None
    S = nt * PATCH
    r0, c0 = (H - S) // 2, (W - S) // 2
    return nt, img[..., r0:r0 + S, c0:c0 + S]


def encode(model, x, chids, batch):
    """x (n, C, 128, 128) float tensor -> (n, C_latent, 8, 8) numpy."""
    import torch
    out = []
    with torch.no_grad():
        for b in range(0, len(x), batch):
            xb = x[b:b + batch]
            out.append(model.encode(xb.to(DEVICE), chids.expand(len(xb), -1).to(DEVICE))["output"].float().cpu().numpy())
    return np.concatenate(out)


def encode_core(model, crop, nt, chids, batch):
    """crop (C, S, S) tensor -> L (nt*nt, 768, 8, 8) and {name: latent of the transformed tiles, transformed back}."""
    import torch
    tiles = torch.stack([crop[:, i * PATCH:(i + 1) * PATCH, j * PATCH:(j + 1) * PATCH] for i in range(nt) for j in range(nt)])
    res = {}
    for t in T_NAMES:
        xt = torch.from_numpy(np.ascontiguousarray(fwd(tiles.numpy(), t)))
        res[t] = np.ascontiguousarray(inv(encode(model, xt, chids, batch), t))
    return res.pop("identity"), res


def coherence(ch):
    """Structure-tensor coherence of a whole tile: |sum of double-angle vectors| / sum of traces."""
    g, o, aniso, inten = common.block_geometry(np.asarray(ch, np.float32), stride=PATCH)
    return float(aniso[0, 0])


def ridge(Ls, Ds):
    """Ridge map from L positions (n, 768) to D positions per transformation; lambda chosen on the last fit image,
    then refitted on all."""
    X = np.concatenate([L.transpose(0, 2, 3, 1).reshape(-1, 768) for L in Ls]).astype(np.float64)
    Y = np.concatenate([D.transpose(0, 2, 3, 1).reshape(-1, 768) for D in Ds]).astype(np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    XtX, XtY = Xc.T @ Xc, Xc.T @ Yc
    scale = np.trace(XtX) / 768
    n_last = Ls[-1].shape[0] * 64
    Xa, Ya, Xv, Yv = Xc[:-n_last], Yc[:-n_last], Xc[-n_last:], Yc[-n_last:]
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        M = np.linalg.solve(Xa.T @ Xa + lam * scale * np.eye(768), Xa.T @ Ya)
        err = np.linalg.norm(Xv @ M - Yv) / np.linalg.norm(Yv)
        if best is None or err < best[1]:
            best = (lam, err)
    M = np.linalg.solve(XtX + best[0] * scale * np.eye(768), XtY)
    return M, mx, my, best[0]


def apply_ridge(L, R):
    M, mx, my, _ = R
    n = L.shape[0]
    P = (L.transpose(0, 2, 3, 1).reshape(-1, 768).astype(np.float64) - mx) @ M + my
    return P.reshape(n, 8, 8, 768).transpose(0, 3, 1, 2)


def score(rows, first, L, Dt, ridges):
    for t in T_NAMES[1:]:
        P = apply_ridge(L, ridges[t])
        for k in range(L.shape[0]):
            rows[first + k][f"linear_resid_{t}"] = float(np.linalg.norm(Dt[t][k] - P[k]) / np.linalg.norm(L[k]))


def scan(args):
    import csv
    import torch
    import torch.utils.data as tud
    torch.set_num_threads(args.threads)
    cohort = args.cohort
    panel, tok = common.panel_and_tokenizer(args)
    model, model_config = common.load_checkpoint_model(args.base_checkpoint)
    assert model_config["num_channels"] == len(tok)
    model.to(DEVICE)
    inv_tok = {v: k for k, v in tok.items()}
    rows, chan_num, chan_den, pooled = [], [], [], []
    splits = ["train", "test"] if args.split == "both" else [args.split]
    fit_L, fit_D, ridges, pending = [], {t: [] for t in T_NAMES[1:]}, None, []
    t_start = time.time()
    n_core = 0
    skipped = 0
    for split in splits:
        ds = common.cohort_dataset(panel, tok, cohort, split)
        loader = tud.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.workers,
                                prefetch_factor=4 if args.workers else None)
        for i, (img, ch, dname, path) in enumerate(loader):
            if args.limit and n_core >= args.limit:
                break
            g = grid(img, cohort)
            if g is None:
                skipped += 1
                continue
            nt, crop = g
            crop = crop.float()
            names = [inv_tok[int(c)] for c in np.asarray(ch)]
            chids = torch.as_tensor(np.asarray(ch))[None].long()
            L, Dt = encode_core(model, crop, nt, chids, args.batch)
            core = os.path.basename(str(path))
            big = min(img.shape[-2:]) >= nt * PATCH + 64 if cohort == "cords" else True
            fit = int(split == splits[0] and len(fit_L) < N_FIT and core != FIT_EXCLUDED and big)
            # spread of the latent over the whole grid of the image, from the identity latents
            Lflat = L.transpose(1, 0, 2, 3).reshape(768, -1)
            tot = np.sqrt(((Lflat - Lflat.mean(1, keepdims=True)) ** 2).sum() / Lflat.shape[1])
            x = crop.numpy()
            for k in range(nt * nt):
                r, c = divmod(k, nt)
                tile = x[:, r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH]
                Lk = L[k]
                nL = np.linalg.norm(Lk)
                pL = Lk.mean((1, 2))
                row = dict(cohort=cohort, split=split, core=core, ds_index=i, nt=nt, tile_r=r, tile_c=c,
                           border=int(r in (0, nt - 1) or c in (0, nt - 1)), fit=fit,
                           latent_norm=nL, latent_spread=float(np.sqrt(((Lk - Lk.mean((1, 2), keepdims=True)) ** 2).sum() / 64)),
                           core_spread=float(tot))
                mx_ = tile.max(0)
                row["fg_share"] = float((mx_ > FG_THR).mean())
                for mk in COV:
                    row[f"mean_{mk}"] = float(tile[names.index(mk)].mean()) if mk in names else np.nan
                for mk in COH:
                    row[f"coh_{mk}"] = coherence(tile[names.index(mk)]) if mk in names else np.nan
                pv = [pL]
                for t in T_NAMES[1:]:
                    D = Dt[t][k]
                    pD = D.mean((1, 2))
                    row[f"rel_l2_{t}"] = float(np.linalg.norm(D - Lk) / nL)
                    row[f"err_spread_{t}"] = float((np.linalg.norm(D - Lk, axis=0) / tot).mean())
                    row[f"pooled_rel_l2_{t}"] = float(np.linalg.norm(pD - pL) / np.linalg.norm(pL))
                    row[f"pooled_cos_{t}"] = float(pD @ pL / (np.linalg.norm(pD) * np.linalg.norm(pL)))
                    pv.append(pD)
                rows.append(row)
                pooled.append(np.stack(pv).astype(np.float32))
                D90 = Dt["rot90"][k]
                chan_num.append(((D90 - Lk) ** 2).sum((1, 2)).astype(np.float32))
                chan_den.append(((Lk - Lk.mean((1, 2), keepdims=True)) ** 2).sum((1, 2)).astype(np.float32))
            # linear map: ridge per transformation on the fit images; every other image is scored once the fit set
            # is complete
            first = len(rows) - nt * nt
            if fit:
                fit_L.append(L)
                for t in T_NAMES[1:]:
                    fit_D[t].append(Dt[t])
                if len(fit_L) == N_FIT:
                    ridges = {t: ridge(fit_L, fit_D[t]) for t in T_NAMES[1:]}
                    print("ridge lambdas:", {t: R[3] for t, R in ridges.items()}, flush=True)
                    fit_D = None
                    for (f0, Lp, Dp) in pending:
                        score(rows, f0, Lp, Dp, ridges)
                    pending = []
            elif ridges is None:
                pending.append((first, L, Dt))
            else:
                score(rows, first, L, Dt, ridges)
            n_core += 1
            if n_core % 10 == 0 or n_core <= 2:
                el = time.time() - t_start
                print(f"[{time.strftime('%H:%M')}] {cohort} {split}: {n_core} images, {len(rows)} tiles, {el / 60:.1f} min "
                      f"({el / len(rows):.2f} s per tile)", flush=True)
    for t in T_NAMES[1:]:
        for rw in rows:
            rw.setdefault(f"linear_resid_{t}", np.nan)
    for meas in ("rel_l2", "err_spread", "pooled_rel_l2", "pooled_cos", "linear_resid"):
        for rw in rows:
            rw[f"{meas}_mean"] = float(np.mean([rw[f"{meas}_{t}"] for t in T_NAMES[1:]]))
    tag = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"latent_rotation_scan_{cohort}{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(args.out_dir, f"latent_rotation_scan_{cohort}{tag}_chan.npz"),
                        chan_num_rot90=np.stack(chan_num), chan_den=np.stack(chan_den), pooled=np.stack(pooled),
                        t_names=np.array(T_NAMES))
    print(f"saved {path}: {len(rows)} tiles from {n_core} images ({skipped} images too small), "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)


def read_scan(results_dir):
    """Both cohorts' scan tables, with the measure of the thesis derived from the stored columns."""
    import pandas as pd
    fs = [os.path.join(results_dir, f"latent_rotation_scan_{c}.csv") for c in ("cords", "danenberg")]
    df = pd.concat([pd.read_csv(f) for f in fs if os.path.exists(f)], ignore_index=True)
    fac = df.latent_norm / (8 * df.latent_spread)
    for t in T_NAMES[1:]:
        df[f"spread_rel_{t}"] = df[f"rel_l2_{t}"] * fac
    df["spread_rel_mean"] = df[[f"spread_rel_{t}" for t in T_NAMES[1:]]].mean(1)
    df["linear_resid_spread_mean"] = df["linear_resid_mean"] * fac
    return df


def exclusions(df):
    """Exclusions on the input and the original latent only (never on the change); kept mask and the counts."""
    log = []
    keep = np.ones(len(df), bool)
    for c in sorted(df.cohort.unique()):
        m = (df.cohort == c).to_numpy()
        log.append(f"{c}: {df[m].core.nunique()} cores, {m.sum()} tiles (split train {int((m & (df.split == 'train')).sum())}, "
                   f"test {int((m & (df.split == 'test')).sum())})")
        fit = m & (df.fit == 1).to_numpy()
        keep &= ~fit
        log.append(f"  fit cores of the linear law, not ranked: {df[fit].core.nunique()} cores, {fit.sum()} tiles")
        fg = m & keep & (df.fg_share < 0.5).to_numpy()
        keep &= ~fg
        log.append(f"  foreground share < 0.5: {fg.sum()} tiles")
        thr = np.percentile(df.latent_spread[m & keep], 10)
        sp = m & keep & (df.latent_spread < thr).to_numpy()
        keep &= ~sp
        log.append(f"  latent spread below the 10th percentile ({thr:.4g}): {sp.sum()} tiles")
        log.append(f"  kept: {(m & keep).sum()} tiles from {df[m & keep].core.nunique()} cores")
    return keep, log


def nearest(df, idx, value, col):
    """Index of the non-border tile in idx whose col is nearest to value (border tiles are skipped)."""
    sub = df.loc[idx]
    order = (sub[col] - value).abs().sort_values().index
    skipped = 0
    for j in order:
        if df.at[j, "border"] == 0:
            return j, skipped
        skipped += 1
    raise RuntimeError("no interior tile")


def pick(args):
    """Tiles nearest to the 5th, 50th and 95th percentile of MEASURE, and one tile per tissue type."""
    import json
    from scipy.stats import spearmanr
    df = read_scan(args.in_dir or args.out_dir)
    keep, log = exclusions(df)
    K = df[keep]
    col = MEASURE
    out = {"rule": MEASURE + " (||D - L|| / ||L - mean over positions||), mean over rot90 and hflip; tiles nearest to the "
                   "5th / 50th / 95th percentile among the kept tiles (cords and danenberg together); a border tile is "
                   "replaced by the next nearest interior tile",
           "exclusions": log, "picks": []}
    for q in PCTS:
        v = float(np.percentile(K[col], q))
        j, sk = nearest(df, K.index, v, col)
        out["picks"].append(dict(kind=f"p{q}", percentile_value=v, skipped_border=sk,
                                 **{k: (v_.item() if hasattr(v_, "item") else v_) for k, v_ in df.loc[j].items()}))
    # tissue-content picks: the median tile of the top quartile of the marker
    tissue = {"panCK": K["mean_panCK"], "collagen+SMA": K["mean_Collagen Type I"].fillna(0) + K["mean_SMA"].fillna(0),
              "DNA1": K["mean_DNA1"]}
    for name, v in tissue.items():
        v = v.dropna()
        top = v.index[v >= np.percentile(v, 75)]
        med = float(np.median(K.loc[top, col]))
        j, sk = nearest(df, top, med, col)
        out["picks"].append(dict(kind=f"tissue:{name}", percentile_value=med, skipped_border=sk,
                                 **{k: (v_.item() if hasattr(v_, "item") else v_) for k, v_ in df.loc[j].items()}))
    # summary: quantiles, Spearman with the pooled measure and with the tissue covariates
    lines = log + [""]
    for c in ["all"] + sorted(K.cohort.unique()):
        S = K if c == "all" else K[K.cohort == c]
        for meas in ("spread_rel_mean", "linear_resid_spread_mean", "rel_l2_mean", "pooled_rel_l2_mean", "pooled_cos_mean",
                     "err_spread_mean", "linear_resid_mean"):
            qs = np.nanpercentile(S[meas], [5, 25, 50, 75, 95])
            lines.append(f"{c:9s} {meas:20s} n={len(S):5d}  5/25/50/75/95: " + " ".join(f"{x:.3f}" for x in qs))
        r = spearmanr(S["rel_l2_mean"], S["pooled_rel_l2_mean"]).correlation
        lines.append(f"{c:9s} Spearman(rel_l2, pooled_rel_l2) = {r:.3f} | Spearman(rel_l2 rot90, rel_l2 hflip) = "
                     f"{spearmanr(S['rel_l2_rot90'], S['rel_l2_hflip']).correlation:.3f}")
        for cv in ["fg_share", "mean_DNA1", "mean_panCK", "mean_Collagen Type I", "mean_SMA", "coh_Collagen Type I",
                   "coh_SMA", "latent_spread", "latent_norm", "border"]:
            ok = S[cv].notna()
            if ok.sum() > 10:
                lines.append(f"{c:9s}   Spearman(rel_l2, {cv}) = {spearmanr(S.loc[ok, 'rel_l2_mean'], S.loc[ok, cv]).correlation:+.3f}"
                             f" | pooled: {spearmanr(S.loc[ok, 'pooled_rel_l2_mean'], S.loc[ok, cv]).correlation:+.3f}")
        lines.append(f"{c:9s}   median rel_l2 per transform: " + " ".join(f"{t} {S[f'rel_l2_{t}'].median():.3f}" for t in T_NAMES[1:]))
    for p_ in out["picks"]:
        lines.append(f"pick {p_['kind']:20s} {p_['cohort']} {p_['core']} tile ({p_['tile_r']},{p_['tile_c']}) {MEASURE} "
                     f"{p_[MEASURE]:.3f} rel_l2 {p_['rel_l2_mean']:.3f} pooled {p_['pooled_rel_l2_mean']:.3f} "
                     f"fg {p_['fg_share']:.2f} (target {p_['percentile_value']:.3f}, border skipped {p_['skipped_border']})")
    out["summary"] = lines
    json.dump(out, open(os.path.join(args.out_dir, "latent_rotation_scan_picks.json"), "w"), indent=1, default=float)
    open(os.path.join(args.out_dir, "latent_rotation_scan_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def examples(args):
    """For every picked tile: encode the whole grid of its image, original and rot90 tiles, with ImmuVis-768 and
    O2-ImmuVis-256; keep the 3 x 3 neighbourhood of the tile (latents, input channels) and the spreads of the grid."""
    import json
    import torch
    torch.set_num_threads(args.threads)
    P = json.load(open(os.path.join(args.out_dir, "latent_rotation_scan_picks.json")))["picks"]
    panel, tok = common.panel_and_tokenizer(args)
    inv_tok = {v: k for k, v in tok.items()}
    dss = {}

    def ds_for(cohort, split):
        if (cohort, split) not in dss:
            dss[cohort, split] = common.cohort_dataset(panel, tok, cohort, split)
        return dss[cohort, split]

    crops = []
    for p_ in P:
        img, ch, dname, path = ds_for(p_["cohort"], p_["split"])[int(p_["ds_index"])]
        assert os.path.basename(str(path)) == p_["core"], (path, p_["core"])
        nt, crop = grid(img, p_["cohort"])
        names = [inv_tok[int(c)] for c in np.asarray(ch)]
        crops.append((p_, nt, crop.float(), torch.as_tensor(np.asarray(ch))[None].long(), names))

    def run(model):
        res = []
        for p_, nt, crop, chids, names in crops:
            tiles = torch.stack([crop[:, i * PATCH:(i + 1) * PATCH, j * PATCH:(j + 1) * PATCH] for i in range(nt) for j in range(nt)])
            with torch.no_grad():
                L = encode(model, tiles, chids, 5)
                Lr = encode(model, torch.rot90(tiles, 1, (-2, -1)), chids, 5)
            res.append((L, Lr))
            print(f"  {p_['kind']} {p_['core']}: {nt * nt} tiles", flush=True)
        return res

    m, _ = common.load_checkpoint_model(args.eq_checkpoint)
    m.to(DEVICE)
    print("O2-ImmuVis-256", flush=True)
    E = run(m)
    del m
    m, _ = common.load_checkpoint_model(args.base_checkpoint)
    m.to(DEVICE)
    print("ImmuVis-768", flush=True)
    V = run(m)
    del m

    def canvas(T, nt, C):
        return T.reshape(nt, nt, C, 8, 8).transpose(2, 0, 3, 1, 4).reshape(C, 8 * nt, 8 * nt)

    out = {"kinds": np.array([p_["kind"] for p_, *_ in crops]), "cores": np.array([p_["core"] for p_, *_ in crops])}
    for n, ((p_, nt, crop, chids, names), (vL, vLr), (eL, eLr)) in enumerate(zip(crops, V, E)):
        # transform back per tile, then assemble (the tiles of the rotated grid are the rotated tiles)
        vD = np.stack([derot_scalar(t) for t in vLr])
        eD = np.stack([derot_equiv(t) for t in eLr])
        cv = {k: canvas(a, nt, a.shape[1]) for k, a in (("vL", vL), ("vD", vD), ("eL", eL), ("eD", eD))}
        r, c = int(p_["tile_r"]), int(p_["tile_c"])
        sl = (slice(None), slice(8 * (r - 1), 8 * (r + 2)), slice(8 * (c - 1), 8 * (c + 2)))
        for k, a in cv.items():
            flat = a.reshape(a.shape[0], -1)
            tot = np.sqrt(((flat - flat.mean(1, keepdims=True)) ** 2).sum() / flat.shape[1])
            out[f"{n}_{k}"] = a[sl].astype(np.float32)
            out[f"{n}_{k}_tot"] = tot                 # spread of the latent over the whole grid
        x = crop.numpy()[:, PATCH * (r - 1):PATCH * (r + 2), PATCH * (c - 1):PATCH * (c + 2)]
        out[f"{n}_rgb"] = np.stack([x[names.index(mk)] if mk in names else np.zeros(x.shape[1:], np.float32)
                                    for mk in RGB]).astype(np.float16)
        out[f"{n}_rgb_missing"] = np.array([mk for mk in RGB if mk not in names])
    path = os.path.join(args.out_dir, "latent_rotation_scan_examples.npz")
    np.savez_compressed(path, **out)
    print("saved", path, os.path.getsize(path) // 2**20, "MB", flush=True)


def main():
    global DEVICE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["scan", "pick", "examples"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--cohort", default="cords")
    ap.add_argument("--split", default="both")
    ap.add_argument("--limit", type=int, default=0, help="scan: stop after this many images (0 = all)")
    ap.add_argument("--tag", default="", help="scan: suffix of the output names")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--eq-checkpoint", default=common.CHECKPOINT_O2IMMUVIS_256)
    ap.add_argument("--base-checkpoint", default=common.CHECKPOINT_IMMUVIS_768)
    ap.add_argument("--out-dir", default=common.default_results_dir())
    ap.add_argument("--in-dir", default=None, help="pick: directory of the scan tables (default: --out-dir)")
    common.add_data_arguments(ap)
    a = ap.parse_args()
    DEVICE = a.device
    if DEVICE != "cpu":
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    {"scan": scan, "pick": pick, "examples": examples}[a.mode](a)


if __name__ == "__main__":
    main()
