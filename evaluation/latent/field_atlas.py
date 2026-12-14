"""Field atlas: every psi1 and psi2 copy of the O2-ImmuVis-256 latent against the orientation of every marker of the
panel (fig:field-atlas, fig:field-atlas-samples).

extract (model and data):
    python -m evaluation.latent.field_atlas extract --dataset cords --split train --n-cores 32
    (and --split test, and both splits of danenberg)
  Random images (seed), clinical preprocessing, final latent on the 128-px tile grid (16-px stride). Per image
  and per kind (psi2 against the double angle of the structure tensor times its anisotropy; psi1 against the
  block gradient) the sufficient statistics are stored, so that the selection (train) and the evaluation (test)
  are done afterwards without the images:
    num[c, m, f]  = sum conj(z_c[f]) t[m]      c = 0: z, c = 1: conj(z) (mirror convention)
    den[m, f]     = sum |z[f]| |t[m]|
    the same with t permuted within the image (perm) and rolled by half the canvas (roll): the controls
    G[m, n]       = sum conj(t[m]) t[n],  zz[f] = sum |z[f]|^2      (joint regression, which fixes the convention)
    block intensity moments (co-localisation of the markers)
  -> field_atlas_<dataset>_<split>.npz; latent and channels of the first --keep images in
     field_atlas_<dataset>_<split>_cores.npz (for fig:field-atlas-samples).
analyse (numpy only):
    python -m evaluation.latent.field_atlas analyse   -> field_atlas_summary.{csv,npz}
copies (numpy only): number of copies aligned with their marker on the test images
    python -m evaluation.latent.field_atlas copies --dataset cords
"""
import argparse
import os
import time

import numpy as np

from evaluation.latent import common

NF = 256
KINDS = ("psi2", "psi1")


def _copies(L, kind):
    """Latent canvas (2560, h, w) -> (512, h, w) complex; component 0 = row, component 1 = col."""
    offs = (2, 4) if kind == "psi1" else (6, 8)
    v = L.reshape(NF, 10, *L.shape[1:])
    return np.concatenate([v[:, a] + 1j * v[:, a + 1] for a in offs], 0)


def _moments(z, T):
    """z (F, n), T (M, n) complex -> num (2, M, F), den (M, F)."""
    num = np.stack([T @ np.conj(z).T, T @ z.T])
    den = np.abs(T) @ np.abs(z).T
    return num.astype(np.complex64), den.astype(np.float32)


def extract(args):
    import torch
    torch.set_num_threads(args.threads)
    panel, tok = common.panel_and_tokenizer(args)
    ds = common.cohort_dataset(panel, tok, args.dataset, args.split)
    model, _ = common.load_checkpoint_model(args.checkpoint)
    inv = {int(v): k for k, v in tok.items()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(ds))
    tag = f"{args.dataset}_{args.split}"
    print(f"{tag}: {len(ds)} items, taking {args.n_cores} random images (seed {args.seed})", flush=True)
    markers = None
    names = []
    shapes = []
    acc = {k: {x: [] for x in ("num", "den", "nump", "denp", "numr", "denr", "G", "zz", "za")} for k in KINDS}
    sI, sII, ncell = [], [], []
    keep = {}
    for i in order:
        if len(names) >= args.n_cores:
            break
        img, ch, dname, path = ds[int(i)]
        H, W = img.shape[-2:]
        if H < 384 or W < 384:
            continue
        ch = np.asarray(ch)
        mk = [inv[int(c)] for c in ch]
        if markers is None:
            markers = mk
            print("markers", len(markers), markers, flush=True)
        if mk != markers:
            print("  skip (panel differs)", path, flush=True)
            continue
        x = img[None].float()
        chids = torch.as_tensor(ch)[None].long()
        th, tw = H // common.PATCH, W // common.PATCH
        h, w = 8 * th, 8 * tw
        tiles = torch.cat([x[..., a * 128:(a + 1) * 128, b * 128:(b + 1) * 128] for a in range(th) for b in range(tw)])
        with torch.no_grad():
            lat = torch.cat([model.encode(tiles[a:a + 32].to(dev), chids.to(dev).expand(len(tiles[a:a + 32]), -1))["output"].float().cpu()
                             for a in range(0, len(tiles), 32)])
        L = lat.view(th, tw, 2560, 8, 8).permute(2, 0, 3, 1, 4).reshape(2560, h, w).numpy()
        geo = [common.block_geometry(np.asarray(img[c])) for c in range(len(markers))]
        tg = {"psi1": np.stack([g[0][:h, :w] for g in geo]),
              "psi2": np.stack([(g[1] * g[2])[:h, :w] for g in geo])}
        I = np.stack([g[3][:h, :w] for g in geo]).reshape(len(markers), -1)
        sI.append(I.sum(1))
        sII.append(I @ I.T)
        ncell.append(h * w)
        prm = np.random.default_rng([args.seed, len(names)]).permutation(h * w)
        for kind in KINDS:
            z = _copies(L, kind).reshape(2 * NF, -1)
            T = tg[kind]
            Tf = T.reshape(len(markers), -1)
            Tr = np.roll(T, (h // 2, w // 2), (1, 2)).reshape(len(markers), -1)
            a = acc[kind]
            n, d = _moments(z, Tf)
            a["num"].append(n)
            a["den"].append(d)
            n, d = _moments(z, Tf[:, prm])
            a["nump"].append(n)
            a["denp"].append(d)
            n, d = _moments(z, Tr)
            a["numr"].append(n)
            a["denr"].append(d)
            a["G"].append((np.conj(Tf) @ Tf.T).astype(np.complex64))
            a["zz"].append((np.abs(z) ** 2).sum(1).astype(np.float32))
            a["za"].append(np.abs(z).sum(1).astype(np.float32))
        name = os.path.basename(str(path))
        names.append(name)
        shapes.append((H, W))
        if len(keep) // 2 < args.keep:
            k = len(keep) // 2
            keep[f"L{k}"] = L.astype(np.float16)
            keep[f"chan{k}"] = np.asarray(img).astype(np.float16)
        print(f"[{len(names)}/{args.n_cores}] {name} {H}x{W} -> {h}x{w} cells, {time.time() - t0:.0f} s ({dev})", flush=True)
    store = {"markers": np.array(markers), "names": np.array(names), "shapes": np.array(shapes),
             "sI": np.stack(sI), "sII": np.stack(sII), "ncell": np.array(ncell)}
    for kind in KINDS:
        for x, v in acc[kind].items():
            store[f"{kind}_{x}"] = np.stack(v)
    os.makedirs(args.out_dir, exist_ok=True)
    f = os.path.join(args.out_dir, f"field_atlas_{tag}.npz")
    np.savez_compressed(f, **store)
    print("saved", f, os.path.getsize(f) // 2**20, "MB", flush=True)
    keep["markers"] = np.array(markers)
    keep["names"] = np.array(names[:args.keep])
    f = os.path.join(args.out_dir, f"field_atlas_{tag}_cores.npz")
    np.savez_compressed(f, **keep)
    print("saved", f, os.path.getsize(f) // 2**20, "MB", flush=True)


def load_moments(results_dir, tag):
    f = os.path.join(results_dir, f"field_atlas_{tag}.npz")
    return dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else None


def alignment(d, kind, conv, which="", idx=None):
    """Pooled alignment (M, F) and its phase with a fixed convention per copy; which in '', 'p' (permuted), 'r' (rolled)."""
    n = d[f"{kind}_num{which}"]
    e = d[f"{kind}_den{which}"]
    if idx is not None:
        n, e = n[idx], e[idx]
    n = n.sum(0)
    e = e.sum(0)
    F = n.shape[-1]
    nn = n[conv, :, np.arange(F)].T                       # (M, F)
    return np.abs(nn) / (e + 1e-12), np.angle(nn)


def _joint(d, kind):
    G = d[f"{kind}_G"].sum(0).astype(complex)
    b = np.conj(d[f"{kind}_num"].sum(0)).astype(complex)
    return G, b, d[f"{kind}_zz"].sum(0).astype(float)


def _fit(G, b, keep=None):
    M = len(G)
    lam = 1e-3 * np.real(np.trace(G)) / M
    if keep is None:
        return np.linalg.solve(G + lam * np.eye(M), b)
    beta = np.zeros_like(b)
    beta[keep] = np.linalg.solve(G[np.ix_(keep, keep)] + lam * np.eye(len(keep)), b[keep])
    return beta


def _r2(beta, G, b, zz):
    return (2 * np.real((np.conj(beta) * b).sum(0)) - np.real(np.einsum("mf,mn,nf->f", np.conj(beta), G, beta))) / (zz + 1e-12)


def _corr(d):
    n = d["ncell"].sum()
    mu = d["sI"].sum(0) / n
    C = d["sII"].sum(0) / n - np.outer(mu, mu)
    sd = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    return C / np.outer(sd, sd)


def analyse_cohort(results_dir, cohort, kind, other=None, quiet=False):
    tr, te = load_moments(results_dir, f"{cohort}_train"), load_moments(results_dir, f"{cohort}_test")
    M = list(tr["markers"])
    assert M == list(te["markers"])
    nM = len(M)
    F = 2 * NF
    # convention per copy: the mirror convention under which the joint regression explains more (train)
    G, b, zz = _joint(tr, kind)
    r2c = np.stack([_r2(_fit(G, b[c]), G, b[c], zz) for c in (0, 1)])
    conv = r2c.argmax(0)
    bsel = b[conv, :, np.arange(F)].T
    beta = _fit(G, bsel)
    Gt, bt, zzt = _joint(te, kind)
    btsel = bt[conv, :, np.arange(F)].T
    r2_tr = r2c.max(0)
    r2_te = _r2(beta, Gt, btsel, zzt)
    drop = np.stack([r2_te - _r2(_fit(G, bsel, [j for j in range(nM) if j != m]), Gt, btsel, zzt) for m in range(nM)])  # (M, F)
    A_tr, ph_tr = alignment(tr, kind, conv)
    A_te, ph_te = alignment(te, kind, conv)
    Ap, _ = alignment(te, kind, conv, "p")
    Ar, _ = alignment(te, kind, conv, "r")
    null = np.maximum(Ap, Ar)
    fw = float(null.max())
    fw999 = float(np.quantile(null, .999))
    C = _corr(tr)
    rng = np.random.default_rng(0)
    nc = len(te["names"])
    boots = [rng.integers(0, nc, nc) for _ in range(200)]
    energy = te[f"{kind}_za"].sum(0) / te["ncell"].sum()
    rows = []
    for m, name in enumerate(M):
        others = [n for n in range(nM) if n != m and C[m, n] < .5]
        f = int(A_tr[m].argmax())
        margin = A_tr[m] - A_tr[others].max(0)
        fs = int(margin.argmax())
        se = float(np.std([alignment(te, kind, conv, idx=ix)[0][m, f] for ix in boots]))
        S = A_te[m, f] / (A_te[others, f].max() + 1e-12)
        Ss = A_te[m, fs] / (A_te[others, fs].max() + 1e-12)
        top = np.argsort(-A_te[:, f])[:3]
        dphi = float(np.degrees(np.angle(np.exp(1j * (ph_te[m, f] - ph_tr[m, f])))))
        rows.append(dict(cohort=cohort, kind=kind, marker=name, copy=f, field=f % NF, A_train=A_tr[m, f], A_test=A_te[m, f], se=se,
                         rank_test=int((A_te[m] > A_te[m, f]).sum()) + 1, dphase=dphi, null_marker=float(null[m].max()), fw_null=fw,
                         aligned=bool(A_te[m, f] >= .30 and A_te[m, f] > fw), n_aligned_copies=int(((A_te[m] >= .30) & (A_te[m] > fw)).sum()),
                         S=float(S), top3="; ".join(f"{M[t]} {A_te[t, f]:.2f}" for t in top), n_corr=nM - 1 - len(others),
                         copy_spec=fs, A_test_spec=A_te[m, fs], S_spec=float(Ss), drop_best=float(drop[m].max()),
                         drop_copy=int(drop[m].argmax()), r2_test_copy=float(r2_te[f])))
    res = dict(markers=M, conv=conv, A_tr=A_tr, A_te=A_te, null=null, fw=fw, fw999=fw999, r2_tr=r2_tr, r2_te=r2_te, drop=drop,
               corr=C, rows=rows, energy=energy, ph_tr=ph_tr, ph_te=ph_te)
    if other is not None:                                  # copies and conventions of this cohort on the other cohort's test images
        ot = load_moments(results_dir, f"{other}_test")
        Mo = list(ot["markers"])
        Ao, pho = alignment(ot, kind, conv)
        nullo = np.maximum(alignment(ot, kind, conv, "p")[0], alignment(ot, kind, conv, "r")[0])
        res["other"] = dict(markers=Mo, A=Ao, fw=float(nullo.max()))
        for r in rows:
            if r["marker"] in Mo:
                mo = Mo.index(r["marker"])
                r["A_other"] = float(Ao[mo, r["copy"]])
                r["A_other_spec"] = float(Ao[mo, r["copy_spec"]])
                r["dphase_other"] = float(np.degrees(np.angle(np.exp(1j * (pho[mo, r["copy"]] - ph_tr[M.index(r["marker"]), r["copy"]])))))
    if not quiet:
        print(f"\n{cohort} {kind}: {len(tr['names'])} train / {nc} test images, {nM} markers; largest control value {fw:.3f} "
              f"(99.9 % {fw999:.3f})")
        print(f"joint regression, held-out R2 per copy: median {np.median(r2_te):.3f}, 90 % {np.quantile(r2_te, .9):.3f}, "
              f"max {r2_te.max():.3f}; copies with R2 >= .10: {(r2_te >= .1).sum()}, >= .25: {(r2_te >= .25).sum()}; "
              f"mirror convention 1 in {conv.mean():.2f} of copies")
        hi = energy >= np.median(energy)
        print(f"copies with above-median energy and held-out R2 < .02: {int((hi & (r2_te < .02)).sum())} of {int(hi.sum())}")
        print(f"{'marker':22s} copy  fld  A_tr  A_te   se  rank  dph  null_m  aligned n_al    S  | spec-copy A_te    S | A_other | top3 on test")
        for r in sorted(rows, key=lambda r: -r["A_test"]):
            ao = f"{r['A_other']:.2f}" if "A_other" in r else "  - "
            print(f"{r['marker'][:22]:22s} {r['copy']:4d} {r['field']:4d}  {r['A_train']:.2f}  {r['A_test']:.2f}  {r['se']:.2f} "
                  f"{r['rank_test']:4d} {r['dphase']:+4.0f}   {r['null_marker']:.2f}   {'YES' if r['aligned'] else ' no'}   "
                  f"{r['n_aligned_copies']:4d} {r['S']:4.1f}  | {r['copy_spec']:4d}    {r['A_test_spec']:.2f} {r['S_spec']:4.1f} |  "
                  f"{ao}   | {r['top3']}")
    return res


def analyse(args):
    import csv
    src = args.in_dir or args.out_dir
    allrows = []
    store = {}
    for cohort, other in (("cords", "danenberg"), ("danenberg", "cords")):
        if load_moments(src, f"{cohort}_train") is None or load_moments(src, f"{cohort}_test") is None:
            print("missing", cohort)
            continue
        for kind in KINDS:
            r = analyse_cohort(src, cohort, kind, other if load_moments(src, f"{other}_test") is not None else None)
            allrows += r["rows"]
            for k in ("conv", "A_tr", "A_te", "null", "r2_te", "r2_tr", "drop", "corr", "energy"):
                store[f"{cohort}_{kind}_{k}"] = r[k]
            store[f"{cohort}_markers"] = np.array(r["markers"])
            store[f"{cohort}_{kind}_fw"] = r["fw"]
            if "other" in r:
                store[f"{cohort}_{kind}_Aother"] = r["other"]["A"]
    keys = sorted({k for r in allrows for k in r})
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "field_atlas_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(allrows)
    np.savez_compressed(os.path.join(args.out_dir, "field_atlas_summary.npz"), **store)
    for cohort in ("cords", "danenberg"):
        for kind in KINDS:
            rr = [r for r in allrows if r["cohort"] == cohort and r["kind"] == kind]
            if not rr:
                continue
            al = [r["marker"] for r in rr if r["aligned"]]
            sp = [(r["marker"], r["copy"]) for r in rr if r["aligned"] and r["S"] >= 1.5]
            sp2 = [(r["marker"], r["copy_spec"]) for r in rr
                   if r["A_test_spec"] >= .30 and r["A_test_spec"] > r["fw_null"] and r["S_spec"] >= 1.5]
            print(f"\n{cohort} {kind}: aligned markers {len(al)}/{len(rr)} {al}\n   specific (top-A copy, S >= 1.5): {sp}"
                  f"\n   specific (margin-selected copy): {sp2}")


def copies(args):
    """For every one of the 512 copies of a kind: the marker with the largest A on the training images, and the copy's
    A with this marker on the test images. Counts the copies that pass the criterion of the atlas (A >= .30 and above
    the largest control value over all copies and markers). Reads the stored moments only; the reading a + ib
    (convention 0) is used for every copy."""
    src = args.in_dir or args.out_dir
    co = args.dataset
    tr, te = load_moments(src, f"{co}_train"), load_moments(src, f"{co}_test")
    for kind in KINDS:
        F = 2 * NF
        conv = np.zeros(F, int)
        A_tr, _ = alignment(tr, kind, conv)
        A_te, _ = alignment(te, kind, conv)
        fw = float(np.maximum(alignment(te, kind, conv, "p")[0], alignment(te, kind, conv, "r")[0]).max())
        held = A_te[A_tr.argmax(0), np.arange(F)]
        ok = (held >= .30) & (held > fw)
        print(f"{co} {kind}: largest control value {fw:.3f}; copies aligned with their marker on the test images: "
              f"{int(ok.sum())} of {F}; held-out A median {np.median(held):.3f}, "
              f"10th to 90th percentile {np.quantile(held, .1):.2f} to {np.quantile(held, .9):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "analyse", "copies"])
    ap.add_argument("--dataset", default="cords")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-cores", type=int, default=32, help="extract: number of images")
    ap.add_argument("--keep", type=int, default=4, help="extract: images whose latent and channels are stored")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=common.CHECKPOINT_O2IMMUVIS_256)
    ap.add_argument("--out-dir", default=common.default_results_dir())
    ap.add_argument("--in-dir", default=None, help="analyse, copies: directory of the extracted moments (default: --out-dir)")
    common.add_data_arguments(ap)
    args = ap.parse_args()
    {"extract": extract, "analyse": analyse, "copies": copies}[args.mode](args)


if __name__ == "__main__":
    main()
