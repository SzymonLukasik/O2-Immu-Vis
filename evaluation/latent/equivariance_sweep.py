"""Equivariance error of the trained autoencoders against the rotation angle of the input (fig:equivariance-sweep).

O2-ImmuVis-256 and ImmuVis-768 are read at every encoder stage, at the latent and at the reconstruction.

Protocol
  input   : the centre S x S crop of a cords image (train split, preprocessed as the clinical embeddings), multiplied
            by a circular window (1 inside 0.40 S, cosine taper to 0 at 0.46 S), so that the rotated input holds
            exactly the content of the crop and nothing enters or leaves through the corners. --smooth s blurs the
            crop with a Gaussian of s pixels before the window (a band-limited input). The rotation is done on the
            S x S crop (bilinear; exact torch.rot90 at multiples of 90 degrees); the models then reduce it to their
            internal size S / 2 as they do for every tile.
  levels  : every entry of encode(..., return_features=True)["features"], the latent ("output"), and the
            reconstruction of all markers from all markers (mean head).
  error   : a = f(R_theta x) against b = law(theta)[R_theta f(x)], inside a disc of radius 0.45 side,
              e = ||a - b|| / ||b - mean(b)||        (mean per channel inside the disc; "centred")
            and the uncentred ||a - b|| / ||b||. Numerators and denominators are stored.
            law: O2-ImmuVis = rho(theta) of the level's field type (escnn representation);
                 ImmuVis = identity (every channel is a scalar map); O2-ImmuVis is also stored under the identity
                 law ("naive").
  refs    : (1) the level's own map rotated forward and back, R_-theta R_theta f(x) against f(x)
                (two interpolations of the feature map, no network involved);
            (2) the input rotated forward and back and encoded, f(R_-theta R_theta x) against f(x).
            Neither is a lower bound of the error; they are scales.
  pooled  : the rotation-invariant readout of the level averaged over the disc (O2-ImmuVis: trivial, |sign| and
            the norms of the pairs per position; ImmuVis: the channels), for theta, for the forward-and-back input
            and for theta = 0, stored as vectors.

The thesis figure is the run with the internal size 64, 8 crops and steps of 7.5 degrees (CPU, two threads,
about 17 s per forward pass of O2-ImmuVis-256):

    python -m evaluation.latent.equivariance_sweep extract --internal 64 --n-crops 8 --step 7.5
    python -m evaluation.latent.equivariance_sweep summary --internal 64

Output: ``<out-dir>/equivariance_sweep_i<internal>[_s<smooth>].npz``. Keys ``<tag>/<level>/<quantity>`` with the
tags ``eq256`` (O2-ImmuVis-256) and ``b768`` (ImmuVis-768), as in the stored results.
"""
import argparse
import math
import os
import time

import numpy as np

from evaluation.latent import common

EQ_TAG, BASE_TAG = "eq256", "b768"   # model tags in the result file
FIG_INDEX = 50                       # dataset index of cords image 6291, always taken first
RGB = ["Collagen Type I", "panCK", "DNA1"]
R_IN0, R_IN1, R_EVAL = 0.40, 0.46, 0.45


def npz_path(out_dir, internal, smooth=0.0):
    return os.path.join(out_dir, f"equivariance_sweep_i{internal}" + (f"_s{smooth:g}" if smooth else "") + ".npz")


def rotate_image(x, theta_deg):
    """Rotation of a (B, C, H, W) tensor about its centre, counter-clockwise; exact at multiples of 90."""
    import torch
    import torch.nn.functional as F
    k = theta_deg / 90.0
    if abs(k - round(k)) < 1e-9:
        return torch.rot90(x, int(round(k)) % 4, dims=(-2, -1))
    th = math.radians(theta_deg)
    cos, sin = math.cos(th), math.sin(th)
    A = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]], dtype=x.dtype).unsqueeze(0).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def radius(h, w):
    import torch
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    return torch.sqrt((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2) / min(h, w)


def window(S):
    """1 inside R_IN0 * S, cosine taper to 0 at R_IN1 * S."""
    import torch
    t = ((radius(S, S) - R_IN0) / (R_IN1 - R_IN0)).clamp(0, 1)
    return 0.5 * (1 + torch.cos(math.pi * t))


def disc(h, w):
    return (radius(h, w) <= R_EVAL).float()


def field_layout(ftype):
    """The representation of the fields of a level; every field must have the same one, stored in the irrep basis."""
    reps = ftype.representations
    r = reps[0]
    assert all(q is r or q.name == r.name for q in reps), "mixed field types at one level"
    assert np.allclose(r.change_of_basis, np.eye(r.size)), "fields are not stored in the irrep basis"
    return r


def fibre(t, rep, theta_deg):
    """rho(theta) applied field by field to (B, K * d, h, w)."""
    import torch
    if rep is None:
        return t
    g = rep.group.element((0, math.radians(theta_deg)))
    R = torch.tensor(rep(g), dtype=t.dtype)
    B, E, h, w = t.shape
    return torch.einsum("ij,bkjhw->bkihw", R, t.reshape(B, E // rep.size, rep.size, h, w)).reshape(B, E, h, w)


def invariants(t, rep):
    """(B, E, h, w) -> per-position invariants: the channels (base model), or trivial, |sign| and pair norms."""
    import torch
    if rep is None:
        return t
    B, E, h, w = t.shape
    t = t.reshape(B, E // rep.size, rep.size, h, w)
    parts, o = [], 0
    for irr in rep.irreps:
        ir = rep.group.irrep(*irr)
        blk = t[:, :, o:o + ir.size]
        if ir.size == 1:
            parts.append(blk[:, :, 0] if ir.is_trivial() else blk[:, :, 0].abs())
        else:
            parts.append(blk.norm(dim=2))
        o += ir.size
    assert o == rep.size
    return torch.stack(parts, dim=2).reshape(B, -1, h, w)


def levels(model, x, chids, equivariant):
    """[(name, tensor (B, E, h, w), representation or None)] for a batch x (B, C, S, S)."""
    B = x.shape[0]
    ids = chids.expand(B, -1)
    enc = model.encode(x, ids, return_features=True)
    out = []
    for i, f in enumerate(enc["features"]):
        t = f.tensor if hasattr(f, "tensor") else f
        rep = field_layout(f.type) if (equivariant and hasattr(f, "type")) else None
        if t.shape[0] != B:                       # marker-agnostic part: one image per marker
            t = t.reshape(B, -1, *t.shape[-2:])
        out.append((f"feat{i}", t, rep))
    z = enc["output"]
    out.append(("latent", z, field_layout(model._latent_type) if equivariant else None))
    rec = model.decode(z, ids)
    out.append(("recon", rec[..., 0] if rec.dim() == 5 else rec, None))
    return out


def sq(a, m):
    return float((a * a * m).sum())


def centred_sq(b, m):
    mean = (b * m).sum((-2, -1), keepdim=True) / m.sum()
    return float((((b - mean) ** 2) * m).sum())


def pooled(t, rep, m):
    inv = invariants(t, rep)
    return ((inv * m).sum((-2, -1)) / m.sum())[0].numpy().astype(np.float32)


def run_model(model, equivariant, crops, angles, batch, tag):
    import torch
    res = {}
    A, N = len(angles), len(crops)

    def arr(name, key, *shape):
        return res.setdefault(f"{tag}/{name}/{key}", np.full(shape, np.nan, np.float32))

    t0 = time.time()
    with torch.no_grad():
        for ci, (cname, x0, chids) in enumerate(crops):
            base = levels(model, x0, chids, equivariant)
            if ci == 0:
                for name, t, rep in base:
                    print(f"  {tag} {name}: {tuple(t.shape)}"
                          + (f"  fields of {rep.name} (size {rep.size})" if rep is not None else ""), flush=True)
            masks = {name: disc(*t.shape[-2:]) for name, t, _ in base}
            for name, t, rep in base:
                m = masks[name]
                arr(name, "den_u", N)[ci] = sq(t, m)
                arr(name, "den_c", N)[ci] = centred_sq(t, m)
                if name != "recon":
                    p = pooled(t, rep, m)
                    arr(name, "pool0", N, len(p))[ci] = p
            for s in range(0, A, batch):
                ths = angles[s:s + batch]
                fwd = levels(model, torch.cat([rotate_image(x0, th) for th in ths]), chids, equivariant)
                rtp = levels(model, torch.cat([rotate_image(rotate_image(x0, th), -th) for th in ths]), chids, equivariant)
                for (name, t0_, rep), (_, tf, _), (_, tr, _) in zip(base, fwd, rtp):
                    m = masks[name]
                    for j, th in enumerate(ths):
                        angle_idx = s + j
                        a = tf[j:j + 1]
                        rot = rotate_image(t0_, th)
                        b = fibre(rot, rep, th)
                        arr(name, "num", N, A)[ci, angle_idx] = sq(a - b, m)
                        arr(name, "den_u_rot", N, A)[ci, angle_idx] = sq(b, m)
                        arr(name, "den_c_rot", N, A)[ci, angle_idx] = centred_sq(b, m)
                        if rep is not None:
                            arr(name, "num_naive", N, A)[ci, angle_idx] = sq(a - rot, m)
                        arr(name, "num_ref_map", N, A)[ci, angle_idx] = sq(rotate_image(rot, -th) - t0_, m)
                        arr(name, "num_ref_input", N, A)[ci, angle_idx] = sq(tr[j:j + 1] - t0_, m)
                        if name != "recon":
                            p = pooled(a, rep, m)
                            arr(name, "pool", N, A, len(p))[ci, angle_idx] = p
                            arr(name, "pool_ref_input", N, A, len(p))[ci, angle_idx] = pooled(tr[j:j + 1], rep, m)
            print(f"  {tag} crop {ci + 1}/{N} ({cname}) done, {time.time() - t0:.0f} s", flush=True)
    return res


def select_crops(ds, inv_tok, S, n_crops, smooth):
    """Image FIG_INDEX first, then images spread over the dataset; centre crop under the window, mostly empty skipped."""
    import torch
    win = window(S)
    cand = [FIG_INDEX] + [int(i) for i in np.linspace(0, len(ds) - 1, 4 * n_crops) if int(i) != FIG_INDEX]
    crops, rgb = [], None
    for i in cand:
        if len(crops) >= n_crops:
            break
        img, ch, dname, path = ds[i]
        img = img[None].float()
        H, W = img.shape[-2:]
        if min(H, W) < S:
            continue
        r0, c0 = (H - S) // 2, (W - S) // 2
        x = img[..., r0:r0 + S, c0:c0 + S].clone()
        if smooth:
            from torchvision.transforms.functional import gaussian_blur
            k = 2 * int(math.ceil(3 * smooth)) + 1
            x = gaussian_blur(x, [k, k], [smooth, smooth])
        x = x * win
        names = [inv_tok[int(c)] for c in np.asarray(ch)]
        dna = x[0, names.index("DNA1")] if "DNA1" in names else x[0].mean(0)
        occ = float(((dna > 0.05).float() * (win > 0.5)).sum() / (win > 0.5).sum())
        if occ < 0.25:
            print(f"skip {os.path.basename(str(path))}: occupancy {occ:.2f}", flush=True)
            continue
        crops.append((os.path.basename(str(path)), x, torch.as_tensor(np.asarray(ch))[None].long()))
        if rgb is None:
            rgb = np.stack([np.stack([rotate_image(x[:, names.index(n)][None], th)[0, 0].numpy() for n in RGB], -1)
                            for th in (0, 30, 45, 90)])
    return crops, rgb


def extract(args):
    import torch
    torch.set_num_threads(args.threads)
    panel, tok = common.panel_and_tokenizer(args)
    ds = common.cohort_dataset(panel, tok, "cords", "train")
    inv_tok = {v: k for k, v in tok.items()}
    S = 2 * args.internal
    angles = [float(a) for a in np.arange(0, args.max_angle + 1e-6, args.step) if a < 360 - 1e-6]
    crops, rgb = select_crops(ds, inv_tok, S, args.n_crops, args.smooth)
    print(f"internal size {args.internal}, crop {S} px, {len(crops)} crops, {len(angles)} angles", flush=True)
    print("images:", [c[0] for c in crops], flush=True)

    out = {"angles": np.array(angles, np.float32), "cores": np.array([c[0] for c in crops]), "rgb": rgb,
           "rgb_names": np.array(RGB), "internal": args.internal, "smooth": args.smooth}
    for ckpt, equivariant, tag in ((args.eq_checkpoint, True, EQ_TAG), (args.base_checkpoint, False, BASE_TAG)):
        m, _ = common.load_checkpoint_model(ckpt)
        m._internal_size = args.internal
        print(tag, os.path.basename(ckpt), flush=True)
        out.update(run_model(m, equivariant, crops, angles, args.batch, tag))
        del m

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(npz_path(args.out_dir, args.internal, args.smooth), **out)
    print("wrote", npz_path(args.out_dir, args.internal, args.smooth), flush=True)
    summary(args)


def load(results_dir, internal, smooth=0.0):
    """The result file and {tag: [levels]}."""
    d = np.load(npz_path(results_dir, internal, smooth), allow_pickle=True)
    names = {}
    for k in d.files:
        if "/" in k:
            tag, lev, key = k.split("/")
            names.setdefault(tag, [])
            if lev not in names[tag]:
                names[tag].append(lev)
    return d, names


def rel(d, tag, lev, num="num", centred=True):
    """Per crop and angle: sqrt(num / denominator of the unrotated map)."""
    den = d[f"{tag}/{lev}/den_c" if centred else f"{tag}/{lev}/den_u"][:, None]
    return np.sqrt(d[f"{tag}/{lev}/{num}"] / np.maximum(den, 1e-30))


def pooled_change(d, tag, lev, key="pool"):
    """Per crop and angle: ||r_theta - r_0|| / median distance between the readouts of different crops, and / ||r_0||."""
    p0 = d[f"{tag}/{lev}/pool0"]
    p = d[f"{tag}/{lev}/{key}"]
    n = len(p0)
    dist = [np.linalg.norm(p0[i] - p0[j]) for i in range(n) for j in range(i + 1, n)]
    scale = np.median(dist) if dist else np.nan
    ch = np.linalg.norm(p - p0[:, None], axis=-1)
    return ch / scale, ch / np.linalg.norm(p0, axis=-1)[:, None]


def summary(args):
    d, names = load(args.out_dir, args.internal, args.smooth)
    ang = d["angles"]
    pick = [int(np.argmin(np.abs(ang - a))) for a in (90, 180, 45, 30)]
    print(f"\ninternal size {int(d['internal'])}, {len(d['cores'])} crops; median over crops "
          f"at 90, 180, 45, 30 degrees; max over angles of the median")
    for tag in names:
        for lev in names[tag]:
            for lab, num in (("error", "num"), ("naive", "num_naive"), ("ref map", "num_ref_map"),
                             ("ref input", "num_ref_input")):
                if f"{tag}/{lev}/{num}" not in d.files:
                    continue
                e = np.median(rel(d, tag, lev, num), 0)
                u = np.median(rel(d, tag, lev, num, centred=False), 0)
                print(f"  {tag:6s} {lev:7s} {lab:9s} centred " + " ".join(f"{e[i]:9.2e}" for i in pick)
                      + f"  max {np.nanmax(e):9.2e} | uncentred " + " ".join(f"{u[i]:9.2e}" for i in pick))
            if f"{tag}/{lev}/pool" in d.files:
                for lab, key in (("pooled", "pool"), ("pooled ref", "pool_ref_input")):
                    a, b = pooled_change(d, tag, lev, key)
                    a, b = np.median(a, 0), np.median(b, 0)
                    print(f"  {tag:6s} {lev:7s} {lab:9s} / crop spread " + " ".join(f"{a[i]:9.2e}" for i in pick)
                          + f"  max {np.nanmax(a):9.2e} | / norm " + " ".join(f"{b[i]:9.2e}" for i in pick))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "summary"])
    ap.add_argument("--internal", type=int, default=64, help="internal size of the models (trained at 64); crop = 2 x internal")
    ap.add_argument("--n-crops", type=int, default=12)
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--max-angle", type=float, default=360.0, help="last angle of the sweep (360 itself is left out)")
    ap.add_argument("--smooth", type=float, default=0.0, help="sigma (crop pixels) of a Gaussian blur before the window; 0 = none")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--eq-checkpoint", default=common.CHECKPOINT_O2IMMUVIS_256)
    ap.add_argument("--base-checkpoint", default=common.CHECKPOINT_IMMUVIS_768)
    ap.add_argument("--out-dir", default=common.default_results_dir())
    common.add_data_arguments(ap)
    args = ap.parse_args()
    {"extract": extract, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
