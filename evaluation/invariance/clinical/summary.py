#!/usr/bin/env python3
"""Share of clinical predictions that change under rotation, from the predictions of ``evaluate.py``.

For each held-out image the prediction in a view is compared with the prediction in the identity view.
Per endpoint and seed: ``rot90`` = share of images whose prediction changes under the rotation by
90 degrees (the quantity of tab:invariance), ``all7`` = share of (image, transform) pairs that change,
over the seven non-identity transforms (NaN if not all of them were predicted). Per endpoint the shares
are averaged over the seeds, then over the endpoints; the counts are summed over seeds and endpoints.
The thesis value is the mean over the seven endpoints of tab:clinical (without danenberg DeathBreast).

    python -m evaluation.invariance.clinical.summary --eval-dir <dir> --models rot-vanilla768-e199 [--csv out.csv]
"""
import argparse
import glob
import os
import re

import pandas as pd
from sklearn.metrics import f1_score

TRANSFORMS = ["rot90", "rot180", "rot270", "hflip", "rot90_hflip", "rot180_hflip", "rot270_hflip"]


def summarise(df):
    """Changed predictions of one endpoint and seed; ``df`` has columns img, T, y, pred."""
    w = df.pivot_table(index="img", columns="T", values="pred", aggfunc="first")
    have = [T for T in TRANSFORMS if T in w.columns]
    ch = w[have].ne(w["identity"], axis=0)
    idf = df[df["T"] == "identity"]
    complete = len(have) == len(TRANSFORMS)
    return {"n_img": len(w), "rot90": ch["rot90"].mean(), "n_rot90": int(ch["rot90"].sum()),
            "all7": ch.values.mean() if complete else float("nan"),
            "n_all7": int(ch.values.sum()) if complete else -1, "n_pairs7": ch.size if complete else -1,
            "n_views": len(have) + 1,
            "f1_identity": f1_score(idf["y"].astype(str), idf["pred"].astype(str), average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="directory with the preds_*.csv.gz of evaluate.py")
    ap.add_argument("--models", nargs="+", required=True, help="model names as in the file names")
    ap.add_argument("--csv", default=None, help="write the per-endpoint table here")
    a = ap.parse_args()

    rows = []
    for name in a.models:
        for f in sorted(glob.glob(os.path.join(a.eval_dir, f"preds_{name}_*_s*.csv.gz"))):
            m = re.match(rf"preds_{re.escape(name)}_(cords|danenberg)_(.+)_(scaled)_s(\d+)\.csv\.gz",
                         os.path.basename(f))
            if m is None:   # another model whose name starts with this one
                continue
            panel, feat, var, seed = m.groups()
            s = summarise(pd.read_csv(f, usecols=["img", "T", "y", "pred"]))
            rows.append(dict(model=name, panel=panel, feature=feat, variant=var, seed=int(seed), **s))
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("seeds per endpoint:", r.groupby(["model", "panel", "feature"]).seed.nunique().unique(),
          " views per file:", r.n_views.unique())
    g = r.groupby(["model", "panel", "feature"])
    per = g[["rot90", "all7", "f1_identity", "n_img"]].mean()
    per[["changed_rot90", "total_rot90", "changed_all7", "total_all7"]] = \
        g[["n_rot90", "n_img", "n_all7", "n_pairs7"]].sum().values
    print(per.round(4).to_string())
    for n_e, sel in [(8, per), (7, per.drop(index="DeathBreast", level="feature"))]:
        print(f"\nmean over {n_e} endpoints; counts summed over endpoints and seeds:")
        s = sel.groupby("model")
        out = s[["rot90", "all7", "f1_identity"]].mean()
        out[["changed_rot90", "total_rot90", "changed_all7", "total_all7"]] = \
            s[["changed_rot90", "total_rot90", "changed_all7", "total_all7"]].sum().values
        print(out.round(4).to_string())
    if a.csv:
        per.to_csv(a.csv)


if __name__ == "__main__":
    main()
