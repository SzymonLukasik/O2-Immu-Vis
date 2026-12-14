"""Linear probe for cell typing: cell-level stratified k-fold cross-validation, folds fitted in parallel.

The protocol of the ImmuVis paper (upstream ``core.crossval``): labels mapped with the cohort's
``celltypes_map.json`` (``core.crossval.load_mapping`` / ``map_labels``); rows with NaN, unmapped or ``undefined``
labels dropped; ``StandardScaler`` fitted on all rows; ``StratifiedKFold(n_splits, shuffle=True,
random_state=42)``; ``LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)``; accuracy,
balanced accuracy and macro-F1 (``zero_division=0``) per fold. The folds are independent fits and run
concurrently (joblib), which does not change any of them.

``--pca N`` projects the standardised features of each training fold onto its first N principal components
(fitted on that fold only) before the probe, for comparisons at an equal width; the component variances are
kept, so the L2 penalty of the probe still favours the strong components.

Each ``--set NAME=DIR`` evaluates the embedding directory ``<base_path>/embeddings/DIR`` and writes
``<base_path>/crossval/crossval_<NAME>[_pcaproj<N>]_cv<folds>[f<subset>].npy``: a dict with the per-fold lists
``accuracy``, ``balanced_accuracy``, ``macro_f1``, ``f1_per_class_multiclass``, ``n_iter``, ``seconds`` and
``class_names``, ``class_labels``, ``n_splits``, ``fold_subset``, ``spec``, ``n_features``, ``n_cells``.

Usage::

    python -m evaluation.celltyping.probe --config evaluation/celltyping/configs/cords.yaml \\
        --set C_o2immuvis_256=o2immuvis_256_patch_pool_irrep_invariant_fmt_downpad64
"""
import argparse
import glob
import os
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from evaluation.celltyping import label_mapping_path, load_config
from core.crossval import load_mapping, map_labels  # upstream, on sys.path through evaluation.celltyping


def load_rows(emb_dir, mapping):
    """Rows of an embedding directory that enter the probe: ``(X, y, tissue, cell_id)``.

    Tissues in file-name order; a tissue without a label file, or with a different number of embeddings and
    labels, is skipped. Rows with NaN features or with an unmapped or ``undefined`` label are dropped.
    """
    files = sorted(glob.glob(os.path.join(emb_dir, "*_embeddings.npy")))
    if not files:
        raise FileNotFoundError(emb_dir)
    X, y, tissue, ids = [], [], [], []
    for f in files:
        tid = os.path.basename(f)[: -len("_embeddings.npy")]
        lab = os.path.join(emb_dir, tid + "_labels.npy")
        if not os.path.exists(lab):
            continue
        a, b = np.load(f), np.load(lab, allow_pickle=True)
        if len(a) != len(b):
            print(f"[WARNING] {tid}: {len(a)} embeddings vs {len(b)} labels -- skipped")
            continue
        X.append(a.reshape(len(a), -1).astype(np.float32))
        y.append(b)
        tissue.append(np.full(len(a), tid, dtype=object))
        ids.append(np.load(os.path.join(emb_dir, tid + "_cell_ids.npy")))
    X, y = np.concatenate(X), map_labels(np.concatenate(y), mapping)
    tissue, ids = np.concatenate(tissue), np.concatenate(ids).astype(np.int64)
    undefined = mapping.get("undefined", -1)
    keep = ~np.isnan(X).any(1) & (y != -1) & ((y != undefined) if undefined != -1 else True)
    print(f"  kept {keep.sum()} / {len(y)} cells, {X.shape[1]} features", flush=True)
    return X[keep], y[keep], tissue[keep], ids[keep]


def _fold(X, y, tr, va, class_labels, pca=None):
    t0 = time.time()
    Xtr, Xva = X[tr], X[va]
    if pca:
        from sklearn.decomposition import PCA
        p = PCA(n_components=pca, svd_solver="randomized", random_state=0).fit(Xtr)
        Xtr, Xva = p.transform(Xtr), p.transform(Xva)
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)
    clf.fit(Xtr, y[tr])
    pred = clf.predict(Xva)
    return {
        "accuracy": accuracy_score(y[va], pred),
        "balanced_accuracy": balanced_accuracy_score(y[va], pred),
        "macro_f1": f1_score(y[va], pred, average="macro", zero_division=0),
        "f1_per_class_multiclass": f1_score(y[va], pred, average=None, labels=class_labels,
                                            zero_division=0).tolist(),
        "n_iter": int(np.max(clf.n_iter_)),
        "seconds": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="cohort config")
    ap.add_argument("--set", action="append", required=True, help="NAME=embedding directory name")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--pca", type=int, default=None,
                    help="project each training fold onto this many principal components (equal-width runs)")
    ap.add_argument("--fold-subset", default=None,
                    help="comma-separated fold indices of the --folds split to fit, e.g. '0': the same splits as "
                         "the full run, fewer of them")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)),
                    help="folds fitted at once (further capped by --mem-budget-gb)")
    ap.add_argument("--mem-budget-gb", type=float, default=150)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    conf = load_config(args.config)
    base = conf["base_path"]
    mapping = load_mapping(label_mapping_path(conf))
    class_names = list(mapping.keys())
    class_labels = [mapping[n] for n in class_names]
    os.makedirs(os.path.join(base, "crossval"), exist_ok=True)

    for s in args.set:
        name, spec = s.split("=", 1)
        if args.pca:
            name = f"{name}_pcaproj{args.pca}"
        subset = None if args.fold_subset is None else [int(i) for i in args.fold_subset.split(",")]
        tag = f"cv{args.folds}" + ("" if subset is None else "f" + "".join(map(str, subset)))
        out = os.path.join(base, "crossval", f"crossval_{name}_{tag}.npy")
        if args.skip_existing and os.path.exists(out):
            print(f"SKIP {name}: exists")
            continue
        print(f"\n=== {name} = {spec} | {time.strftime('%H:%M:%S')} ===", flush=True)
        X, y, _, _ = load_rows(os.path.join(base, "embeddings", spec), mapping)
        X = StandardScaler().fit_transform(X).astype(np.float32)
        # per fold: the float32 training slice plus the float64 copy made by lbfgs, about 2.7x the float32 matrix
        per_job = (4.0 if args.pca else 2.7) * X.nbytes / 1e9
        jobs = max(1, min(args.jobs, args.folds, int(args.mem_budget_gb // per_job)))
        splits = list(StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42).split(X, y))
        if subset is not None:
            splits = [splits[i] for i in subset]
        jobs = min(jobs, len(splits))
        print(f"  {len(splits)}/{args.folds} folds, {jobs} in parallel (~{per_job:.0f} GB each)", flush=True)
        t0 = time.time()
        folds = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
            delayed(_fold)(X, y, tr, va, class_labels, args.pca) for tr, va in splits)
        res = {k: [f[k] for f in folds] for k in folds[0]}
        res.update(class_names=class_names, class_labels=class_labels, n_splits=args.folds, fold_subset=subset,
                   spec=spec, n_features=X.shape[1], n_cells=len(y))
        np.save(out, res, allow_pickle=True)
        mf = np.array(res["macro_f1"])
        print(f"[RESULT] {name + ' ' + tag:44s} per-fold={np.round(mf, 4).tolist()} dims={X.shape[1]:5d} "
              f"macro_f1={mf.mean():.4f} (sd {mf.std():.4f}) acc={np.mean(res['accuracy']):.4f} "
              f"bal={np.mean(res['balanced_accuracy']):.4f} "
              f"max_iter_hit={sum(i >= 5000 for i in res['n_iter'])} "
              f"[{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
