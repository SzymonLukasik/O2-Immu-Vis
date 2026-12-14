#!/bin/bash
# VirTues rows of tab:celltyping and tab:invariance (cells) for one cohort. Run from the repository root.
# The embedding step needs one GPU and an environment with the dependencies of the VirTues code (flash-attn among
# them); the probe steps run in the environment of this repository.
#
#   THESIS_DATA, THESIS_CHECKPOINTS, THESIS_RESULTS   roots (see the README); the VirTues checkpoint
#             virtues_new_our_norm.safetensors is expected in $THESIS_CHECKPOINTS
#   VIRTUES_REPO   checkout of the VirTues code of its authors (not part of this repository)
#   COHORT    nsclc2 | cords | danenberg
#   SUBSET    subset.npz of evaluation.invariance.celltyping.rotation for the cohort
set -euo pipefail
COHORT=${COHORT:-cords}
CFG=evaluation/virtues/configs/$COHORT.yaml
SUBSET=${SUBSET:-$THESIS_RESULTS/celltyping/$COHORT/invariance_rot90/subset.npz}

python -m evaluation.virtues.celltyping_views --config $CFG
python -m evaluation.celltyping.tta --config $CFG --source virtuesours_arcsinh_patch
python -m evaluation.celltyping.probe --config $CFG --folds 10 --jobs 4 --skip-existing \
    --set virtuesours_arcsinh_patch=virtuesours_arcsinh_patch \
    --set virtuesours_arcsinh_patch_tta_d4=virtuesours_arcsinh_patch_tta_d4
python -m evaluation.virtues.celltyping_rot90 --config $CFG --subset $SUBSET
python -m evaluation.virtues.label_check \
    --virtues $THESIS_RESULTS/virtues/$COHORT/embeddings/virtuesours_arcsinh_patch \
    --immuvis $THESIS_RESULTS/celltyping/$COHORT/embeddings/immuvis_768_patch_fmt_downpad64
