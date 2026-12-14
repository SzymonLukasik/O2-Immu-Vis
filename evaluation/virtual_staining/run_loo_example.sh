#!/bin/bash
# Leave-one-marker-out virtual staining of one checkpoint on the SCCHN1 test split, its per-marker table and its
# calibration measures. Run from the repository root on a machine with one GPU.
#
#   THESIS_DATA, THESIS_CHECKPOINTS, THESIS_RESULTS   roots (see the README)
#   CONFIG    training config of the model (data pipeline only), default training/configs/o2immuvis_256.yaml
#   CKPT      checkpoint file name in $THESIS_CHECKPOINTS
#   NAME      name of the run in the result files, e.g. o2immuvis_256_e199
set -euo pipefail
CONFIG=${CONFIG:-training/configs/o2immuvis_256.yaml}
CKPT=${CKPT:-checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth}
NAME=${NAME:-o2immuvis_256_e199}
RUN_DIR="$THESIS_RESULTS/virtual_staining/loo_hn_${NAME}"
MAPS="$THESIS_RESULTS/loo_maps/loo_hn_${NAME}.npz"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m evaluation.virtual_staining.run_validation \
    --config "$CONFIG" \
    --checkpoint "$THESIS_CHECKPOINTS/$CKPT" \
    --panel-config evaluation/virtual_staining/configs/panels_hn.yaml \
    --forward-batch-size 4 \
    --output-dir "$RUN_DIR" \
    --save-maps-path "$MAPS"

mkdir -p "$THESIS_RESULTS/virtual_staining/per_marker"
python -m evaluation.virtual_staining.aggregate "$RUN_DIR/${CKPT%.pth}_full.csv" \
    "$THESIS_RESULTS/virtual_staining/per_marker/aggregated_per_marker_${NAME}.csv"

# CPU only; about 48 GB of memory for the 97.6 M pixels of one model
python -m evaluation.calibration.extract --models "$NAME" --out "$THESIS_RESULTS/calibration/$NAME" \
    --selection "${SELECTION:?set SELECTION to a samples_selection.csv, or replace it with --a / --b}"
