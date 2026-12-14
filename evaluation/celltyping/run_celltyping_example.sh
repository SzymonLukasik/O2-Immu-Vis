#!/bin/bash
# Cell typing of one cohort as in the thesis (training scale, cell-level 10-fold probe), for the four models, the two
# base models with D4 TTA, and the equivariant models projected to the width of their base counterparts. Then the
# changed predictions under a rotation by 90 degrees. Run from the repository root; embedding steps need one GPU.
#
#   THESIS_DATA, THESIS_CHECKPOINTS, THESIS_RESULTS   roots (see the README)
#   COHORT    nsclc2 (IMMUcan Phenotyping) | cords | danenberg
#   JOBS      folds fitted at once by the probe; each fold of a 1536-wide embedding needs about 5 GB of memory
set -euo pipefail
COHORT=${COHORT:-cords}
JOBS=${JOBS:-4}
CFG=evaluation/celltyping/configs/$COHORT.yaml
D4="identity rot90 rot180 rot270 hflip rot90_hflip rot180_hflip rot270_hflip"

# embeddings (identity view)
python -m evaluation.celltyping.inference --config $CFG --model o2immuvis_256 --pooling irrep_invariant
python -m evaluation.celltyping.inference --config $CFG --model o2immuvis_512 --pooling irrep_invariant
for m in immuvis_768 immuvis_1536; do
  for t in $D4; do python -m evaluation.celltyping.inference --config $CFG --model $m --transform $t; done
  python -m evaluation.celltyping.tta --config $CFG --source ${m}_patch_fmt_downpad64
done

# probes: tab:celltyping, fig:celltyping, fig:celltyping-perclass(-128m)
P="python -m evaluation.celltyping.probe --config $CFG --folds 10 --jobs $JOBS --skip-existing"
$P --set C_o2immuvis_256=o2immuvis_256_patch_pool_irrep_invariant_fmt_downpad64 \
   --set C_o2immuvis_512=o2immuvis_512_patch_pool_irrep_invariant_fmt_downpad64 \
   --set C_immuvis_768=immuvis_768_patch_fmt_downpad64 \
   --set C_immuvis_768_tta=immuvis_768_patch_fmt_downpad64_tta_d4 \
   --set C_immuvis_1536=immuvis_1536_patch_fmt_downpad64 \
   --set C_immuvis_1536_tta=immuvis_1536_patch_fmt_downpad64_tta_d4
# equal width: tab:width-matched, fig:width-matched
$P --pca 768 --set C_o2immuvis_256=o2immuvis_256_patch_pool_irrep_invariant_fmt_downpad64
$P --pca 1536 --set C_o2immuvis_512=o2immuvis_512_patch_pool_irrep_invariant_fmt_downpad64

# changed predictions under a rotation by 90 degrees: tab:invariance, fig:invariance-flips (cells)
R="python -m evaluation.invariance.celltyping.rotation"
$R subset --config $CFG
$R probe --config $CFG
$R embed --config $CFG --model immuvis_768 --batch 256
$R count --config $CFG --model immuvis_768
O2BATCH=64; [ "$COHORT" = cords ] && O2BATCH=32
$R embed --config $CFG --model o2immuvis_256 --batch $O2BATCH --no-tf32
$R count --config $CFG --model o2immuvis_256 --no-tf32
$R embed --config $CFG --model o2immuvis_256 --batch $O2BATCH
$R count --config $CFG --model o2immuvis_256
