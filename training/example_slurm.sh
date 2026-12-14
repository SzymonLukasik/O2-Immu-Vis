#!/bin/bash
# Example batch script: training of one model on one node with 2 GPUs.
# Submit from the repository root:  sbatch training/example_slurm.sh training/configs/o2immuvis_256.yaml
# Add the partition / account lines your cluster needs.
#SBATCH --job-name=o2immuvis-train
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=7-00:00:00
#SBATCH --output=train_%j.out
set -euo pipefail
CFG=${1:?usage: sbatch training/example_slurm.sh <training config>}
: "${THESIS_DATA:?set THESIS_DATA to the directory with immuvis_split_patches_onlyarcsinh}"
: "${THESIS_CHECKPOINTS:?set THESIS_CHECKPOINTS to the checkpoint directory}"
export COMET_OFFLINE_DIRECTORY="${COMET_OFFLINE_DIRECTORY:-${PWD}/.cometml-offline}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$COMET_OFFLINE_DIRECTORY" "$THESIS_CHECKPOINTS"
# from_checkpoint: last in the configurations, so a resubmitted job resumes from the
# last checkpoint of the same run_name.
torchrun --standalone --nnodes=1 --nproc_per_node=2 training/train.py "$CFG"
