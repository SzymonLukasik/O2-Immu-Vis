# O2-ImmuVis: code of the thesis

Code that reproduces the results of the master's thesis "Toward Complete Symmetry Invariance in
Histopathological Image Data Representations". The thesis introduces O2-ImmuVis, an O(2)-equivariant version
of the ImmuVis masked autoencoder for imaging mass cytometry, and compares it with the base ImmuVis
architecture on virtual staining, cell typing and clinical prediction, together with measurements of the
invariance of the embeddings and analyses of the latent space.

The repository contains the model, the training script and configurations of the models of the thesis, the
evaluation code of every task, and the scripts that draw the figures and print the tables from the stored
result files. Data, checkpoints and results are not included.

## Contents

```
o2immuvis/            the model package: O2-ImmuVis (equivariant/), the base model (base/), data loading,
                      configuration, the invariant readout (readout.py) and load_model()
training/             training script (DDP) and the configurations of the trained models and ablations
evaluation/
  virtual_staining/   leave-one-marker-out reconstruction and per-marker aggregation
  calibration/        calibration of the predicted variance (ECE, coverage, sharpness, NLL, AUSE)
  celltyping/         cell embeddings, 8-view test-time augmentation, linear probe
  clinical/           image embeddings, 8-view test-time augmentation, linear probe, table
  invariance/         predictions that change under a rotation (celltyping/, clinical/)
  virtues/            the VirTues rows of the cell-typing and invariance tables
  latent/             equivariance sweep, rotation of the latent, field atlas, lifting kernels
  cost/               parameter counts and forward-pass cost
figures/              figures and table printouts from the result files (figures/README.md)
third_party/          upstream code, unmodified, with an ORIGIN file per directory
tests/                tests that run without data
```

`third_party/` holds the upstream ImmuVis code that the above imports, byte-identical to the upstream
commits named in the `ORIGIN` files:

| Directory | Upstream repository, commit |
|---|---|
| `third_party/immuvis/` | `github.com/dav3794/multiplex-image-model` at `6d0e760fb7544bac761fa36875b44d5b48c387ac` (model package `multiplex_model/`) |
| `third_party/immuvis_downstream/celltyping/`, `.../clinical/` | the same repository, branch `clinical` at `3088eef0c8dd974d7b62e621e110a79c61f33196` (evaluation code of the cell-typing and clinical tasks) |

That repository is no longer publicly available. The model code is publicly released, under the MIT licence,
at [`szczurek-lab/ImmuVis`](https://github.com/szczurek-lab/ImmuVis), commit
`ac7aa4253d8f7f129dd9941ea018ba63ad7fa1ee`. Of the 19 files in `third_party/immuvis/`, 17 are byte-identical to the
release at the same path, `configs/all_markers_tokenizer.yaml` is byte-identical to `configs/markers_tokenizer.yaml`
there, and `multiplex_model/modules/immuvis.py` differs only by additions in the release (listed in
`third_party/immuvis/ORIGIN`). The results were produced with the copies here. The cell-typing and clinical code
is not part of the release.

Files of this repository that derive from an upstream file say so in the `ORIGIN` file of their directory.
`third_party/` can be replaced by checkouts of these commits: `import o2immuvis` puts
`third_party/immuvis` on the import path, and the cell-typing and clinical entry points put their own upstream
tree on the import path (the two trees both contain a package named `core`, so they are never imported in the
same process).

## Installation

Python 3.12. Two environments were used for the thesis, and their versions are pinned separately:

- training and virtual staining (`training/`, `evaluation/virtual_staining/`): `pip install -e ".[train]"`;
- everything else (evaluation, figures): `pip install -e .` and `pip install -r requirements.txt`.

PyTorch 2.7.1 with CUDA 12.6 was used; install the wheel for your CUDA version from the PyTorch index before
the requirements. escnn is installed from the pinned commit of its GitHub repository (it is not on PyPI in
the version used).

Tests: `pytest tests/` (CPU, no data, under a minute).

## Environment variables

| Variable | Meaning |
|---|---|
| `THESIS_DATA` | root of the imaging mass cytometry data (the patch and image directories named in the configs) |
| `THESIS_CHECKPOINTS` | directory with the model checkpoints |
| `THESIS_RESULTS` | root of the results: embeddings, probe outputs, per-marker tables, collected tables |
| `THESIS_FIGURES_OUT` | output directory of the figures |
| `THESIS_FONT_DIR` | optional: directory with the Latin Modern Roman `.otf` files, for figures with the fonts of the thesis |
| `IMMUVIS_PUBLISHED_CODE` | checkout of the model code of the published ImmuVis checkpoints (only for the published-checkpoint row of the invariance table) |
| `VIRTUES_REPO` | checkout of the VirTues code (only for the VirTues rows) |
| `COMET_API_KEY` | optional, training only: online Comet logging; otherwise offline logging to `COMET_OFFLINE_DIRECTORY` |

Configuration files refer to these variables as `${THESIS_DATA}/...`; the code expands them.

## Models: thesis names and code names

| Thesis | Code, configs, result names | Checkpoint file (epoch 199) | Training config |
|---|---|---|---|
| O2-ImmuVis-256 | `o2immuvis_256`; stored results `f256`, `V3-256`, `v3_256` | `checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth` | `training/configs/o2immuvis_256.yaml` |
| O2-ImmuVis-512 | `o2immuvis_512`; `V3`, `v3512`, `final512`, `equiv_v3_int64` | `checkpoint-equiv-v3-int64-zs-hn-epoch_199.pth` | `training/configs/o2immuvis_512.yaml` |
| ImmuVis-768 | `immuvis_768`; `vanilla_wide`, `van768`, `van768pxshuf` | `checkpoint-vanilla-wide-zs-hn-epoch_199.pth` | `training/configs/immuvis_768.yaml` |
| ImmuVis-1536 | `immuvis_1536`; `vanilla_1536_pxshuf`, `van1536` | `checkpoint-vanilla-1536-pxshuf-zs-hn-epoch_199.pth` | `training/configs/immuvis_1536.yaml` |
| base models with the progressive decoder | suffix `_progressive`; `progdec` | | `training/configs/immuvis_{768,1536}_progressive.yaml` |
| O2-ImmuVis-512, four stem blocks | `o2immuvis_512_stem4`; `V3ma4`, `ma4` | | `training/configs/ablations/o2immuvis_512_stem4.yaml` |
| ImmuVis-1536 (progressive decoder), one stem block | `immuvis_1536_progressive_stem1`; `ma1` | | `training/configs/ablations/immuvis_1536_progressive_stem1.yaml` |
| ablation without transition non-linearities | `no_transition_act`; `noact` | | `training/configs/ablations/o2immuvis_256_no_transition_act.yaml` |
| Fourier-ELU ablation | `fourier_elu`; `fourier` | | `training/configs/ablations/o2immuvis_256_fourier_elu.yaml` |
| published ImmuVis Conv checkpoint | `immuvis_conv_published`; `603`, `beta603` | from the ImmuVis paper | |

Other code names: `pxshuf` is the pixel-shuffle decoder (the default, no suffix); `tta` is test-time
augmentation over the eight transformations of D4; `downpad64` (`dp` in stored run names) is the cell-typing
input at the training scale (the 32-px cell crop reduced by two and placed in an empty 64-px input).

Classes: `O2MultiplexAutoencoder` (formerly `EquivariantMultiplexAutoencoderV3` /
`FullyEquivariantMultiplexAutoencoderV3`), `O2MultiplexImageEncoder` (formerly
`EquivariantMultiplexImageEncoder`), `O2MultiplexImageDecoder` (formerly `EquivariantMultiplexImageDecoderV3`);
the base model keeps the upstream names (`MultiplexAutoencoder`, ...). The checkpoints store only tensors and
plain dictionaries, so these renames do not affect loading: the state-dict keys (attribute names) and the
`model_type` string `fully_equivariant_v3` stored in `model_config` are unchanged.

```python
from o2immuvis import load_model
model, model_config = load_model("checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth", device="cuda")
latent = model.encode(x, marker_ids)["output"]          # x: [B, C, 128, 128], marker_ids: [B, C]
recon = model.decode(latent, marker_ids)                # [B, C, 128, 128, 2]: mean and log-variance
```

## Reproducing the tables and figures

Commands run from the repository root. Costs are those of the thesis runs: "RTX 5000" is an NVIDIA RTX 5000
Ada (32 GB), "A100" an NVIDIA A100-SXM4-40GB.

### Training

```
torchrun --nproc_per_node=2 training/train.py training/configs/o2immuvis_256.yaml
```

| Model | Hardware | Time (200 epochs) |
|---|---|---|
| O2-ImmuVis-256 | 2 x RTX 5000 | about 2.1 h per epoch |
| O2-ImmuVis-512 (one or four stem blocks) | 2 x A100 | about 2.2 h per epoch, about 940 GPU-hours |
| ImmuVis-768 | 1 x A100 | about 0.25 h per epoch, about 48 GPU-hours |
| ImmuVis-1536 | 1 x A100 | about 0.29 h per epoch, about 62 GPU-hours |

`training/example_slurm.sh` is a generic example of a batch job.

### Chapter 5 and appendices

| Thesis item | Commands | Inputs | Cost |
|---|---|---|---|
| tab:loo, fig:loo-vs-epoch, tab:ma-depth, fig:ma-depth, fig:loo-per-marker | `python -m evaluation.virtual_staining.run_validation ...` per checkpoint (every 10th epoch), `python -m evaluation.virtual_staining.aggregate ...`; then `python -m figures.results --only loo ma-depth`, `python -m figures.results --tables`, `python -m figures.loo_per_marker` | checkpoints, SCCHN1 test split (`evaluation/virtual_staining/configs/panels_hn.yaml`) | about 6 min per checkpoint (RTX 5000, O2-ImmuVis-256) |
| tab:calibration, fig:calibration, fig:calibration-examples, qualitative examples (fig:loo-qualitative*) | `run_validation --save-maps-path ...`, then `python -m evaluation.calibration.extract --models ... --out ...` (and `evaluation.calibration.from_suite` for the four-block run); `python -m figures.loo_samples` | per-pixel maps of the LOO run (149 patches x 40 markers); selection of the examples (`samples_selection.csv`) | about 1 min CPU per model |
| tab:celltyping, fig:celltyping, fig:celltyping-perclass(-128m) | `python -m evaluation.celltyping.inference --config evaluation/celltyping/configs/<cohort>.yaml --model <model> ...`, `python -m evaluation.celltyping.tta ...` (base models), `python -m evaluation.celltyping.probe --config ... --folds 10`; `python -m figures.collect.results_dump`, `python -m figures.results --only celltyping-tta celltyping-perclass --tables` | cell tables and images of IMMUcan Phenotyping (NSCLC2), cords, danenberg | GPU inference per cohort and model; probes CPU (10 folds) |
| fig:width-matched, tab:width-matched | `python -m evaluation.celltyping.probe ... --pca <width> --pca-mode project`; `python -m figures.results --only width-matched --tables` | cell embeddings as above | CPU |
| tab:clinical, fig:clinical-scores, tab:clinical-width | `python -m evaluation.clinical.generate --config evaluation/clinical/configs/generate/<model>.yaml`, `python -m evaluation.clinical.tta_average ...` (base models with TTA), `python -m evaluation.clinical.probe --config evaluation/clinical/configs/probe/<model>.yaml --seed {42,7,123}`, `python -m evaluation.clinical.table --config evaluation/clinical/configs/table.yaml`; `python -m figures.collect.clinical_endpoints_dump`, `python -m figures.results --only clinical-scores` | images of cords and danenberg, clinical label table | GPU generation; probes CPU |
| tab:invariance, fig:invariance-flips | cells: `python -m evaluation.invariance.celltyping.rotation {subset,embed,probe,count} ...`; clinical: `python -m evaluation.invariance.clinical.{views,evaluate,summary} ...` (`tta_views`, `split_views`, `published` for the TTA, VirTues and published rows); VirTues cells: `python -m evaluation.virtues.celltyping_rot90 ...`; figure: `python -m figures.invariance_flips` | as cell typing and clinical | GPU (two views per patch for O2-ImmuVis-256 in the clinical set: about 59 ms per patch and view) |
| fig:equivariance-sweep | `python -m evaluation.latent.equivariance_sweep extract ...`, `... summary ...`; `python -m figures.latent.equivariance_sweep` | 8 cords images, checkpoints of O2-ImmuVis-256 and ImmuVis-768 | GPU |
| fig:latent-rotation-examples | `python -m evaluation.latent.latent_rotation_scan scan --cohort {cords,danenberg} ...`; `python -m figures.latent.latent_rotation_examples` | cords and danenberg images, checkpoints | GPU |
| fig:field-atlas, fig:field-atlas-samples | `python -m evaluation.latent.field_atlas {extract,copies,analyse} ...`; `python -m figures.latent.field_atlas`, `figures.latent.field_atlas_samples` | 32 training and 32 test cores, O2-ImmuVis-512 checkpoint | GPU, then CPU |
| tab:efficiency, parameter counts of tab:config and tab:exp-models | `python -m evaluation.cost.bench_efficiency --models ...`, `python -m evaluation.cost.count_params CHECKPOINT ...` | checkpoints | GPU, minutes |

### Chapter 4 and illustrations

| Thesis item | Command |
|---|---|
| fig:lifting-kernels | `python -m evaluation.latent.lifting_kernels --checkpoint ...`, then `python -m figures.latent.lifting_kernels` |
| fig:block-ops | `python -m figures.block_ops` |
| fig:hyperkernel-comparison | `python -m figures.hyperkernel_comparison` (`--check` compares the drawn pattern with escnn) |
| fig:field-function | `python -m figures.field_function` |
| fig:equivariance-error | `python -m figures.equivariance_error` (toy networks with random weights) |

`figures/README.md` lists for every figure the result files it reads and the script that writes them, and
maps the stored result names to the thesis names.

## Tests

`tests/test_equivariance.py` builds a small O2-ImmuVis encoder with random weights and checks that the eight
transformations of D4 applied to a random input change the invariant readout by no more than float32
round-off, and that the base encoder does not pass the same test.
