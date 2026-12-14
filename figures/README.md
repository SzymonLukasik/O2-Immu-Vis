# Figures

Scripts that draw the figures of chapters 4 and 5 and of the appendices from stored result files, and print the
numbers of some tables. No model is run here, except the toy networks with random weights of
`fig-equivariance-error`. The figures of the latent-space analyses (`fig-lifting-kernels`,
`fig-equivariance-sweep`, `fig-latent-rotation-examples`, `fig-field-atlas`, `fig-field-atlas-samples`) are in
`figures/latent/`.

Run from the repository root:

    python -m figures.results --out DIR
    python -m figures.loo_samples --out DIR

## Common options and environment

| Option | Environment variable | Meaning |
|---|---|---|
| `--out DIR` | `THESIS_FIGURES_OUT` | output directory; figures are written as `<thesis name>.pdf` |
| `--png` | | also write a PNG preview next to each PDF |
| `--font-dir DIR` | `THESIS_FONT_DIR` | directory with the Latin Modern Roman files `lmroman10-*.otf` (in TeX Live or TinyTeX: `<texmf-dist>/fonts/opentype/public/lm`). Without it the next serif family of `thesis.mplstyle` is used (finally DejaVu Serif): the content of the figures is the same, the text and therefore the layout differ from the thesis. |
| input options | `THESIS_RESULTS` | root of the stored results; the default of every input option is a path under it (below) |

`thesis.mplstyle` sets the sizes for the text width of the thesis (6.10 in), so the figures are included at
their own size. `common/` holds the style and output handling (`style.py`), the model colours and labels
(`theme.py`), the lookup of input files (`inputs.py`) and the escnn set-up shared by the figures with steerable
layers (`steerable.py`).

## Figures, inputs and the scripts that produce the inputs

Default locations are relative to `$THESIS_RESULTS`. The per-marker tables of virtual staining are looked up by
file name in the directories given to `--loo-dir` (default `virtual_staining/per_marker/`).

| Figure / table | Script | Input files | Produced by |
|---|---|---|---|
| fig-loo-vs-epoch, tab:loo | `results.py` (`--only loo`; `--tables`) | `aggregated_per_marker_f256_e*.csv`, `athena_loo_per_marker_reference_2026-10-22.csv`, `athena_loo_per_marker_addendum_2026-11-24.csv`, `athena_loo_per_epoch_V3ma4_2026-12-03.csv`, `athena_loo_per_epoch_van1536ma1s2progdec_2026-12-03.csv`, `athena_loo_per_marker_by_epoch_V3ma4_2026-12-03.csv` | `evaluation/virtual_staining/run_validation.py` (every 10th epoch), per-marker aggregation by `evaluation/virtual_staining/aggregate.py` |
| fig-ma-depth, tab:ma-depth | `results.py` (`--only ma-depth`; `--tables`) | the same tables | as above |
| fig-celltyping-tta, tab:celltyping | `results.py` (`--only celltyping-tta`; `--tables`) | `collected/results_data.json` | `figures/collect/results_dump.py` from the `crossval_*.npy` of `evaluation/celltyping/probe.py` (embeddings: `evaluation/celltyping/inference.py`, TTA: `tta.py`) |
| fig-celltyping-perclass, fig-celltyping-perclass-128m | `results.py` | `collected/results_data.json`, `collected/perclass_data.json` | `figures/collect/results_dump.py` |
| fig-width-matched, tab:width-matched | `results.py` (`--only width-matched`; `--tables`) | `collected/results_data.json` (runs `*_pcaproj768_cv10`, `*_pcaproj1536_cv10` of `evaluation/celltyping/probe.py --pca N --pca-mode project`) | `figures/collect/results_dump.py` |
| fig-clinical-scores | `results.py` (`--only clinical-scores`) | `collected/clinical_endpoints.csv`, `collected/results_data.json` | `figures/collect/clinical_endpoints_dump.py` from the `clinical_cv_results.csv` of `evaluation/clinical/probe.py` (embeddings: `evaluation/clinical/generate.py`) |
| fig-calibration (numbers of tab:calibration printed) | `loo_samples.py` | `virtual_staining/samples/o2immuvis_256/`, `virtual_staining/samples/final/`, `calibration/suite_o2immuvis_512_stem4_e199/` | `evaluation/calibration/extract.py` (from the maps of `run_validation.py --save-maps-path`); suite tables converted by `evaluation/calibration/from_suite.py`; `compare_summary.csv` comes from the calibration suite of the source repository, which is not part of this repository |
| fig-calibration-examples, fig-loo-qualitative-128m, fig-loo-qualitative-selected, fig-loo-qualitative-selected-more | `loo_samples.py` | `virtual_staining/samples/picks_e199/` (selection `selection_e199.csv` as `samples_selection.csv`) | `evaluation/calibration/extract.py` |
| fig-loo-qualitative | `loo_samples.py` | `virtual_staining/samples/final/`, `virtual_staining/samples/o2immuvis_256/`, `virtual_staining/per_patch/f256_e199_full.csv`, `virtual_staining/per_patch/van768pxshuf_e199_full.csv` | `evaluation/calibration/extract.py`; per-patch tables of `run_validation.py` |
| fig-loo-per-marker | `loo_per_marker.py` | `athena_loo_per_marker_by_epoch_V3ma4_2026-12-03.csv`, `athena_loo_per_marker_reference_2026-10-22.csv` | as fig-loo-vs-epoch |
| fig-invariance-flips | `invariance_flips.py` | none: the numbers of tab:invariance are written in the script | `evaluation/invariance/`, `evaluation/virtues/` |
| fig-block-ops | `block_ops.py` | none (illustration) | |
| fig-hyperkernel-comparison | `hyperkernel_comparison.py` (`--check` compares the drawn pattern with escnn) | none | |
| fig-field-function | `field_function.py` | none (computed with escnn) | |
| fig-equivariance-error | `equivariance_error.py` | none (toy networks, random weights with fixed seeds, synthetic image) | |

`results.py --tables` prints the numbers of tab:celltyping, tab:width-matched, tab:loo (all columns), tab:ma-depth
and the epoch-79 values quoted in the text of the ablation section.

## Stored names

The result files keep the names under which the runs were stored.

| Stored name | Model in the thesis |
|---|---|
| `f256`, `f256_e199`, run names `C_f256e199dp_*`, family `v3_256` | O2-ImmuVis-256 |
| `V3`, `V3_e199`, run names `C_v3512e199dp_*`, family `v3_512` | O2-ImmuVis-512 |
| `V3ma4` | O2-ImmuVis-512 with four stem blocks |
| `van768pxshuf`, run names `C_van768e199dp_*`, family `van768` | ImmuVis-768 |
| `van768progdec` | ImmuVis-768 with the progressive decoder |
| `van1536pxshuf`, run names `C_van1536e199dp_*`, family `van1536` | ImmuVis-1536 |
| `van1536progdec` | ImmuVis-1536 with the progressive decoder (four stem blocks) |
| `van1536ma1s2progdec`, `van1536ma1progdec` | the same with one stem block, second and first run |
| `V3f256noact`, `V3f256fourier` | O2-ImmuVis-256 without transition non-linearities, with Fourier-ELU |
| `..._ttadp_...`, `..._e199ttadp_...` | base model with 8-view TTA |
| `dp` in a run name | input format `downpad64`: cell crop reduced 2x and padded to 64 px (training scale) |
| `_pcaproj768`, `_pcaproj1536` | equivariant embedding projected by PCA to the width of the base model |

## Collectors (`figures/collect/`)

    python -m figures.collect.results_dump [--celltyping-dir nsclc2=DIR cords=DIR danenberg=DIR] [--out-dir DIR]
    python -m figures.collect.clinical_endpoints_dump [--clinical-dir DIR] [--out-dir DIR]

Defaults: `celltyping/<cohort>/` (with `crossval/crossval_<run>.npy`), `clinical/` (with
`probe/<model>/s<seed>/clinical_cv_results.csv` as written by `evaluation/clinical/probe.py`, or, for the stored
thesis results, `<run>_regul/clinical_cv_results.csv`) and `collected/`. `sources.py` lists the clinical result
directories and model names per model.
