# IRT-Based Contamination Detection

This repository contains code and experiment artifacts for studying whether item response theory (IRT) can detect benchmark contamination in language models. The experiment compares IRT-based signals with likelihood-based membership inference on matched MMLU items.

## Experiment overview

The MMLU test items are split into three groups within subject and difficulty strata:

- **MEMBER**: items used to fine-tune a model adapter.
- **NONMEMBER**: clean matched comparison items.
- **ANCHOR**: clean items used to estimate model ability for anchored residual analyses.

The main IRT measures are the difference in estimated ability between MEMBER and NONMEMBER items, and the difference in their correctness residuals relative to ability estimated on ANCHOR items. Likelihood-based membership scores are included as comparisons. Existing score tables cover a base model and selected fine-tuning checkpoints.

## Repository layout

```text
src/icd2/       IRT, scoring, membership inference, transforms, and dataset helpers
scripts/        Scoring, adapter training, and transform verification entry points
tests/          Offline unit tests using synthetic examples
data/splits/    Frozen item assignment manifests for seeds 0–4
data/calibration/  Calibration artifacts and their provenance
results/        Per-item score tables and summaries from recorded runs
```

Model checkpoints, virtual environments, logs, caches, notebooks with machine-specific paths, and private working notes are excluded. Adapter weights are not included; model access and substantial GPU resources are needed to rerun training and scoring.

## Setup

Python 3.10 or newer is required. The project uses `uv` and pins its direct dependencies in `pyproject.toml` and `uv.lock`.

```bash
uv sync --extra dev
uv run python scripts/score.py --help
```

The scripts may require access to the Hugging Face datasets and model named in their arguments. Model access terms apply. A CUDA-enabled GPU is recommended for full-model scoring and training; CPU tests use synthetic inputs.

## Existing results

`results/*_summary.json` contains compact run summaries. The CSV files contain per-item log-likelihood and membership-inference scores. Run details and input split assignment are in the corresponding `data/splits/` manifests. These are recorded experiment outputs; exact reproduction depends on the model revision, dataset revisions, hardware, and library versions available when rerunning.

## Data and attribution

The split manifests use item identifiers and IRT parameters derived from the AllenAI `fluid-benchmarking` MMLU calibration data. Calibration artifacts under `data/calibration/truong_2025/` include their own provenance notes. The experiment also loads MMLU from Hugging Face at runtime. Review upstream dataset and model terms before redistribution or reuse.

## License

No license has been selected for this repository. Until one is added, copyright and other rights remain with their respective owners; public visibility alone does not grant permission to reuse the code or data.
