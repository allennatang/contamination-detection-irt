# Truong et al. MMLU calibration artifacts

These two CSV files are local copies of the calibration outputs in
`~/CODE/reeval/data/calibration_result/` from the reproduction repository for
Truong et al. (2025), *Reliable and Efficient Amortized Model-based Evaluation*.
They contain the MMLU difficulty values (`z_mmlu.csv`) and test-taker ability
values (`theta_mmlu.csv`).

## Provenance

- Copied into this project on 2026-11-17.
- Source repository: `~/CODE/reeval`, HEAD at copy time:
  `726cfe1ccedaa5576073665d9cda812d20a910c5`.
- The CSV files were ignored by the source repository's `.gitignore`, so that
  commit does not version the artifacts themselves. The hashes below identify
  the exact source files that were copied.
- Source `wc -l`: `z_mmlu.csv` 13,224 lines; `theta_mmlu.csv` 80 lines.
- The files each have one header (`z` and `theta`, respectively).

## SHA-256

- `theta_mmlu.csv`: `685fe09311ca79b0980a3516ffa552e2c996de1fc476eee59ed352b34f53e6b7`
- `z_mmlu.csv`: `326a590991d9156d7fcf0c5b1dd24f91ac27c882b7e214cca68c3f1b829a00e9`

These are calibration outputs, not the original benchmark dataset. Before
using `z` with this project's IRT item bank, verify the item alignment and
parameter conventions in the source calibration workflow.
