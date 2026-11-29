# M4.10 — Frozen similarity-clustered development validation

## Scientific purpose

Evaluate, without retuning, the complete M4 similarity-separated EGFR/HER2 virtual-screening system:

- Immutable M4.0–M4.3 dataset and grouping (ECFP4/Morgan radius 2, 2,048 bits, chirality, 0.80 Tanimoto cutoff, original scaffold union; seed 714).
- M4.6 selected RF90/GINE10 predictor, refitted on **5,210 fit-only molecules** in M4.7.
- M4.8 newly estimated independent calibration corrections, trained on **1,737 calibration-role molecules**.
- M4.9 symmetric uncertainty-adjusted utility cutoff, selected using **1,737 threshold-role molecules**, of which 219 have both accepted labels.
- M4.10 validation-only performance on **1,096 development-validation molecules**: 871 measured EGFR, 348 measured HER2, 123 measured against both.

**Exploratory evaluation, not independent confirmation.** The underlying M2.1 source cohort and its earlier M3 test have previously been analyzed. The M4 retrospective `test` role remains unused by this script and should not be described as a pristine new test.

## Installation

Extract the ZIP at the project root, retaining folder structure. It adds only:

```
scripts/evaluate_similarity_dev_validation.py
ml/tests/test_similarity_dev_validation.py
docs/milestones/M4_10_Similarity_Development_Validation_README.md
```

## Tests

PowerShell:

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_dev_validation.py
uv run --locked --group gnn ruff check scripts/evaluate_similarity_dev_validation.py ml/tests/test_similarity_dev_validation.py
```

## Preflight

From the repository root:

```powershell
$base = "reports/milestones"
$common = @(
  "--dataset", "data/interim/M2_1_scaffold_split_molecules.csv",
  "--manifest", "data/interim/M4_0_similarity_080_candidate_manifest.csv",
  "--fit-cv", "$base/M4_1_similarity_080_integrity_fit_cv_folds.csv",
  "--freeze", "$base/M4_3_similarity_080_FROZEN.json",
  "--selection", "$base/M4_6_similarity_080_ensemble_selection.json",
  "--refit", "$base/M4_7_similarity_080_refit.json",
  "--calibration", "$base/M4_8_similarity_080_calibrated_utility.json",
  "--threshold", "$base/M4_9_similarity_080_PAT_threshold.json",
  "--model-dir", "artifacts/models",
  "--out-prefix", "$base/M4_10_similarity_080_dev_validation"
)
uv run --locked --group gnn python -m scripts.evaluate_similarity_dev_validation @common --preflight
```

Expected `PREFLIGHT_PASSED` with `potency_labels_parsed: false`, `validation_molecules_expected: 1096`, frozen cutoff near `-1.3333364463775563` and SHA-256 model/threshold provenance matching prior artifacts.

## Execute once without any further selection or retuning

```powershell
uv run --locked --group gnn python -m scripts.evaluate_similarity_dev_validation @common --device cuda
```

Refuses to overwrite existing M4.10 outputs. Preflight confirms hashes **before** potency access. In the evaluation path, the reader checks all molecule IDs and masks but **parses numeric pIC50 values only for records marked `validation`**. The `test` role is completely excluded from prediction and evaluation.

## Outputs

- `reports/milestones/M4_10_similarity_080_dev_validation.json` — provenance and evaluation metrics, no per-molecule labels.
- `..._validation_predictions.csv` — model predictions, intervals, utility and observed validation labels **(keep local; verify redistribution rights)**.
- `..._ranking_at_k.csv` — paired validation Precision/Recall@K for deterministic and PAT utility rules at prespecified K = 10, 20, 40.
- `..._similarity_group_metrics.csv` — molecule count, target MAE and interval coverage for each validation similarity group.

## Metrics and interpretation

- EGFR/HER2 observed-label MAE, Spearman, group-macro MAE; no missing-target imputation.
- Target-specific two-sided 90% nominal interval empirical coverage/width, and one-sided 95% marginal lower-bound empirical coverage, **not guaranteed OOD**.
- Measured-pair simultaneous one-sided lower-bound coverage, diagnostic only.
- Paired EGFR/HER2 dual-activity AP for deterministic and uncertainty-adjusted utility, with prevalence.
- Frozen threshold cutoff confusion matrix, precision, recall, F1 on paired measured compounds. **Do not reselect the cutoff on validation.**
- Top K ranking and chemical diversity for paired measured molecules. **Do not alter scoring weights or K based on these results.**
- Similarity-group diagnostics to expose concentrated errors or coverage gaps.

**No independent external confirmation or wet-lab inhibition is claimed.** Continue to novel-molecule generation only after documenting generalization limitations and adding applicability-domain checks.
