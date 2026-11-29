# M4.8 — Calibrate selected RF90/GINE10 and define symmetric EGFR/HER2 utility

## Scientific position

M4.7 refit was completed on **5,210 FIT molecules** (4,343 EGFR labels; 1,524 HER2 labels) with RF weight `0.9`, GINE weight `0.1`, and **48 GINE epochs** (median of fit-only CV stopping epochs). Checkpoint hashes are recorded in `reports/milestones/M4_7_similarity_080_refit.json`.

M4.8 accesses **only the 1,737 frozen CALIBRATION molecules**, with 1,448 EGFR and 508 HER2 measured labels. The stage does **not** tune parameters, choose a decision cutoff, evaluate development-validation/test performance, or access the threshold/validation/retrospective-test potency labels.

It writes marginal calibration factors and a *PAT-inspired* symmetric joint-utility rule to score future candidate molecules. The prior Homework 11 quantiles **are not reused**; new factors are computed for the newly fitted M4.7 predictor.

## Methods

For every calibration molecule, predict both targets using the fixed ensemble:

`pred_t = 0.90 * RF_t + 0.10 * GINE_t`

For each target, compute `spread_t = max(std(predictions from 200 RF trees), 0.10)`. This is a **heuristic uncertainty proxy** for the entire ensemble, not a posterior standard deviation and not a coverage guarantee.

On records with a measured target `t`, compute one-sided normalized residuals:

`score_t = (pred_t - observed_t) / spread_t`

Use the finite-sample order statistic `k = ceil((n_t + 1) * 0.95)` to obtain `q95_t`, clipped below at zero to avoid optimistic lower bounds. For future candidates:

`lower_t = pred_t - q95_t * spread_t`

Define symmetric dual-target utility:

`U = min(lower_egfr, lower_her2) - 6.0`

A positive `U` indicates both **predicted conservative lower bounds** exceed the strict pIC50 6.0 threshold; it does not establish experimental dual activity. The utility can rank compounds regardless of whether the calibration record has both activity labels.

Separately calibrate per-target **nominal 90% two-sided** intervals using the 90th finite-sample quantile of absolute residuals, giving `pred_t ± half_width_t`.

Nominal simultaneous one-sided lower-bound 90% coverage through the union bound would require marginal validity/exchangeability conditions. **These are not established under chemical cluster shift.** The M4.8 calibration cohort is also group-imbalanced (one component is ~31% of calibration molecules). Therefore interpret all guarantees as **nominal**, and inspect group-conditional/held-out coverage during later validation.

## Prerequisites

Files must already exist:

- `data/interim/M2_1_scaffold_split_molecules.csv` (unchanged audited curation)
- `data/interim/M4_0_similarity_080_candidate_manifest.csv`
- `reports/milestones/M4_1_similarity_080_integrity_fit_cv_folds.csv`
- `reports/milestones/M4_3_similarity_080_FROZEN.json`
- `reports/milestones/M4_6_similarity_080_ensemble_selection.json`
- `reports/milestones/M4_7_similarity_080_refit.json`
- `artifacts/models/M4_7_similarity_080_RF_EGFR.joblib`
- `artifacts/models/M4_7_similarity_080_RF_HER2.joblib`
- `artifacts/models/M4_7_similarity_080_GINE_fit_only.pt`

Trusted local M4.7 artifacts only: loading joblib objects can execute code. The script verifies expected checkpoint hashes before attempting deserialization.

## PowerShell commands (run from repository root)

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_calibration_utility.py
uv run --locked --group gnn ruff check scripts/calibrate_similarity_utility.py ml/tests/test_similarity_calibration_utility.py

$base = 'reports/milestones'
$common = @(
  '--dataset', 'data/interim/M2_1_scaffold_split_molecules.csv',
  '--manifest', 'data/interim/M4_0_similarity_080_candidate_manifest.csv',
  '--fit-cv', "$base/M4_1_similarity_080_integrity_fit_cv_folds.csv",
  '--freeze', "$base/M4_3_similarity_080_FROZEN.json",
  '--selection', "$base/M4_6_similarity_080_ensemble_selection.json",
  '--refit', "$base/M4_7_similarity_080_refit.json",
  '--model-dir', 'artifacts/models',
  '--out-prefix', "$base/M4_8_similarity_080_calibrated_utility"
)

uv run --locked --group gnn python -m scripts.calibrate_similarity_utility @common --preflight
uv run --locked --group gnn python -m scripts.calibrate_similarity_utility @common --device cuda
```

Preflight reads only metadata, hashes and model-file bytes (to hash), **not any pIC50 fields or model pickles**. It must report `PREFLIGHT_PASSED`.

## Outputs

- `reports/milestones/M4_8_similarity_080_calibrated_utility.json`: marginal corrections, provenance, method and limitations.
- `reports/milestones/M4_8_similarity_080_calibrated_utility_calibration_predictions.csv`: local-only per-molecule calibration evidence (with observed labels). **Do not commit to public Git by default.**

No old M3 or M4.7 artifacts are overwritten. Re-execution refuses if output paths exist, to preserve the provenance of one calibration run.

## Subsequent gates

1. Freeze this utility method and calibration report.
2. Use the separate **threshold role** to choose any binary decision threshold or top-K operational rule; a raw utility score itself requires no binary threshold for ranking.
3. Evaluate on **development validation** for EGFR/HER2 MAE, Spearman, calibrated marginal and descriptive simultaneous coverage, Precision@K, Recall@K, observed dual-active prevalence, scaffold diversity, and large-component sensitivity.
4. The M4 retrospective test reuses previously examined M2.1 source molecules. **Do not claim fresh independent confirmation**. Use future external data for a new confirmatory test.
5. After scientific evaluation, the score may be applied to generated molecules with explicit applicability-domain checks and no implied biochemical binding confirmation.
