# M4.4 — Frozen similarity-split RF reference (fit-only)

## Status and scientific purpose

M4.3 froze a Tanimoto 0.80 connected-component/same-Murcko-scaffold partition of the **same** 10,866 curated EGFR/HER2 molecules. This milestone produces the **first new fit-only reference baseline**, *not* a final model or confirmatory test result. Historical M3 scaffold results stay unchanged.

The frozen assignments are:

| Data role | n | Allowed use in M4.4 |
|---|---:|---|
| Fit | 5,210 | 5-fold OOF training/evaluation **only** |
| Calibration | 1,737 | No potency parsed |
| Threshold | 1,737 | No potency parsed |
| Development validation | 1,096 | No potency parsed |
| Retrospective test | 1,086 | No potency parsed; not an independent test |

## Provenance and leakage guardrails

1. Checks source dataset digest `83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8`.
2. Checks M4.0 manifest digest `ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327`.
3. Checks M4.1 fit CV digest `596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86`.
4. Requires the `FROZEN_FOR_FIT_ONLY_DEVELOPMENT` M4.3 receipt and frozen 5-role counts.
5. Checks all original Murcko scaffold and similarity groups stay within one role; all fit-only groups stay within one CV fold.
6. Parses accepted experimental pIC50 **only for fit-role rows** after matching structure ID, scaffold and masks.
7. Does not use calibration, threshold, validation or test potency for data selection, RF fitting or scoring.
8. Does not create, unlock, or consume another test. This is OOF CV, not an independent test.

## Fixed reference specification (no M4 tuning yet)

- Radius-2, chirality-aware, 2,048-bit RDKit Morgan fingerprints.
- Two separate `RandomForestRegressor` models; one for measured EGFR, one for measured HER2. Missing target labels excluded from that target's fit only; held-out predictions computed for both targets.
- `n_estimators=200`, `max_features='sqrt'`, `random_state=714`, `n_jobs=-1`, scikit-learn defaults for remaining RF options.
- No reuse of previous scaffold-optimized RF hyperparameters as a new M4-validated setting. Model architecture choice is still influenced by prior M3 experience; comparisons on this reused source cohort are retrospective.
- Five frozen, similarity-grouped CV folds (1,042 holdout molecules per fold), no refitting on holdout labels.
- Per-target out-of-fold MAE and Spearman; dual-average-precision calculated **only on molecules with both observed targets**, with strictly `egfr_pic50 > 6 AND her2_pic50 > 6`.
- Dual score `min(pred_egfr,pred_her2) - 6` is **deterministic**; PAT-style uncertainty-adjusted utility needs fresh calibration later.
- Group-macro MAE averages absolute error within similarity groups and then across eligible groups; compare alongside molecule-weighted MAE. Inspect concentration of fold 0's 727-molecule component.

## Run from Windows PowerShell repo root

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_rf_cv.py
uv run --locked --group gnn ruff check scripts/run_similarity_rf_cv.py ml/tests/test_similarity_rf_cv.py

$dataset = 'data/interim/M2_1_scaffold_split_molecules.csv'
$manifest = 'data/interim/M4_0_similarity_080_candidate_manifest.csv'
$cv = 'reports/milestones/M4_1_similarity_080_integrity_fit_cv_folds.csv'
$freeze = 'reports/milestones/M4_3_similarity_080_FROZEN.json'
$out = 'reports/milestones/M4_4_similarity_080_RF_fit_only'

uv run --locked --group gnn python scripts/run_similarity_rf_cv.py `
  --dataset $dataset --manifest $manifest --fit-cv $cv --freeze $freeze `
  --out-prefix $out --preflight

uv run --locked --group gnn python scripts/run_similarity_rf_cv.py `
  --dataset $dataset --manifest $manifest --fit-cv $cv --freeze $freeze `
  --out-prefix $out
```

## Outputs

- `M4_4_similarity_080_RF_fit_only.json` — config, provenance, fold/overall metric summaries, group concentration diagnostics and limitations.
- `M4_4_similarity_080_RF_fit_only_oof_predictions.csv` — all fit-role molecules, two OOF predictions, accepted training labels/masks and groups. **Do not push this molecule-level activity table to public GitHub by default.**
- `M4_4_similarity_080_RF_fit_only_group_metrics.csv` — grouped MAE and counts.

Existing output files cause a refusal to overwrite; preserve the first reference run's provenance. Keep all M3 locked-test files unchanged.

## Next stages

1. Inspect OOF fold metrics and largest-component contribution; do not alter frozen split in response to performance.
2. Run similarity-CV GINE using exactly these folds, with train-fold-only inner stopping. Compare molecule-matched OOF errors and dual AP to RF.
3. Select ensemble weights **only using fit-role CV**; final refit on fit, calibrate on reserved calibration, and use threshold data solely for declared decision rules.
4. Adapt Homework 11 `min(one-sided EGFR lower bound, one-sided HER2 lower bound) - 6` to the **new fitted models**, recalibrating one-sided factors; assess top-K observed dual-active enrichment and diversity on permitted evaluation data. Do not reuse earlier PAT calibration constants.
5. Because original source cohort's test labels were examined in M3, the M4 test is **retrospective**, not pristine confirmation. Seek external data for a genuinely fresh holdout.
