# M4.6 — Fit-only similarity-disjoint ensemble weight selection

**Inputs:** Frozen M4.3 receipt, M4.0 manifest, M4.1 fit CV assignment, and M4.4/M4.5 OOF reports and prediction CSVs. Only **FIT** labels are used, and no models are trained.

**Primary model selection criterion:** lowest equal-target pooled OOF MAE across a fixed coarse RF-weight grid `[0, .25, .50, .75, .90, 1]`. Each weight mixes **RF** and **GINE** predictions for both EGFR and HER2. A tie favors more RF. Dual AP and group-macro MAE are *diagnostics*, not selection objectives. The grid is a development choice made after the M4 reference benchmark was observed; selection is therefore exploratory and cannot be described as prespecified before M4 experiments.

**Interpretation:** OOF scores for the *selected* model are no longer independent evaluation metrics; only withheld development validation (exploratory) or genuinely external untouched cohort can evaluate the chosen weight. Existing M3 test and the new M4 retrospective test are not pristine external confirmation.

**Not included:** Conformal/PAT one-sided calibration, threshold selection, new full-fit model checkpoints, multi-objective final candidate ranking, or molecule generation. Those follow the weight selection. Historical PAT/RF calibration quantiles do **not** transfer to the newly trained M4 ensemble.

## PowerShell from repo root

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_ensemble_selection.py
uv run --locked --group gnn ruff check scripts/select_similarity_ensemble.py ml/tests/test_similarity_ensemble_selection.py

$base = "reports/milestones"
$common = @(
  "--manifest", "data/interim/M4_0_similarity_080_candidate_manifest.csv",
  "--fit-cv", "$base/M4_1_similarity_080_integrity_fit_cv_folds.csv",
  "--freeze", "$base/M4_3_similarity_080_FROZEN.json",
  "--rf-json", "$base/M4_4_similarity_080_RF_fit_only.json",
  "--gine-json", "$base/M4_5_similarity_080_GINE_fit_only.json",
  "--rf-oof", "$base/M4_4_similarity_080_RF_fit_only_oof_predictions.csv",
  "--gine-oof", "$base/M4_5_similarity_080_GINE_fit_only_oof_predictions.csv",
  "--out-prefix", "$base/M4_6_similarity_080_ensemble_selection"
)
uv run --locked --group gnn python -m scripts.select_similarity_ensemble @common --preflight
uv run --locked --group gnn python -m scripts.select_similarity_ensemble @common
```

Outputs: JSON evidence, weight-grid aggregate CSV, selected OOF predictions CSV (keep molecule-level CSV local). The script refuses overwrites and validates hashed provenance and every FIT molecule/fold/mask/label alignment. Preflight does not read OOF potency.
