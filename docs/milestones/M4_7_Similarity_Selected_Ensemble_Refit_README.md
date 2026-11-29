# M4.7 — Refit selected similarity-cluster RF/GINE model (FIT only)

**Status:** implementation ready; run on local machine with the real curated dataset. This stage is **not** calibration, independent validation, retrospective testing, nor molecular generation.

## Frozen inputs

- Curated dataset SHA-256: `83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8`
- M4.0 similarity-manifest SHA-256: `ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327`
- M4.1 fivefold fit-CV SHA-256: `596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86`
- Fit role: 5,210 molecules, with EGFR n=4,343 and HER2 n=1,524 accepted potency measurements.
- Selected M4.6 weight: RF **0.90**, GINE **0.10**, using balanced OOF MAE (EGFR/HER2 equal target weight) on fit-only development OOF.
- M4.5 GINE selected inner-stop epochs: [61, 34, 14, 48, 53]. Use **median 48** for final full-fit GINE training. The 48-epoch policy is fixed before fitting M4.7 and is not selected using calibration or validation labels.

## Implementation behavior

1. Load M4.3 freeze metadata, confirm exact dataset and manifest/fold hashes.
2. Check M4.4/M4.5 reference JSON and M4.6 selection JSON, including file-hash links. **Preflight reads zero potency values.**
3. Load only **fit-role** experimental potency. Neither calibration, threshold, validation nor retrospective-test labels are parsed.
4. Train two independent `RandomForestRegressor`s (Morgan radius2, 2048 bits, chirality, 200 trees, `max_features='sqrt'`, seed714) on each target's observed fit-only labels.
5. Build 5,210 GINE PyG graphs and train a **fresh** 3-layer edge-aware GINE on all fit-role graphs for 48 epochs (the previous M4.5 batch/loss/seed/config). Missing target labels are ignored through masked Huber loss.
6. Save RF joblib objects containing model and metadata, a GINE `state_dict` checkpoint with graph schema, and a JSON training report containing hashes. **Nothing is calibrated or evaluated at this stage.**

## Commands (PowerShell, from repository root)

```powershell
$base = "reports/milestones"
$common = @(
  "--dataset", "data/interim/M2_1_scaffold_split_molecules.csv",
  "--manifest", "data/interim/M4_0_similarity_080_candidate_manifest.csv",
  "--fit-cv", "$base/M4_1_similarity_080_integrity_fit_cv_folds.csv",
  "--freeze", "$base/M4_3_similarity_080_FROZEN.json",
  "--rf-json", "$base/M4_4_similarity_080_RF_fit_only.json",
  "--gine-json", "$base/M4_5_similarity_080_GINE_fit_only.json",
  "--selection", "$base/M4_6_similarity_080_ensemble_selection.json",
  "--out-prefix", "$base/M4_7_similarity_080_refit",
  "--model-dir", "artifacts/models"
)

uv run --locked --group gnn pytest -q ml/tests/test_similarity_selected_refit.py
uv run --locked --group gnn ruff check scripts/refit_similarity_ensemble.py ml/tests/test_similarity_selected_refit.py
uv run --locked --group gnn python -m scripts.refit_similarity_ensemble @common --preflight
uv run --locked --group gnn python -m scripts.refit_similarity_ensemble @common --device cuda
```

The execution creates:

- `artifacts/models/M4_7_similarity_080_RF_EGFR.joblib`
- `artifacts/models/M4_7_similarity_080_RF_HER2.joblib`
- `artifacts/models/M4_7_similarity_080_GINE_fit_only.pt`
- `reports/milestones/M4_7_similarity_080_refit.json`

These model files contain fitted weights, are not appropriate for ordinary Git tracking, and should be backed up separately. The script will refuse to overwrite existing M4.7 artifacts. Do not rerun and overwrite checkpoints to improve apparent results.

## Next phase: M4.8 calibration and PAT utility

Using only the reserved 1,737 calibration molecules, load these exact checkpoint hashes and compute new EGFR and HER2 one-sided lower-bound factors for the **selected 90/10 ensemble**. Preserve the HW11 symmetric rule:

`U(x) = min(L_EGFR(x), L_HER2(x)) - 6.0`, with `L_t(x) = pred_t(x) - q_t * scale_t(x)`.

A possible scale proxy is RF tree-to-tree spread multiplied by its ensemble coefficient and floored at 0.10. This is **not** a complete uncertainty model for GINE; calibration checks are essential. Any 95% marginal-to-90% joint union-bound interpretation needs exchangeability assumptions not established under chemical shift.

Decision thresholds/top-K rules must be established only with the reserved threshold subset after calibration. M4 development validation is exploratory; the retrospective test comes from a previously consumed source cohort, so it cannot support claims of independent confirmation. Do not use validation to change weights, cutoff, 48-epoch policy, or calibration factors.
