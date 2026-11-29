# M4.5 — Frozen similarity FIT-only GINE reference

## Goal

Train the **original M3 edge-aware GINE architecture** as a new, **fixed-reference** model on the same 5,210 M4-fit molecules and frozen 5 similarity-component-disjoint CV folds used in M4.4 RF. Compare aligned OOF performance for RF, GINE, and a *prespecified diagnostic* 75% RF / 25% GINE ensemble. This is model-development CV, **not** the final selected, calibrated or independently tested pipeline.

## Critical safeguards

- Do not alter original M2.1 dataset, M3 manifests or the M4.3 freeze file.
- M4.5 reuses `scripts/run_similarity_rf_cv.py` M4.4 for frozen ID, group, role and hash checks, parsing **only** `fit` pIC50 labels. The GINE script never opens other potency labels.
- Graph creation calls the existing M3 `molecule_to_graph`, but sets `graph.scaffold_group_id` to the **frozen similarity group** for inner stopping. This is intentional. The historical original Bemis–Murcko scaffold ID is retained separately in `graph.original_scaffold_group_id`.
- Each outer CV fold: choose epoch using an inner **similarity-group-held-out** portion of the 4,168 CV-training molecules, refit a *fresh* GINE for that selected epoch count on all 4,168, score the 1,042 outer holdouts **once**.
- RF predictions must match exactly the M4 fit-only molecule IDs, original scaffolds, SIM groups, folds, masks and observed fit labels; no permissive inner joins.
- No calibration, threshold, outer-validation or retrospective-test labels are read.
- 75/25 ensemble is only a prespecified reference; *do not* call it the tuned final ensemble. If weights will be tuned, specify a fit-only weight-selection procedure and account for selection optimism.
- Fold 0 is dominated by a 727-molecule SIM component. Retain molecule-weighted and group-macro metrics. The larger 546-molecule group in calibration also warrants group-level diagnostics later.
- M4 retrospective test is **not** independent external confirmation, because this source cohort and its earlier split were already inspected in M3.

## Installation and validation

Extract the ZIP from repo root, preserve the directory structure.

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_gine_cv.py
uv run --locked --group gnn ruff check scripts/run_similarity_gine_cv.py ml/tests/test_similarity_gine_cv.py
```

The included unit tests use synthetic molecules and check grouping, exact OOF alignment, masked labels and reference ensemble semantics. **Full CUDA GINE execution must still be performed in the user's actual pinned PyG environment**. The packaged script was syntax-checked, and its CPU-only integration tests passed in the authoring environment; this environment did not have PyTorch Geometric, so no successful GINE training is claimed.

## Preflight (does not parse potency)

```powershell
uv run --locked --group gnn python -m scripts.run_similarity_gine_cv `
  --dataset data/interim/M2_1_scaffold_split_molecules.csv `
  --manifest data/interim/M4_0_similarity_080_candidate_manifest.csv `
  --fit-cv reports/milestones/M4_1_similarity_080_integrity_fit_cv_folds.csv `
  --freeze reports/milestones/M4_3_similarity_080_FROZEN.json `
  --out-prefix reports/milestones/M4_5_similarity_080_GINE_fit_only `
  --preflight
```

## Five-fold GINE fitting (CUDA)

Requires completed M4.4 file `reports/milestones/M4_4_similarity_080_RF_fit_only_oof_predictions.csv`.

```powershell
uv run --locked --group gnn python -m scripts.run_similarity_gine_cv `
  --dataset data/interim/M2_1_scaffold_split_molecules.csv `
  --manifest data/interim/M4_0_similarity_080_candidate_manifest.csv `
  --fit-cv reports/milestones/M4_1_similarity_080_integrity_fit_cv_folds.csv `
  --freeze reports/milestones/M4_3_similarity_080_FROZEN.json `
  --rf-oof reports/milestones/M4_4_similarity_080_RF_fit_only_oof_predictions.csv `
  --device cuda `
  --max-epochs 80 `
  --patience 12 `
  --out-prefix reports/milestones/M4_5_similarity_080_GINE_fit_only
```

Four outputs:

- `M4_5_similarity_080_GINE_fit_only.json`: architecture, group provenance, epochs selected, GINE pooled/per-fold metrics.
- `M4_5_similarity_080_GINE_fit_only_oof_predictions.csv`: fit-only molecule-level GINE OOF predictions (keep local).
- `M4_5_similarity_080_GINE_fit_only_group_metrics.csv`: group-conditional errors.
- `M4_5_similarity_080_GINE_fit_only_matched_comparison.json`: same-molecule, same-fold RF/GINE/75-25 diagnostic comparison.

The runner refuses to overwrite previously written outputs. Do not open or tune on reserved-label partitions in this stage.

## After M4.5

Evaluate whether GINE adds any value to fixed-reference RF. Then do limited hyperparameter/weight selection *only within fit-role development*, refit selected models on all 5,210 fit molecules, calibrate one-sided target-specific lower bounds using the reserved 1,737 calibration molecules, use the 1,737 threshold-role molecules for any decision rule, then run exploratory validation. Connect the calibrated target lower bounds to the existing Homework-11 score:

`U = min(lower_bound_EGFR, lower_bound_HER2) - 6`.

Lower-bound calibration for the new GINE ensemble **must be refit**; neither the PAT project's RF calibrators nor the M3.7b conformal constants are transferable unchanged.
