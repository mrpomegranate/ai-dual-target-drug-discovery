# M4.9 — Freeze a dual-activity decision threshold on THRESHOLD role only

**Scope:** Select a classification cutoff for the **existing, calibrated** 90% Morgan RF / 10% GINE predictor, using the independently reserved M4 `threshold` role. Never retrain the models or recalibrate the M4.8 correction factors. The PAT ranking score itself remains unchanged.

## Historical frozen data and provenance

- Molecular data (unchanged): 10,866 curated structures; source SHA-256 `83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8`.
- Similarity partition: 0.80 Morgan ECFP4 Tanimoto, with same-scaffold union; M4 manifest SHA-256 `ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327`.
- Fit-only CV SHA-256 `596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86`.
- Fit 5,210; calibration 1,737; **threshold 1,737**; development validation 1,096; retrospective test 1,086.
- Model: three M4.7 final models, RF weight 0.90, GINE 0.10; checkpoint checksums checked before unpickling local RF bundles.
- Fresh M4.8 calibration: EGFR 1,448 labeled, one-sided normalized q = **1.421641002678789**, 90% two-sided half-width **1.408164923800408**. HER2 508 labeled, q = **1.3957928322345863**, half-width **1.1349800484459713**. These quantities are from calibration, not refitted in M4.9.
- Threshold role has 1,448 EGFR labels, 508 HER2 labels, 219 paired. Missing labels are never assumed inactive. True dual-active is **both observed pIC50 > 6**, not >= 6.

## Method

The fixed symmetric Homework 11-inspired joint score for each molecule is

`U(x) = min(ensemble_EGFR(x) - q_EGFR * max(RF_tree_spread_EGFR(x), 0.10), ensemble_HER2(x) - q_HER2 * max(RF_tree_spread_HER2(x), 0.10)) - 6`.

The ensemble predictions use weight `(RF, GINE) = (0.9, 0.1)`. RF tree spread is a proxy for model disagreement, not a calibrated posterior SD.

1. Verify exact model-checkpoint hashes, dataset/partition/CV/freeze hashes, and that the supplied M4.8 receipt has the expected model provenance and calibration-only source role.
2. Read pIC50 only for **threshold** molecules; other roles' label text is never parsed.
3. Predict all 1,737 threshold molecules, compute M4.8-based lower-bound scores, and evaluate paired-only labels.
4. **Select binary cutoff** by maximizing F1 over all unique fixed PAT utility scores among **219 experimentally paired threshold examples**. On exact F1 ties, choose the **higher** cutoff. Decision is `U(x) >= cutoff`.
5. Report F1, precision, recall, and confusion counts for the selected cutoff **as development-set estimates only**. The score `U(x) > 0` is also reported as a pre-declared physically interpretable reference; `>=0` is used for its table for consistent binary decision semantics.
6. As fixed descriptive comparisons, report deterministic vs PAT utility Precision@K, Recall@K, enrichment, and unique scaffold/similarity-group counts at K = 10, 20, 40, restricted to **paired measured** threshold examples. The ranking score and these K values must **not** be changed based on the threshold results.
7. No threshold-role outcome can be used to retune q, ensemble weights, RF/GINE hyperparameters, grouping, or the ranking-score formulation.

**Important:** Binary F1 selection optimizes a different task than top-K virtual-screening enrichment. The selected binary cutoff does **not** change the underlying PAT ranking order. A fitted threshold can even be negative; do not interpret its positivity as a certified potency guarantee.

## Installation and tests

Extract the ZIP into the repo root without overwriting prior M4 files:

```powershell
Expand-Archive -Path "$HOME\Downloads\M4_9_similarity_PAT_threshold_selection.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_similarity_pat_threshold.py
uv run --locked --group gnn ruff check scripts/select_similarity_pat_threshold.py ml/tests/test_similarity_pat_threshold.py
```

Run full independent provenance preflight, then threshold-role-only selection:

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
  "--model-dir", "artifacts/models",
  "--out-prefix", "$base/M4_9_similarity_080_PAT_threshold"
)
uv run --locked --group gnn python -m scripts.select_similarity_pat_threshold @common --preflight
uv run --locked --group gnn python -m scripts.select_similarity_pat_threshold @common --device cuda
```

All three output files use the M4.9 prefix and refuse to overwrite existing artifacts:

- `M4_9_similarity_080_PAT_threshold.json`: threshold and frozen provenance, metrics clearly labeled development-only.
- `M4_9_similarity_080_PAT_threshold_threshold_predictions.csv`: **molecule-level labels and predictions; keep local / review before publishing**.
- `M4_9_similarity_080_PAT_threshold_ranking_at_k.csv`: fixed top-K ranking diagnostics.

## Scientific interpretation and next step

This stage is only threshold selection. Its apparent F1/Precision@K/AP may be optimistic on threshold data. Evaluate **the frozen model, utility and binary cutoff** on the M4 development-validation role next (M4.10), including pIC50 MAE, Spearman, Precision@K, group-macro MAE and uncertainty coverage. The M4 retrospective test reuses a historically inspected molecule cohort, so it is not an independent confirmatory experiment. True independent confirmation requires a new external cohort.
