# M5.1 — Inference-only BRICS virtual screening

**Research use only.** Score M5.0 BRICS candidates with the *unchanged* M4.11 RF90/GINE10 predictor, calibrated lower-bound PAT rule, and M4.9 binary cutoff. Generated molecules have **no measured EGFR/HER2 potency**; predictions must not be described as active inhibitors.

## Scientific boundaries

- **Inputs:** the M5.0 CSV (1,000 unscored candidate SMILES), M5.0 report, frozen M4.3/M4.6–M4.11 records, and three local M4.7 model checkpoints.
- **Provenance:** validate SHA-256 hashes of candidate CSV, dataset, frozen similarity assignments, M4.11 receipt, all model files, calibration, threshold and validation reports before scoring. Fail closed if any differ.
- **No leakage:** read **zero experimental potency labels**. The curated dataset is hashed (not read as molecular rows) in M5.1; all candidates are label-free. M5.0 previously used FIT labels to choose seed fragments, but M5.1 does not.
- **Predictor:** 90% target-specific Morgan fingerprint RF + 10% M3-schema GINE. GINE graph features use the original atom and bond encoders but contain **no target/y/y_mask**.
- **Uncertainty:** fresh M4.8 EGFR/HER2 normalized one-sided lower-bound factors, with RF tree spread floor 0.10; 90% marginal interval half-widths. These are *not valid guarantees for generated, OOD molecules*; M4 EGFR exploratory coverage was 84.6% at nominal 90%.
- **Ranking:** PAT utility = min(EGFR lower bound, HER2 lower bound) - 6, descending; fixed M4.9 flag `utility >= -1.3333364463775563`. A *negative* accepted utility is possible, and the flag is not biological activity confirmation.
- **Chemistry:** preserves M5.0 novelty and fit-similarity fields. Records simple SMARTS *review flags* (nitro, aldehyde, epoxide, peroxide, alkyl halide), unassigned stereocenters, and descriptive Tanimoto bands. These are not validated AD, safety, or synthesis prediction.
- **No further selection:** no model fitting, recalibration, hyperparameter tuning or threshold selection; a diverse top-20 shortlist is a distinct later milestone.

## Files included

- `scripts/score_similarity_brics.py` — inference-only driver; does not modify any M4 modules.
- `ml/tests/test_m5_brics_screening.py` — candidate integrity, formula, chemistry, no-label graph schema and output tests.

## Extract and verify (PowerShell, from project root)

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_1_BRICS_frozen_ensemble_screening.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_m5_brics_screening.py
uv run --locked --group gnn ruff check scripts/score_similarity_brics.py ml/tests/test_m5_brics_screening.py
```

## Preflight

```powershell
uv run --locked --group gnn python -m scripts.score_similarity_brics --preflight
```

Expected `M5_1_PREFLIGHT_PASSED`, with 1,000 candidates, `potency_labels_parsed: false` and `model_predictions_calculated: false`. This verifies model hashes and all frozen receipts **without loading the joblib/PyTorch models**.

## Score all 1,000 new molecules (GPU)

```powershell
uv run --locked --group gnn python -m scripts.score_similarity_brics --device cuda
```

Produces (refuses overwrite):

- `reports/milestones/M5_1_similarity_080_BRICS_screened.json`
- `reports/milestones/M5_1_similarity_080_BRICS_screened_scored_candidates.csv`

Scores every candidate, even those with poor fingerprint similarity, but flags chemical/reliability caveats. CSV is *ranked by PAT utility* and includes both target RF/GINE/ensemble pIC50, tree spread, lower bounds, nominal prediction intervals, and cutoff flag. All columns are **computational**, not measured.

Optional CSV preview:

```powershell
Import-Csv reports/milestones/M5_1_similarity_080_BRICS_screened_scored_candidates.csv |
  Select-Object -First 10 candidate_id,egfr_ensemble_pred,her2_ensemble_pred,pat_symmetric_lower_bound_utility,pat_flag_frozen_cutoff,max_tanimoto_to_fit,stereochemistry_review_needed |
  Format-Table -AutoSize
```

## Limitations & interpretation

The M4 source cohort was previously examined during M3. Similarity-based M4 validation was exploratory; transductive grouping used structures from all curated roles. PAT did **not** outperform deterministic scoring on top-10/20/40 precision in M4 validation, and its group diversity at 20 was 10 versus 11. Generated chemistry adds further domain shift. Do not claim predicted activity, conformal guarantees, toxicity clearance, synthesizability or clinical relevance. Independently confirm structures and assay potency before lead claims.

Before publishing generated candidates or their SMILES, check chemical data redistribution and IP policy. Keep output locally as default. Preserve the CSV and model hashes together for reproducibility.

## Following milestone

M5.2: molecular VAE generator trained **only on FIT structures** with no reserved potency. Score that library with this exact frozen M4.11 pipeline and compare BRICS vs. VAE on validity, uniqueness, curated novelty, diversity, applicability risk and predicted dual-target ranking; then select a fixed-policy diverse top-20 research shortlist.
