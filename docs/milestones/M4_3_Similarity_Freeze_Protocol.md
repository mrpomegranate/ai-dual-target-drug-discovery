# M4.3 — Similarity partition freeze gate

This step **does not train a model, recalculate clusters, select hyperparameters, or read pIC50**. It validates the three M4 audit reports against the actual candidate manifest and CV-fold CSV, then writes a non-overwriting freeze receipt. The SHA-256 expectations are specific to the reviewed 0.80 candidate and its exact fit-CV assignment.

## Inputs

- Frozen `data/interim/M2_1_scaffold_split_molecules.csv` (unchanged)
- `data/interim/M4_0_similarity_080_candidate_manifest.csv` and `.json`
- `reports/milestones/M4_1_similarity_080_integrity.json` and `_fit_cv_folds.csv`
- `reports/milestones/M4_2_similarity_080_fit_activity_audit.json`

The freeze output includes dataset/manifest/fold/report hashes, role and fold counts, the preserved fold-0 concentration warning, and the explicit limitation that the new test partition is retrospective rather than pristine independent confirmation.

The script does **not** read M2.1 potency labels. Activity-read boundaries were already audited in M4.2; the freeze step validates its report/provenance, not the activity labels again.

## Follow-up

Train **RF first** on 5,210 fit-only molecules across the exact frozen fold manifest. Log fold-level EGFR and HER2 MAE, Spearman and dual-activity average precision on only paired molecules. Report both molecule-weighted and similarity-group-aware diagnostics, including the 727-molecule component in fold 0. Next, train GINE on the identical folds, select ensemble weights using fit-only OOF, refit, calibrate separately, and adapt the HW11 one-sided symmetric lower-bound utility using **new** calibration factors.

Do not overwrite M2.1/M3 artifacts or claim a new untouched test from reused 10,866 molecules. Model checkpoints/results belong in new M4 paths. For independent confirmation, obtain a new provenance-audited external experimental cohort.
