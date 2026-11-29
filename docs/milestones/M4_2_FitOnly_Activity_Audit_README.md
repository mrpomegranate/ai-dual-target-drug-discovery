# M4.2 — FIT-only potency eligibility gate (0.80 fingerprint similarity)

This package reads **accepted pIC50 labels only on the new M4 FIT partition** (5,210 molecules). It validates all source identity/mask data without parsing measured potency in reserved calibration (1,737), threshold (1,737), validation (1,096), or retrospective test (1,086). It audits the five already-frozen-in-candidate FIT group folds. Does not retrain, tune, score, or alter any split.

Expected source SHA-256: `83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8`

Expected M4 candidate manifest SHA-256: `ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327`

Expected FIT CV folds SHA-256: `596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86`

## Run from repository root (PowerShell)

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_fit_label_audit.py
uv run --locked --group gnn ruff check scripts/audit_similarity_fit_labels.py ml/tests/test_similarity_fit_label_audit.py

uv run --locked --group gnn python scripts/audit_similarity_fit_labels.py `
  --dataset data/interim/M2_1_scaffold_split_molecules.csv `
  --manifest data/interim/M4_0_similarity_080_candidate_manifest.csv `
  --candidate-json data/interim/M4_0_similarity_080_candidate_manifest.json `
  --structural-json reports/milestones/M4_1_similarity_080_integrity.json `
  --fit-cv reports/milestones/M4_1_similarity_080_integrity_fit_cv_folds.csv `
  --out-prefix reports/milestones/M4_2_similarity_080_fit_activity_audit
```

Output: `reports/milestones/M4_2_similarity_080_fit_activity_audit.json`.

The script fails fast on changed hashes, invalid masks, duplicate identifiers, group-split violations, malformed FIT labels, or changed FIT counts. It explicitly outputs per-fold and overall activity classes based on pIC50 > 6 **strictly**. A non-active paired example may have one active target or neither; missing targets are not treated as inactive.

## Interpretation and future gate

- A green `ready_for_rf_gine_cv` means class counts are sufficient for a *reference* fit-only RF/GINE benchmark. It does **not** resolve the dominant 727-member component in CV fold 0 or demonstrate proper OOD calibration.
- If a fold lacks dual-active or non-dual-active members, stop dual-ranking CV evaluation for that fold and report the imbalance; do not use reserved validation/test potency to balance it.
- Pre-specify fixed model and scoring configurations **before** dev-validation evaluation. PAT.1 one-sided tree-spread lower bounds are not transferable unchanged to the new RF/GINE ensemble; recalibrate on the M4 calibration role. `U(x) = min(L_EGFR, L_HER2) - 6` remains the intended ranking utility.
- Before calling this the *final* benchmark, document that M4's redistributed retrospective test includes molecules known from the already-consumed M3 test. It is not a pristine confirmatory test. An external dataset remains necessary.
