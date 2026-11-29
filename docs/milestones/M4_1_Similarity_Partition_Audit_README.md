# M4.1 — Structure-only audit of the proposed 0.80 M4 partition

This is a **read-only review**, not a new split and not a final test evaluation.

## Purpose

- Verify curated dataset SHA and all 10,866 identities.
- Verify candidate manifest SHA and previously recorded all-pairs cross-role fingerprint cutoff check.
- Verify all five final data roles are disjoint by molecule, original scaffold, and similarity component.
- Report concentration of the largest three chemical groups in each data role.
- Construct 5-fold similarity-group-disjoint *fit-only* CV assignments and audit masked-label availability.
- Read only IDs, grouping and EGFR/HER2 **masks**; no measured potency values.
- Make no claim that the new retrospective test is scientifically pristine: old M3 test scores are known.

## Run from repository root (PowerShell)

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_similarity_partition_audit.py
uv run --locked --group gnn ruff check scripts/audit_similarity_partition.py ml/tests/test_similarity_partition_audit.py

uv run --locked --group gnn python scripts/audit_similarity_partition.py `
  --dataset data/interim/M2_1_scaffold_split_molecules.csv `
  --manifest data/interim/M4_0_similarity_080_candidate_manifest.csv `
  --candidate-json data/interim/M4_0_similarity_080_candidate_manifest.json `
  --out-prefix reports/milestones/M4_1_similarity_080_integrity
```

## Generated output

- `reports/milestones/M4_1_similarity_080_integrity.json`: per-role counts, chemical group dominance, five-fold target-mask coverage, warnings and hashes.
- `reports/milestones/M4_1_similarity_080_integrity_fit_cv_folds.csv`: read-only fit-only CV assignment.

## Gates before freezing and retraining

1. Review largest component placement in validation/test; inspect any warning. Keep the 0.80 threshold justified by structural feasibility, not by model performance.
2. Audit activity **classes within fit-only folds** to ensure both classes and paired labels; this tool intentionally cannot establish that from masks.
3. Keep `M2_1_*`, historical M3 scripts/hashes, and the prior consumed-test marker unchanged.
4. Freeze all new M4.0/M4.1 artifact hashes and modeling protocol before RF/GINE tuning.
5. Train models and choose ensemble weights only within fit-only cluster CV. Freshly calibrate using reserved calibration data, and use threshold role for any decisions.
6. New split test results are retrospective because the old M3 test labels/results have previously been exposed. An external independent test is required for prospective confirmatory inference.

This starter does **not** access a machine's local dataset and thus does not claim the real audit has passed until executed there.
