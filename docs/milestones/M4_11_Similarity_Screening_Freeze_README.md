# M4.11 — Freeze similarity-cluster screening pipeline

This is a **read-only provenance freeze** of the M4.0–M4.10 development experiment, not a new validation test. No dataset rows, potency values, calibration labels, or test labels are read.

## What it verifies

- The frozen 0.80 similarity manifest and fit CV hashes.
- The selected RF/GINE weights remain **0.90/0.10** from M4.6.
- Model checkpoint SHA-256 hashes match the M4.7 refit report.
- The M4.8 calibration, M4.9 threshold, and M4.10 validation receipts match their prior artifacts and declare the correct potency-use role.
- The selected M4.9 cutoff exactly matches the M4.10 evaluation cutoff.
- Known warning that **EGFR empirical nominal-90% interval coverage was only 84.6%** is explicitly retained.
- Evaluations from the previously inspected source cohort are **exploratory, not external confirmation**.

## Run from repository root (PowerShell)

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_freeze_similarity_screening.py
uv run --locked --group gnn ruff check scripts/freeze_similarity_screening.py ml/tests/test_freeze_similarity_screening.py
uv run --locked --group gnn python -m scripts.freeze_similarity_screening
```

Writes `reports/milestones/M4_11_similarity_080_SCREENING_FROZEN.json`. The script refuses to overwrite an existing freeze receipt.

## Scientific interpretation

- M4.10 validation EGFR MAE **0.8211** (n=871), HER2 MAE **0.5109** (n=348).
- Nominal-90% marginal interval empirical coverage: EGFR **84.6%** (undercovers); HER2 **92.2%**.
- One-sided nominal-95% empirical lower-bound coverage: EGFR **96.1%**, HER2 **96.8%**.
- Paired dual-activity AP on 123 measured-for-both validation molecules: deterministic **0.9624**, PAT **0.9664**; high dual-activity prevalence **83/123 = 67.5%**.
- At frozen cutoff -1.3333364463775563, F1 **0.8795**, precision **0.8795**, recall **0.8795**. Binary flag is less stringent than utility >= 0.
- No meaningful performance gain or experimental efficacy may be claimed solely on these data.

## Next: M5 molecule generation (separate experiment)

Use BRICS fragment recombination **only from fit-role seed molecules**, not reserved validation/test structures. Produce new molecules, verify RDKit chemistry and identity, filter duplicates against all known SMILES, and score with the **unchanged** M4.7 models and **unchanged** M4.8 corrections and M4.9 cutoff. Rank by continuous PAT utility and report uncertainty/applicability domain (nearest-fit ECFP4 Tanimoto), provenance, scaffold diversity and chemical-quality filters. Report generated structures as **computational hypotheses** and do not use generated labels to recalibrate.

**Do not alter M3 historical results, tune the M4 model based on M4.10 validation, or claim a new independent M4 test.**
