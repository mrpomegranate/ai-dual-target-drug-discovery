# M5.9b.3 — EGFR alternate-conformation sensitivity variants

Research only. This step creates an **unprotonated coordinate-only** EGFR variant, never a docking-ready receptor.

## Policy

- Validate frozen M5.9a, M5.9b and M5.9b.2 reports, original RCSB sources and M5.9a extracts by SHA-256.
- Assert seven excluded EGFR atoms within 6 Å of the erlotinib reference ligand. Target residues: CYS751 and ASP831.
- Each alternate atom must have complete A/B coordinates, matching element and equal nonzero occupancies; otherwise **stop for manual review**.
- Start from M5.9a chain-A coordinates, changing only complete alternate-atom sets of ASP831 and CYS751 from deposited A to deposited B coordinates. Preserve atom serials and identities, and blank only the altloc field of B-derived atoms to represent one computational conformer. Preserve deposited occupancy as metadata; blanking altloc is not occupancy evidence.
- Keep the M5.9a A protein extract unchanged, and save a new B coordinate file. All remaining protein geometry is untouched.
- Neither protein file has assigned hydrogens/charges, repaired loops, assessed protonation, or validated redocking. No candidate ranking is changed.
- After preparation, check redocking separately for A and B and consider the nearby EGFR water as a prespecified sensitivity condition.

## Run from repo root (PowerShell)

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_9b3_EGFR_altloc_variants.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_m5_egfr_altloc_variants.py
uv run --locked --group gnn ruff check scripts/prepare_m5_egfr_altloc_variants.py ml/tests/test_m5_egfr_altloc_variants.py
uv run --locked --group gnn python -m scripts.prepare_m5_egfr_altloc_variants --mode preflight
uv run --locked --group gnn python -m scripts.prepare_m5_egfr_altloc_variants --mode build
```

## Output

- `data/structures/m5_9b3/1M17_chainA_altB_coordinate_only.pdb`
- `reports/milestones/M5_9b3_egfr_altloc_variant_audit.json`

Compare that new coordinate-only B file against the immutable A file:

- `data/structures/m5_9a/extracted/1M17_chainA_protein_only.pdb`

Both remain **NOT_DOCKING_READY**. Use an isolated environment for future receptor/ligand protonation and PDBQT preparation, not the frozen ML environment.
