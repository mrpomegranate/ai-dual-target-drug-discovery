# M5.9b-2 — Alternate-conformation pocket review

Read-only follow-up to the M5.9b receptor readiness gate.

## Why

EGFR 1M17 had 14 excluded alternate-location protein atoms, including **7 within 6 Å** of the crystallographic ligand AQ4. Selecting PDB alternate location A is a documented *extraction policy*, not proof that it is the best receptor conformation. This script identifies exactly which atoms were excluded and compares their coordinates and occupancies with the selected atoms. HER2 3RCD serves as a zero-altloc reference.

## Run

```powershell
uv run --locked --group gnn pytest -q ml/tests/test_m5_altloc_pocket_review.py
uv run --locked --group gnn ruff check scripts/review_m5_redocking_altlocs.py ml/tests/test_m5_altloc_pocket_review.py
uv run --locked --group gnn python -m scripts.review_m5_redocking_altlocs --mode preflight
uv run --locked --group gnn python -m scripts.review_m5_redocking_altlocs --mode inspect
```

Output (only for `inspect`):
- `reports/milestones/M5_9b2_altloc_pocket_review.json`
- `reports/milestones/M5_9b2_altloc_pocket_review_excluded_atoms.csv`

The JSON preserves source hashes; the CSV reports selected versus excluded alternate positions and occupancies. **Do not** automatically choose the highest-occupancy atom or mix alternate conformations residue-by-residue. Review residue consistency and crystallographic ligand contacts before designing a receptor-preparation variant. No protonation, docking or potency analysis is performed.

## Next gate: docking environment

Vina and Meeko were absent from the Windows virtual environment. Prefer an isolated WSL2 environment and use official Vina/Meeko installation guidance. Do not change `uv.lock` or the frozen M4/M5 predictor environment. Confirm package versions, installation paths and executable help before generating receptor PDBQT or redocking.

Avoid deriving reference-ligand bond orders from PDB coordinates alone; use RCSB ligand chemistry SDF/CIF to map bonds and preserve crystallographic coordinates. Initial dry-pocket redocking should be predeclared, with the EGFR pocket water retained for a separate sensitivity analysis.
