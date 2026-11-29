# M5.9b — Receptor pocket-readiness gate (before redocking)

**Scope:** Audits the already extracted EGFR 1M17 / chain A / erlotinib AQ4 and HER2 3RCD / chain A / TAK-285 03P. The script does **not** modify any PDB, ligand, or M4/M5 model; it does not prepare PDBQT, dock, assign protons, repair residues, or read potency labels. Its product is a reproducible preparation-readiness audit—not a validated docking result.

## What your M5.9a audit already established

| | EGFR | HER2 |
|---|---:|---:|
| PDB | 1M17 | 3RCD |
| Ligand | AQ4 (erlotinib) | 03P (TAK-285) |
| Missing residues reported | 21 | 57 |
| Zero-occupancy atoms in selected chain | 37 | 0 |
| Zero-occupancy atoms within 6 Å of ligand | 0 | 0 |
| Protein alternate-location atoms discarded | 14 | 0 |
| Waters within 4 Å of ligand | 1 | 0 |

Missing residues are not automatically missing pocket contacts. Conversely, an empty near-zero-occupancy field does not show that protonation, sidechain completeness, or docking are validated. HER2 residues 757–760 and 867–883 are high-priority segments to inspect via flanking-residue distances. EGFR's nearby water deserves an optional water-retained sensitivity experiment after a dry-pocket baseline.

## Installation (repository root, Windows PowerShell)

The zip only adds:
- `scripts/audit_m5_redocking_readiness.py`
- `ml/tests/test_m5_redocking_readiness.py`
- `docs/milestones/M5_9b_Readiness_Gate_and_Redocking_Protocol.md`

Requires existing `scripts/prepare_m5_receptors.py` from M5.9a. Does **not** require Meeko or Vina merely to audit.

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_9b_receptor_readiness_gate.zip" -DestinationPath . -Force

uv run --locked --group gnn pytest -q ml/tests/test_m5_redocking_readiness.py
uv run --locked --group gnn ruff check scripts/audit_m5_redocking_readiness.py ml/tests/test_m5_redocking_readiness.py

uv run --locked --group gnn python -m scripts.audit_m5_redocking_readiness --mode preflight
uv run --locked --group gnn python -m scripts.audit_m5_redocking_readiness --mode inspect
uv run --locked --group gnn python -m scripts.audit_m5_redocking_readiness --mode software
```

Default output: `reports/milestones/M5_9b_receptor_readiness_audit.json`. It is write-once; rerunning `inspect` with the same path deliberately fails to prevent silent evidence overwrite. It verifies exact raw PDB SHA-256s, the corresponding M5.9a extract hashes, M5.9a status/lineage, and read-only preservation of the crystallographic reference ligand and protein chains.

`inspect` checks each depositor-reported missing-residue segment and finds the observed residues immediately before/after it, when available. It reports each flank's minimum heavy-atom distance to the co-crystal ligand. If a flank is within 8 Å, *review* the missing loop and whether it opens into the binding pocket; that flag is **not** a physical reconstruction or a distance to a missing residue. It also checks the completeness of backbone atoms N, CA, C, O for ligand-contacting residues, zero-occupancy and discarded alternate atoms near the ligand, and minimum ligand–protein heavy-atom separation.

`software` inventories the installed `vina`, `meeko`, `reduce2`, OpenMM, etc. It **does not install dependencies**. For current usage, see official docs: [Meeko receptor preparation](https://apidocmeeko.readthedocs.io/en/latest/cli_rec_prep.html), [Meeko ligand preparation](https://meeko.readthedocs.io/en/develop/lig_prep_basic.html), [AutoDock Vina Python API](https://autodock-vina.readthedocs.io/en/latest/docking_python.html), [Meeko result export](https://meeko.readthedocs.io/en/develop/export_usage.html). Windows support and executable availability should be checked in the actual environment before choosing native Windows or WSL2.

## Next protocol: prepare and validate *reference-ligand* docking

This stage is **planned, not yet performed**. After reviewing M5.9b results and availability of preparation software:

1. **Protein inspection and repair policy.** Inspect missing segments with near-pocket flanks and any incomplete backbone/sidechain atoms in the ATP pocket. Document treatment of the 37 globally zero-occupancy EGFR atoms and excluded EGFR alternate-location atoms. Do not silently repair a loop or declare missing residues irrelevant from their sequence numbers alone. Retain the original source files for audit. No candidates at this stage.
2. **Protonation and receptor preparation.** Choose a documented pH/protonation protocol; examine histidine tautomers, termini, nonstandard residues and chain breaks. Model missing heavy atoms only under an explicit, auditable decision. Initially omit pocket water for both receptors as a controlled baseline (EGFR 1 nearby water); explore water retention separately. Verify resulting protein chemistry and receptor PDBQT.
3. **Reference ligand preparation.** Use a chemically accurate template for AQ4 and 03P bond orders and stereochemistry, while preserving their crystal heavy-atom coordinates. Add hydrogens and charges without altering the experimental heavy-atom pose used for RMSD. Do not substitute an *ideal* ligand SDF conformation for experimental pose.
4. **Blind/unconstrained redocking.** Remove the co-crystal ligand from the fixed receptor, use its frozen M5.9a ligand-centered proposed box, and dock AQ4 back into EGFR and 03P back into HER2. Predeclare engine/scoring function, exhaustiveness, seeds, pose count and receptor parameters. Do not optimize the box or choose protonation based on the two reference outcomes without labeling it protocol development.
5. **Pose validation.** Compute **symmetry-aware, heavy-atom RMSD in the unchanged receptor coordinate frame without post-docking ligand superposition** (e.g. symmetric assignment followed by direct coordinate distances; do not use an align-and-RMSD function that can hide an incorrect pose location). Predeclared provisional success target: best redocked pose ≤2.0 Å; also report first-ranked pose, rank of the closest-to-crystal pose, and replicate variability. A single score does not prove docking robustness or IC50 prediction.
6. **Only if successful:** predefine and then dock the unchanged M5.6 20-molecule shortlist as a separate stage. If redocking fails, report failure and investigate preparation rather than relaxing the acceptance criterion post hoc.

## Scientific boundaries

- Protein crystal coordinates and missing-atom locations must be reviewed; the depositor `REMARK 465` list is not proof of pocket completeness.
- Proximity of a missing-segment flank to the ligand is a heuristic warning, not the missing segment's location.
- Frozen ligand reference heavy-atom positions are required for meaningful redocking RMSD.
- **No receptor docking, binding energies, selectivity, measured IC50, or evidence of cancer efficacy** arise from this step.
- Do not edit M4/M5 frozen split, prediction models, calibration, PAT cutoff, or shortlist.
