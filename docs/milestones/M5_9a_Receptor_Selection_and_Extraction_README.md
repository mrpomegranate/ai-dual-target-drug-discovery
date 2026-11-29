# M5.9a — EGFR/HER2 receptor chain and ATP-pocket audit

**Status of the delivered code:** Implements a conservative, reproducible receptor **coordinate extraction and audit**, NOT completed docking preparation. Training/calibration/shortlist are untouched. No potency labels are read.

## Research question

Can we assemble traceable experimental EGFR and HER2 kinase structures, identify exactly which receptor chain and co-crystallized inhibitor define each pocket, and document risks that must be resolved **before** validating docking?

## Prespecified structural inputs

| Protein | PDB | Resolution | Protein chain (author PDB) | Reference ligand | Ligand residue | Interpretation |
|---|---|---:|---|---|---|---|
| EGFR | **1M17** | **2.60 Å** | A | **AQ4** (erlotinib) | A:999 | Kinase-domain fragment, ligand-bound; engineered expression system, not full receptor |
| HER2 / ERBB2 | **3RCD** | **3.21 Å** | A | **03P** (TAK-285) | A:9001 | Four protein chains in asymmetric unit (A–D); reference ligand also occurs in chain C |

Sources: [RCSB 1M17](https://www.rcsb.org/structure/1M17), [RCSB 3RCD](https://www.rcsb.org/structure/3RCD), and original coordinate files [1M17.pdb](https://files.rcsb.org/download/1M17.pdb), [3RCD.pdb](https://files.rcsb.org/download/3RCD.pdb).

### What the script does (and what it deliberately does not)

1. **Preflight** hashes the frozen M4.11 receipt and the three M5.8 evidence files (report, CSV and SDF). It checks the original 20-candidate and source-dataset lineage **without parsing potency labels or model artifacts**. No network calls.
2. **Fetch** explicitly downloads **only** the prespecified 1M17/3RCD PDB coordinate files from RCSB over HTTPS. If a local source file exists, the script validates its PDB header and uses it without overwriting. The originals are kept byte-for-byte and hashed.
3. **Prepare** verifies PDB identity, resolution and chosen ligand atom count; extracts **one specified protein chain's ATOM records** and its co-crystallized ligand's HETATM records **without changing the atomic coordinates**. The reference ligand's within-ligand `CONECT` records are retained when present.
4. It reports depositor-listed missing residues (REMARK 465), numbering gaps, occupancy-zero atoms, omitted alternate atom positions, excluded waters and other heteroatoms, and protein residues within 4 Å of the crystallographic ligand.
5. It exports a **proposed** ligand-centered docking box (minimum 24 Å along each axis; ligand extent + 6 Å padding per side). This **must be validated** against the crystallographic reference ligand before use for docking candidate structures.
6. All output files include SHA-256 provenance. Any existing output blocks repeated extraction; use a new versioned output path for a new experiment.

**Not performed:** Reconstructing missing loops, fixing zero-occupancy atoms, repairing sidechain rotamers, adding hydrogens, assigning protonation/histidine tautomers, computing partial charges, creating PDBQT files, optimizing proteins, selecting binding-site waters, performing docking, or calculating redocking RMSD. The stripped PDBs should be called **unprotonated coordinate extracts**, not validated docking receptors.

## Installation (PowerShell, project root)

```powershell
Expand-Archive `
  -Path "$HOME\Downloads\M5_9a_receptor_selection_and_audit.zip" `
  -DestinationPath . -Force

uv run --locked --group gnn pytest -q `
  ml/tests/test_m5_receptor_preparation.py

uv run --locked --group gnn ruff check `
  scripts/prepare_m5_receptors.py `
  ml/tests/test_m5_receptor_preparation.py
```

No new Python dependencies required beyond the existing `numpy` dependency. The tests use synthetic structures only.

### Step 1 — Provenance preflight (no network)

```powershell
uv run --locked --group gnn python `
  -m scripts.prepare_m5_receptors --mode preflight
```

Expected status: **`M5_9A_PREFLIGHT_PASSED`**, with `candidate_count: 20`, `network_used: false`, `potency_labels_parsed: false`.

### Step 2 — Fetch experimental coordinates (explicit network operation)

```powershell
uv run --locked --group gnn python `
  -m scripts.prepare_m5_receptors --mode fetch
```

Expected status: **`M5_9A_SOURCE_PDBS_FETCHED`**. Source files are saved under `data/structures/m5_9a/raw/` with file SHA-256 hashes. This step requires RCSB access. **If access fails:** manually download the original [1M17.pdb](https://files.rcsb.org/download/1M17.pdb) and [3RCD.pdb](https://files.rcsb.org/download/3RCD.pdb) into that directory, then rerun `--mode fetch`; it verifies locally available files without downloading again.

### Step 3 — Extract/inspect (no network)

```powershell
uv run --locked --group gnn python `
  -m scripts.prepare_m5_receptors --mode prepare
```

Expected status: **`M5_9A_CHAIN_EXTRACTION_COMPLETE_NOT_DOCKING_READY`**.

Files:

```
data/structures/m5_9a/raw/1M17.pdb
                            3RCD.pdb

 data/structures/m5_9a/extracted/1M17_chainA_protein_only.pdb
                                   1M17_chainA_AQ4_reference.pdb
                                   1M17_chainA_box_PROPOSAL.txt
                                   3RCD_chainA_protein_only.pdb
                                   3RCD_chainA_03P_reference.pdb
                                   3RCD_chainA_box_PROPOSAL.txt

reports/milestones/M5_9a_receptor_chain_and_pocket_audit.json
```

The `protein_only` files intentionally **omit bound ligands and water** for clean coordinates; the ligand coordinate files preserve the crystal pose for later redocking validation. The original source PDB files are retained for separate solvent/ion/construct inspection.

`data/structures/` should remain local/gitignored unless sharing permissions and repository size policy are explicitly decided. **Do not blindly commit downloaded structure files or model/SDF artifacts.** Commit this script, tests, README, and the small JSON evidence report after validation.

## What to review before M5.9b

- **Protein structural integrity:** Missing residues, chain breaks, sidechain completeness, zero occupancy. In particular, 1M17 contains reported zero-occupancy sites; 3RCD has substantial reported missing sequence segments. Do not silently repair either.
- **Ligand/site identity:** 1M17 chain A AQ4 (erlotinib) versus 3RCD chain A 03P (TAK-285). 3RCD has a second co-crystallized 03P in chain C, but we prespecify chain A to avoid cherry-picking a docking score.
- **Binding pocket:** Determine whether the reported missing residues or sidechains affect hinge/ATP binding contacts. 4-Å contact residues and proposed box are descriptive only.
- **Protonation:** Choose pH, histidine tautomer states, protonation for charged residues, retained waters and any active-site cofactors; justify choices.
- **Validation:** Prepare PDBQT receptor and reference ligands with a versioned docking toolchain (e.g., Meeko plus AutoDock Vina). Restore and validate atom mapping and crystal coordinates. Redock the native ligand **before** trying our 20 generated candidates. Consider a predeclared heavy-atom RMSD acceptance gate (commonly ~2 Å, with symmetry-aware atom mapping), and record any failure rather than moving thresholds.

## What M5.9a can and cannot establish

| Can support | Cannot support |
|---|---|
| Exactly which experimental coordinates were used | Verified protein-ligand docking readiness |
| Selected chain/ligand and pocket center | Hydrogen bonding, affinities or protein-ligand interaction energies |
| Which residues/atoms may need further inspection | Reproduction of a crystal binding pose |
| Hashes, omissions, water/altloc diagnostics | Experimental EGFR/HER2 inhibition, drug safety or dose |

**Next milestone: M5.9b**, receptor/ligand protonation and redocking validation. The M5.6 shortlist and M4.11 screening settings remain frozen.
