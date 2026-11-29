# M5.8 — Characterize the frozen 20-candidate research shortlist

**Research use only.** Molecular property heuristics, structure-alert catalogs, synthetic-accessibility scores, and isolated-ligand conformers are **not** EGFR/HER2 binding assays, toxicity screens, pharmacokinetic measurements, or proof that compounds can be made. Nothing here changes the frozen M4.11 models, M4.8 calibration, M4.9 decision threshold, or M5.6 top-20 membership/rank.

## Scientific question

Our M5.6 shortlist was selected using model-predicted dual-target potency and structural diversity. Before calling the structures promising experimental candidates, what **developability concerns, motif flags, synthesis-complexity proxies, and 3D preparation limitations** should a medicinal chemist inspect? We also distinguish **exact novelty relative to our curated 10,866 molecules** from novelty relative to larger public databases, patents, and literature.

## Input and provenance gates

1. Recheck the exact M5.6 shortlist CSV SHA-256 against `M5_6_similarity_080_four_generator_comparison.json`.
2. Verify frozen M4.11 receipt bytes (SHA-256 `1bb07ecd30bc3f9ba7ac9239e7a46dd8fe26480a0548d7c64fd326bd55c5744a`), status, source hash and PAT decision cutoff.
3. Verify original M2.1 curated dataset SHA-256 `83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8`; read **SMILES only** from this file to recheck exact source novelty. All experimental potency columns are ignored.
4. Confirm the shortlist remains 20 RDKit-valid, chemically unique records with five per generator, consistent candidate-ID hashes, valid predicted pIC50-to-nM conversion, and unchanged policy.
5. Refuse overwriting any existing output. Store input/output SHA-256 in the new report.

An exact-matched source file is different from an external novelty assessment. Even an `exact_novelty_against_curated_rechecked=1` result says only the compound did not appear as the exact canonical isomeric SMILES string in our curated source.

## Chemical descriptors

- **Lipinski rule-of-five (RO5):** tally violations of MW >500, cLogP >5, H-bond donors >5, acceptors >10. Not a hard rule for oncology drugs.
- **Veber-like flag:** >10 rotatable bonds or TPSA >140 Å². A permeability/oral-drug-likeness heuristic, not observed ADME.
- **QED:** unitless 0–1 estimate of similarity to a heuristic set of desirable medicinal-chemistry properties. Not efficacy.
- **Ertl–Schuffenhauer SA score:** RDKit Contrib `SA_Score` (approximately 1 easier to 10 harder); **not a synthesis route, supply-chain check, reaction yield, or feasibility guarantee.** If missing, emit null rather than substitute a fabricated value.
- **PAINS and Brenk:** RDKit FilterCatalog hits. They are conservative *review flags*, with false positives; they do not demonstrate assay interference or toxicity.
- **Additional SMARTS:** alpha,beta-unsaturated amides, N–O–acyl patterns, epoxides, nitro and aldehydes, for follow-up review. No automatic deletion.
- **Cross-shortlist similarity**: ECFP4 (Morgan radius 2, 2048 bits, chirality) to highlight near neighbors. Does not replace the M5.6 frozen diversity check.

## 3D: What we DO and DO NOT assess

For each molecule, generate **8 isolated-ligand conformers** with RDKit ETKDGv3 using a fixed seed, optimize with MMFF94 up to **1,000 iterations**, and save the lowest-energy *converged* conformer to a local SDF. Per molecule we report embedding/optimization status, number of converged conformers, minimum MMFF energy, and within-molecule energy span.

**Do not compare absolute MMFF energies between chemically different molecules.** This is **not docking**, not a receptor–ligand pose prediction, and not a binding/free-energy calculation. 3D geometry quality also depends on protonation, tautomer, force field, and conformer sampling; a successful 3D embedding does not mean the chemical structure is experimentally stable.

### Verified structural references for a future docking milestone (not yet used)

- [EGFR PDB **1M17**](https://www.rcsb.org/structure/1M17): EGFR kinase-domain erlotinib cocrystal, X-ray.
- [HER2 PDB **3RCD**](https://www.rcsb.org/structure/3RCD): HER2 kinase-domain TAK-285 cocrystal, wild-type annotation in RCSB.
- [HER2 PDB **3PP0**](https://www.rcsb.org/structure/3PP0): HER2 kinase-domain inhibitor complex, **three reported mutations**; do not casually call it wild-type.

Before any structure-based **target** score, require receptor sequence/construct verification, co-crystal ligand selection, protonation/ATP-binding-site preparation, redocking reproduction, receptor conformation controls, and benchmarks against known ligand/inactive controls. Docking scores do not establish pIC50 or binding selectivity. This work is intentionally reserved for a distinct, auditable experiment rather than silently merged into M5.8.

## Install, test, preflight (PowerShell from project root)

```powershell
Expand-Archive `
  -Path "$HOME\Downloads\M5_8_candidate_characterization.zip" `
  -DestinationPath "." `
  -Force

uv run --locked --group gnn pytest -q `
  ml/tests/test_m5_candidate_characterization.py

uv run --locked --group gnn ruff check `
  scripts/characterize_m5_shortlist.py `
  scripts/check_m5_pubchem_identity.py `
  ml/tests/test_m5_candidate_characterization.py

uv run --locked --group gnn python `
  -m scripts.characterize_m5_shortlist --preflight
```

Expected preflight status `M5_8_PREFLIGHT_PASSED` (20 molecules, no experimental potency parsed).

## Execute the frozen read-only characterization

```powershell
uv run --locked --group gnn python `
  -m scripts.characterize_m5_shortlist `
  --conformers 8 `
  --seed 714
```

Produces three files (refuses to overwrite):

```
reports/milestones/M5_8_similarity_080_shortlist_characterization.json
reports/milestones/M5_8_similarity_080_shortlist_characterization_candidate_characterization.csv
reports/milestones/M5_8_similarity_080_shortlist_characterization_lowest_conformers.sdf
```

The CSV preserves all M5.6 candidates, their old predicted scores and ordering, and appends characterization columns. The SDF stores **ligand-only** 3D coordinates. Output status `M5_8_STRUCTURAL_CHARACTERIZATION_COMPLETE_NOT_DOCKING` is not clinical/experimental evidence. The JSON records limitations and provenance.

Check result:

```powershell
$r = Get-Content reports/milestones/M5_8_similarity_080_shortlist_characterization.json | ConvertFrom-Json
$r.status
$r.summary | Format-List
Import-Csv reports/milestones/M5_8_similarity_080_shortlist_characterization_candidate_characterization.csv |
  Select-Object candidate_id, library, sa_score, qed, lipinski_ro5_violations, `
                pains_alert_count, brenk_alert_count, conformer_status |
  Format-Table -AutoSize
```

## OPTIONAL: Public PubChem identity lookup — explicit authorization only

The offline RDKit step DOES NOT query PubChem. If you confirm the generated structures may be shared with a third-party public service, you can first preview the external lookup without sending anything:

```powershell
uv run --locked --group gnn python -m scripts.check_m5_pubchem_identity
```

Only if legally/ethically appropriate, **explicitly opt in**:

```powershell
uv run --locked --group gnn python `
  -m scripts.check_m5_pubchem_identity --execute
```

This posts isomeric SMILES to the documented PubChem PUG-REST `fastidentity` service with `identity_type=same_stereo_isotope`; records timestamp, CIDs and errors in a separate CSV. A PubChem CID match establishes only a PubChem chemical identity match, not drug activity, patent novelty or synthetic availability. No result is not proof of chemical novelty. Network and timeouts may fail; failures must not be interpreted as no match. The resulting file is an **independent optional appendix**, not an automatic shortlist filter.

## Interpretation and future Act V report

Discuss **three different quantities separately**: (1) model-predicted dual-target potency and PAT utility, (2) heuristic physicochemical/structural/synthetic-complexity concerns, (3) external chemical-identity search if authorized. Avoid combining them into an unexplained single 'drug score.' We can add the final local M5.8 results to Act V only after you share the run JSON and candidate characterization CSV.

### Sources and methods

- RDKit [ETKDG conformer generation and force fields](https://www.rdkit.org/docs/RDKit_Book.html)
- RDKit [FilterCatalog / PAINS and Brenk](https://rdkit.org/docs/GettingStartedInPython.html)
- RDKit Contrib [SA Score implementation](https://github.com/rdkit/rdkit/tree/master/Contrib/SA_Score)
- PubChem [PUG REST documentation](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) and [IUPAC tutorial on stereo/isotope identity](https://iupac.github.io/WFChemCookbook/datasources/pubchem_pugrest3.html)
