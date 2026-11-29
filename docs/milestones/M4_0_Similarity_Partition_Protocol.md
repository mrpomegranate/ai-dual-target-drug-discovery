# M4.0 similarity-component partition feasibility audit

This is a **candidate** pipeline that supplements, never overwrites, M2.1/M3.

## Input

`data/interim/M2_1_scaffold_split_molecules.csv` with exact frozen SHA-256
`83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8`.
The script reads structural identifiers, existing scaffold groups, and target
**availability masks**, but does not parse potency/activity values.  No old
M3 test records are evaluated.

## Group policy

- Chiral Morgan fingerprints radius 2, 2048 bits; RDKit version recorded.
- Start by uniting all molecules with the same existing Bemis–Murcko group.
- Unite any molecular pair whose Tanimoto coefficient is >= predeclared cutoff.
- Use the connected components as indivisible splitting units.
- Consequence: a cross-partition Tanimoto coefficient >= cutoff is forbidden.
- Beware *giant components*; this can make five balanced roles infeasible.
- The chosen cutoff must be justified by chemical-space topology and frozen
  **before** examining any new validation/test prediction metrics.

## First run: audit-only

```powershell
uv run --locked --group gnn python scripts/prepare_similarity_partition.py `
  --dataset data/interim/M2_1_scaffold_split_molecules.csv `
  --threshold 0.75 `
  --out-prefix reports/milestones/M4_0_similarity_075_audit
```

Then review group count, largest-component fraction, and size distribution.
No partition manifest is produced by audit-only mode.

## Second run: candidate split after audit

```powershell
uv run --locked --group gnn python scripts/prepare_similarity_partition.py `
  --dataset data/interim/M2_1_scaffold_split_molecules.csv `
  --threshold 0.75 `
  --seed 714 `
  --split --verify-pairs `
  --out-prefix data/interim/M4_0_similarity_075_candidate_manifest
```

This writes an additional CSV manifest and audit JSON; it does not overwrite
M2.1 or redefine the original SHA-256 protected loaders. It targets an 80/10/10
outer grouping and 60/20/20 inner train grouping, but individual group sizes
may prevent exact ratios. All five roles must be reviewed for label/mask
coverage and dual-class viability before final freezing.

## Model development gates after manifest approval

1. **M4.1:** Implement a separate similarity-manifest-aware data loader and
   5-fold CV generator. Do not modify the frozen M2.1 loader/hash guardrails.
2. **M4.2:** Re-run RF reference and fit-only hyperparameter tuning. Independently
   run GINE CV with inner-cluster early stopping. Select fixed ensemble weights
   on fit-only OOF, or predeclare a 75/25 comparison.
3. **M4.3:** Refit selected RF and GINE on the new fit subset; use only new
   calibration records to fit **new**, target-specific one-sided uncertainty
   lower bounds, not the M3 or HW11 old calibration quantiles.
4. **M4.4:** Port HW11 PAT symmetric utility ranking exactly:
   `min(lower_EGFR, lower_HER2) - 6`, with each target's lower bound
   `prediction - q_t*max(scale_t, 0.10)`. For HW11 the scale was RF per-tree
   spread from a different 50-tree model. For a new RF+GINE ensemble, a new
   calibration based on that ensemble and a prespecified uncertainty proxy
   is required; the old q values are NOT transferable.
5. **M4.5:** On new validation, report EGFR/HER2 MAE and Spearman, dual AP,
   95% marginal one-sided lower-bound coverage, joint coverage (descriptive),
   Precision/Recall@K, fraction with both lower bounds >6, unique scaffolds@K,
   maximum train-to-eval Tanimoto similarity and scaffold-/cluster-bootstrap CIs.
6. **M4.6:** Treat a held-out reshuffle of the already-inspected original 10,866
   molecules as a **retrospective robustness test**, not a truly fresh independent
   test. Prospectively freeze a genuinely new externally collected set for
   confirmatory claims.

**Stop conditions:** Unexpected dataset hash; duplicate molecular identity;
component too large; empty roles; insufficient target/matched paired labels;
scaffold or similarity-group overlap; cross-role similarity >= cutoff; any
accidental use of potency in clustering/partitioning; changes to original M3
checkpoints/results.
