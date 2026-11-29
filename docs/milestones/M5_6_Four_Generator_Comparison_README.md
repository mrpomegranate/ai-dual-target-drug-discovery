# M5.6 — Four-generator comparison and provisional chemistry shortlist

**Research use only.** This program does not train, refit, predict, recalibrate or access experimental potency labels. It reads already-scored M5.1, M5.3 and M5.5 results and validates the exact frozen M4.11 checkpoint/partition fingerprints and CSV SHA-256 hashes. All potency values are predictions.

## Inputs

All are expected under `reports/milestones/`:

- `M5_1_similarity_080_BRICS_screened.json` and `_scored_candidates.csv`
- `M5_3_similarity_080_VAE300_screened.json` and `_scored_candidates.csv`
- `M5_5_similarity_080_DualActive_VAE20_screened.json` and `_scored_candidates.csv`
- `M5_5_similarity_080_DualActive_VAE300_screened.json` and `_scored_candidates.csv`
- `M4_11_similarity_080_SCREENING_FROZEN.json`

The script requires the previously observed exact SHA-256 values for source dataset, M4 similarity manifest and folds, M4.11 freeze and all three RF/GINE models; disallows experimental label columns; checks the frozen PAT cutoff against each row's flag; and refuses to overwrite output files.

## Local commands (repo root, PowerShell)

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_6_four_generator_comparison.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_m5_generator_comparison.py
uv run --locked --group gnn ruff check scripts/compare_m5_generators.py ml/tests/test_m5_generator_comparison.py
uv run --locked --group gnn python -m scripts.compare_m5_generators --preflight
uv run --locked --group gnn python -m scripts.compare_m5_generators
```

## Outputs

- `reports/milestones/M5_6_similarity_080_four_generator_comparison.json` — full comparison, frozen hashes, cross-library exact overlaps and similarity-standardization.
- `..._generator_summary.csv` — descriptive metrics by generator.
- `..._exact_overlap.csv` — exact SMILES overlap between generator pairs.
- `..._provisional_diverse_shortlist.csv` — **provisional** chemically diverse candidates; not validated hits.

### Prespecified provisional shortlist policy

- Up to **five** candidates from each of four methods, prioritizing PAT utility within each method.
- Require frozen PAT flag, no listed SMARTS chemical-review alerts, no unresolved stereochemistry, and **max similarity to full FIT <0.8**.
- Do not repeat canonical SMILES or nonempty Bemis–Murcko scaffolds across the combined shortlist.
- Require pairwise Morgan radius-2, 2048-bit, chirality-aware Tanimoto **≤0.65** between selected molecules.
- Do not backfill another method's quota or relax exclusion rules to reach 20. Any shortfall is part of the findings.
- A `low_similarity_to_fit_warning` is recorded when max-FIT similarity <0.6. This remains a material concern even for a shortlisted compound.

### Scientific interpretation

The 300-epoch dual-active generator shows higher overall model-predicted potency and 741/1000 frozen PAT cutoff flags compared with 579/1000 for 20 epochs. Yet when the 300-epoch within-band pass rates are standardized to the 20-epoch seed-similarity distribution, the expected count is about 579.6/1000. Thus most of the aggregate difference is consistent with a shift toward seed-similar molecules, not clearly superior within-band potency. This is not a causal or external-validation result. Only seven candidates in the 20-epoch library lie at seed similarity >=0.8; estimates in that band are noisy. Across all four generators, the chemical selection policies and training distributions differ, so comparisons are descriptive rather than controlled biological efficacy experiments.

Exact novelty was only checked against the curated 10,866-molecule source cohort, not all public chemical space or patents. Structural alerts are crude heuristics and cannot establish toxicity or synthetic accessibility. M4.10 EGFR nominal 90% interval coverage was 84.6% on exploratory validation, and no conformal coverage guarantee is available for these generated molecules. Neither predicted IC50 nor PAT scores establish experimental inhibition.
