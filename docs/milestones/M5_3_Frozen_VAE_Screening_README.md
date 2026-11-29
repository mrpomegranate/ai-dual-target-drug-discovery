# M5.3 — Frozen EGFR/HER2 screening of unconditional SMILES VAE baselines

**Computational research only.** Treat predicted pIC50 / equivalent IC50 nM as hypotheses, not measured activity or exposure/dosing concentrations. Never change frozen M4.11 predictor, calibration, PAT utility, or cutoff based on new generated-molecule scores.

## Inputs

- M4.3 and M4.11 frozen provenance, M4.6–M4.10 evidence and M4.7 saved models.
- M5.2 training JSON and VAE checkpoint (40 or 100 epochs) and its corresponding generation JSON and CSV.
- Source VAE generation restricted to 5,210 FIT molecular structures without potency. The M5.3 inference script reads **no experimental potency labels**. It verifies source/checkpoint/candidate hashes prior to scoring.
- Reuse the *unchanged* M5.1 `fingerprint_matrix`, `inference_graph`, `predict_inference`, `score_rows`, `summarize`, `write_csv`. M5.3 does not require the VAE checkpoint to be loaded into a neural network—its checksum is provenance evidence only.

## Install and checks (PowerShell, repository root)

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_3_Frozen_VAE_Ensemble_Screening.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_m5_vae_screening.py
uv run --locked --group gnn ruff check scripts/score_similarity_vae.py ml/tests/test_m5_vae_screening.py
```

18 synthetic tests pass in the packaging environment. Run Ruff and full model inference in your pinned local Windows/GPU environment.

## Score 40-epoch unconditional VAE library

Default inputs correspond to the original M5.2 40-epoch training/generation artifacts:

```powershell
uv run --locked --group gnn python -m scripts.score_similarity_vae --preflight
uv run --locked --group gnn python -m scripts.score_similarity_vae --device cuda
```

Outputs:
- `reports/milestones/M5_3_similarity_080_VAE40_screened.json`
- `reports/milestones/M5_3_similarity_080_VAE40_screened_scored_candidates.csv`

## Score 100-epoch unconditional VAE library

```powershell
$base = "reports/milestones"
$vae100 = @(
  "--vae-training-report", "$base/M5_2b_similarity_080_SMILES_VAE_100ep_training.json",
  "--vae-checkpoint", "artifacts/models/M5_2b_similarity_080_SMILES_VAE_100ep.pt",
  "--generation-report", "$base/M5_2b_similarity_080_SMILES_VAE_candidates.json",
  "--candidates", "$base/M5_2b_similarity_080_SMILES_VAE_candidates_candidates.csv",
  "--out-prefix", "$base/M5_3_similarity_080_VAE100_screened"
)
uv run --locked --group gnn python -m scripts.score_similarity_vae @vae100 --preflight
uv run --locked --group gnn python -m scripts.score_similarity_vae @vae100 --device cuda
```

## Compare all three generators (same frozen predictor)

- BRICS baseline report: `reports/milestones/M5_1_similarity_080_BRICS_screened.json`
- 40-epoch VAE report: `reports/milestones/M5_3_similarity_080_VAE40_screened.json`
- 100-epoch VAE report: `reports/milestones/M5_3_similarity_080_VAE100_screened.json`

Use each JSON's `summary` for counts of frozen-cutoff flags, predicted EGFR/HER2 pIC50, PAT utility, similarity distribution, and chemical/stereo review flags. The VAE reports add `*_estimated_ic50_nM`, which is calculated by:

\[\widehat{IC50}_{nM} = 10^{9 - \widehat{pIC50}}\]

For example, predicted pIC50 6 is equivalent to estimated IC50 of 1,000 nM; 7 to 100 nM. **The conversion is just a change of units for the model estimate, not an experimental concentration measurement.**

The three generated libraries differ in their training prior and source compositions. BRICS uses 400 dual-active seeds; both unconditional VAEs were trained on all 5,210 FIT molecules. Comparisons of generated library scoring are observational, not causal proof of biochemical inhibition. Both VAE runs had temperature 0.8 and 1,000 accepted molecules, but required different sampling attempts.

## After the baseline

Freeze the 100-epoch model as the proposed starting point for an **independent dual-active fine-tune**: select exactly the 400 confirmed FIT-role dual-active structures (pIC50 > 6 for both), initialize from the M5.2b checkpoint, use a lower learning rate, fixed short fine-tuning schedule, and log novelty/validity and memorization. Never use calibration, threshold, development validation or retrospective test labels as fine-tuning data. Keep both original VAE checkpoints, all original libraries, and the frozen M4 scorer intact.
