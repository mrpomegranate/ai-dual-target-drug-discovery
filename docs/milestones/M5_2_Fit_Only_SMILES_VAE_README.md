# M5.2 — Label-free SMILES VAE molecular generator

**Research use only:** learned molecule generation, not biological validation. This is a **character-level SMILES VAE** (bidirectional GRU encoder, Gaussian latent code, autoregressive GRU decoder). It is *not* a graph VAE, target-conditioned model, molecular docking system, or predictor of EGFR/HER2 potency.

## Rationale and integrity rules

- M5.0 used **BRICS fragments from 400 FIT dual-active molecules**; M5.2 uses **all 5,210 frozen FIT molecular structures**, without parsing any FIT or non-FIT pIC50 values. This comparison is **not training-data-matched or target-conditioning-matched**; report the methodological difference.
- It verifies the frozen source dataset, M4.3 manifest and CV, and M4.11 screening freeze before any training or sampling. The model is trained from scratch; no M4 RF or GINE parameters, calibration factors or thresholds are modified.
- All 10,866 source structures, without labels, are used **only for exact structure-novelty exclusion**; this is partly transductive and does not establish global novelty.
- Sequence lengths exceeding `--max-length` are **excluded rather than truncated**, with counts reported. Fail closed if more than 15% exceed this bound.
- Fixed 40-epoch default, KL warmup and random seed are **development settings**; the full 40-epoch model is used for sampling (no validation/test label-based epoch selection).
- Novelty, validity, uniqueness, chemistry-filter acceptance, nearest-FIT similarity and stereochemical ambiguity are measured **before and separately from any activity scoring**. Same RDKit chemical-property filters as BRICS M5.0; they are heuristics, not validated toxicity or synthesis criteria.
- Autoregressive sampling uses `z ~ N(0,I)` and default temperature 0.8, without using the frozen screening model to steer sampling. It does not silently repair invalid strings; decodes lacking EOS are rejected.
- A generated VAE candidate must later be scored by the **same frozen M4.11 RF90/GINE10 and PAT utility**, but existing `scripts.score_similarity_brics` only supports BRICS proofs and IDs. **Do not directly supply the VAE CSV to the BRICS-only scoring script**; M5.3 will add VAE-aware validation with matching inference logic.
- For candidate comparison, use per-library raw generation/validity/novelty/acceptance statistics. Report results **conditional on the property-filtered, distinct candidate pool** separately. Align sample size or explicitly disclose unequal sample sizes.
- Previous M5.1 BRICS candidates had maximum Tanimoto-to-FIT 0.156–0.413: all were classified into the lowest similarity band; do not interpret predicted potencies or conformal bounds as verified drug activity under this shift.

## Files

- `scripts/train_fit_smiles_vae.py` — preflight, train, and latent-prior generation.
- `ml/tests/test_m5_smiles_vae.py` — 16 synthetic tests; no private datasets required.
- `artifacts/models/M5_2_similarity_080_SMILES_VAE_fit_only.pt` — label-free generative checkpoint, not an M4 predictor.
- `reports/milestones/M5_2_similarity_080_SMILES_VAE_training.json` — training config, hashes, epoch diagnostics, exclusions.
- `reports/milestones/M5_2_similarity_080_SMILES_VAE_candidates.json` — generation acceptance/audit report.
- `reports/milestones/M5_2_similarity_080_SMILES_VAE_candidates_candidates.csv` — novelty-filtered *unscored* VAE structures.

## Windows PowerShell from repository root (`brics-molecular-generator` branch)

Ensure M5.0 and M4 scripts and frozen receipts already exist; M5.1 screening succeeded.

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_2_SMILES_VAE_fit_only_generator.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_m5_smiles_vae.py
uv run --locked --group gnn ruff check scripts/train_fit_smiles_vae.py ml/tests/test_m5_smiles_vae.py

# Strict provenance + label-free FIT structural-inventory audit; does not fit a model.
uv run --locked --group gnn python -m scripts.train_fit_smiles_vae --mode preflight

# Train VAE using only FIT SMILES; local CUDA if available.
uv run --locked --group gnn python -m scripts.train_fit_smiles_vae --mode train --device cuda

# Sample prior; same M5.0 chemistry filters and novelty checks.
uv run --locked --group gnn python -m scripts.train_fit_smiles_vae --mode generate --device cuda `
  --requested 1000 --attempts 30000 --sample-batch-size 256 --temperature 0.8
```

If training reports more than 15% too-long strings, examine the **label-free structural length distribution** and choose a larger max sequence length *before* training. Do not tune architecture or temperature on validation/test activity.

The default generation can produce fewer than 1,000 accepted candidates. The report records valid/invalid/duplicate/known/failed-properties counts. **Do not claim a full 1,000 if the VAE yields fewer.** If no molecules pass, generation fails without output and the training artifact is preserved.

Report exact RDKit and checkpoint provenance. The checkpoint and generation report are non-overwriting; don't remove existing artifacts to silently rerun a different experimental protocol.

## VAE architecture at a glance

1. Canonical FIT SMILES → character vocabulary and `[BOS]... [EOS]` token sequences. Truncation prohibited.
2. Bidirectional GRU encoder → `mu`, `logvar` → Gaussian latent sample `z`.
3. Teacher-forced GRU decoder reconstructs SMILES, trained with token CE + linearly annealed `beta * KL`.
4. Sample fresh `z` from `N(0,I)` and autoregressively decode strings.
5. RDKit structural validity → exact novelty → M5.0 descriptor filters → nearest FIT fingerprint similarity.
6. Output *unscored* SMILES. The frozen M4.11 scorer is applied only in a later module.

## Caveats

SMILES character sampling often yields invalid chemistry, especially with ring closures, aromaticity and stereochemistry. Reconstruction training loss is not a molecular-validity or novelty metric. The generator is unconditional; generation near dual-active FIT molecules is not ensured. Random-seed reproducibility is best effort across hardware and CUDA versions; checkpoint and generated CSV hashes provide hard provenance for the realized run.
