# M5.4 — Dual-active-focused FIT-only SMILES VAE

**Research only**. This experiment compares unconditional prior generation with a
VAE fine-tuned on experimentally dual-active structures. Molecular candidates
are hypothetical; neither generator nor the frozen screening model establishes
binding, synthesized accessibility, safety, or measured IC50.

## Hypothesis and frozen controls

- Parent: **300-epoch** unconditional M5.2c SMILES VAE, trained on the 5,210
  frozen M4 FIT structures, no target labels.
- Fine-tune: **only the 400 accepted dual-active FIT-role structures**, with
  measured EGFR **and** HER2 pIC50 strictly > 6.0. Those are the *same 400* as
  the BRICS seed set; their chemistry is already seen by M4 predictive models.
- Fixed recipe (not chosen by screening performance): 20 epochs, AdamW
  learning rate 1e-4, batch 32, KL beta=0.1, gradient clip 5, seed 715.
- Unchanged original VAE vocabulary, SMILES encoder/decoder architecture,
  prior-sampling code, M5.0 chemical/property gates, and source novelty inventory.
- No access to calibration/threshold/validation/test labels. No changes to any
  M4.11 RF/GINE, calibration, utility, cutoff, or model artifact.
- Preflight reads *no potency fields*. Fine-tuning reads FIT-role labels only
  for activity seed selection. Generation reads *no potency fields*; the
  hashed seed structures needed for diagnostics are recorded in the local
  fine-tuned checkpoint.
- Exact-novelty exclusion is against all 10,866 curated molecules. ECFP4
  nearest-neighbor similarity is reported to all 5,210 FIT molecules and
  separately to the 400 dual-active FIT seeds. Similarity=1 does not
  necessarily mean exact canonical-SMILES identity (fingerprint collisions
  or stereochemical differences are possible).

## Setup (PowerShell, from repository root)

```powershell
Expand-Archive -Path "$HOME\Downloads\M5_4_dual_active_vae_finetune.zip" -DestinationPath . -Force
uv run --locked --group gnn pytest -q ml/tests/test_m5_dual_active_vae.py
uv run --locked --group gnn ruff check scripts/finetune_dual_active_vae.py ml/tests/test_m5_dual_active_vae.py
```

## Preflight: read-only checks, no potency parsing

```powershell
uv run --locked --group gnn python -m scripts.finetune_dual_active_vae --mode preflight
```

Expected `M5_4_DUAL_ACTIVE_PREFLIGHT_PASSED`, parent epochs=300, FIT=5210,
expected dual-active seed count=400, `potency_labels_parsed: false`.

## Train distinct fine-tuned checkpoint

```powershell
uv run --locked --group gnn python -m scripts.finetune_dual_active_vae --mode finetune --device cuda
```

Outputs (refuses overwrite):
- `artifacts/models/M5_4_similarity_080_DualActive_VAE_finetuned.pt`
- `reports/milestones/M5_4_similarity_080_DualActive_VAE_finetune.json`

## Sample hypothetical candidates

```powershell
uv run --locked --group gnn python -m scripts.finetune_dual_active_vae `
  --mode generate --device cuda --requested 1000 --attempts 30000 `
  --sample-batch-size 256 --temperature 0.8
```

Outputs (refuses overwrite):
- `reports/milestones/M5_4_similarity_080_DualActive_VAE_candidates.json`
- `reports/milestones/M5_4_similarity_080_DualActive_VAE_candidates_candidates.csv`

Generates from the standard latent prior and applies the **same descriptive
chemistry filters** and novelty exclusion as M5.2c. The report has the
number of attempted, RDKit-invalid, curated, duplicate, property-rejected and
accepted structures, plus nearest dual-active seed similarity. If fewer than
1000 survive, the report records that fact.

## Next: M5.5 screening and matched comparison

Do **not** pass this library directly to `scripts.score_similarity_vae`: M5.3
correctly requires an original unconditional M5.2 policy/ID format. The M5.5
scorer must extend provenance checks for the new M5.4 policy and `VAEFT1-*`
identifiers while reusing M5.1's *unchanged* numerical RF90/GINE10/PAT
inference. Evaluate equal-sized libraries (BRICS, unconditional VAE300,
dual-active-fine-tuned VAE), keeping generation attempts/validity denominators
separate from the 1000 accepted candidates. Compare predicted potencies,
cutoff flags, distribution of nearest-FIT and nearest-seed similarities,
stereochemical ambiguity, alerts, and chemical diversity. Any apparent
predicted-activity improvement is susceptible to generator-model feedback
and near-memorization; it is not independent potency validation.

## Caveats

- 400 label-selected seeds overlap M4's predictive training set. This is
  expected for a conditional-generative development experiment, but it makes
  high scorer predictions especially vulnerable to memorization/feedback.
- A predetermined 20-epoch run avoids posthoc selection from M4 validation
  metrics, but cannot estimate generalization or prove the optimal epoch.
- Existing M4 EGFR 90% intervals only covered 84.6% on exploratory validation.
  Coverage is not guaranteed on generated molecules.
- Store/checkpoint/hash your 300-epoch parent and M5.4 fine-tuned models.
  Do not overwrite them or the frozen M4.11 models.
