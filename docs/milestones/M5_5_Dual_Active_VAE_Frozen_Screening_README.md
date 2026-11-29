# M5.5 — Frozen M4.11 screening of dual-active-focused VAE libraries

**Research use only.** Predicted EGFR/HER2 pIC50, derived IC50 in nM, and PAT utility are computational estimates, not assay measurements, concentrations to administer, or experimental evidence of inhibition.

## Research objective

Compare two independently fine-tuned molecular generators, both initialized from the same 300-epoch unconditional VAE checkpoint and trained on the **same 400 FIT-role experimentally dual-active structures**:

- M5.4: 20-epoch fine-tune (`seed=715`, LR `1e-4`, beta `0.1`).
- M5.4b: 300-epoch fine-tune with the same starting checkpoint and recipe.

The VAE checkpoint is a **generator**, never an activity predictor. All scoring uses the preexisting **frozen M4.11 RF=0.9/GINE=0.1** predictor, original M4.8 calibration and M4.9 decision cutoff. No pIC50 labels are read by this scoring driver, and no training, calibration, cutoff or ranking weights change.

## Install / smoke-test (PowerShell, repository root)

```powershell
Expand-Archive `
  -Path "$HOME\Downloads\M5_5_DualActive_VAE_Frozen_Screening.zip" `
  -DestinationPath . -Force

uv run --locked --group gnn pytest -q `
  ml/tests/test_m5_dual_active_screening.py

uv run --locked --group gnn ruff check `
  scripts/score_dual_active_vae.py `
  ml/tests/test_m5_dual_active_screening.py
```

The script imports preexisting M4 modules and M5.0/M5.1/M5.2/M5.3/M5.4 modules. Run this on an M5 branch that includes all those milestones. It never overwrites completed scoring output.

## 20-epoch fine-tune: preflight then GPU scoring

The defaults refer to M5.4's original 20-epoch checkpoint and candidate library:

```powershell
uv run --locked --group gnn python `
  -m scripts.score_dual_active_vae --preflight

uv run --locked --group gnn python `
  -m scripts.score_dual_active_vae --device cuda
```

Outputs:

- `reports/milestones/M5_5_similarity_080_DualActive_VAE20_screened.json`
- `reports/milestones/M5_5_similarity_080_DualActive_VAE20_screened_scored_candidates.csv`

## 300-epoch fine-tune: preflight then GPU scoring

```powershell
$base = "reports/milestones"
$ft300 = @(
  "--parent-checkpoint", "artifacts/models/M5_2c_similarity_080_SMILES_VAE_300ep.pt",
  "--parent-report", "$base/M5_2c_similarity_080_SMILES_VAE_300ep_training.json",
  "--finetune-checkpoint", "artifacts/models/M5_4b_similarity_080_DualActive_VAE_finetuned_300ep.pt",
  "--finetune-report", "$base/M5_4b_similarity_080_DualActive_VAE_finetune_300ep.json",
  "--generation-report", "$base/M5_4b_similarity_080_DualActive_VAE_candidates.json",
  "--candidates", "$base/M5_4b_similarity_080_DualActive_VAE_candidates_candidates.csv",
  "--out-prefix", "$base/M5_5_similarity_080_DualActive_VAE300_screened"
)

uv run --locked --group gnn python `
  -m scripts.score_dual_active_vae @ft300 --preflight

uv run --locked --group gnn python `
  -m scripts.score_dual_active_vae @ft300 --device cuda
```

## Comparison after both have run

```powershell
$base = "reports/milestones"
$names = @(
  "M5_5_similarity_080_DualActive_VAE20_screened.json",
  "M5_5_similarity_080_DualActive_VAE300_screened.json"
)
$names | ForEach-Object {
  $r = Get-Content "$base/$_" | ConvertFrom-Json
  [pscustomobject]@{
    Experiment = $_
    N = $r.summary.scored
    EGFR_pIC50_Median = [math]::Round($r.summary.egfr_ensemble_pIC50.median,3)
    HER2_pIC50_Median = [math]::Round($r.summary.her2_ensemble_pIC50.median,3)
    EGFR_IC50_nM_Median = [math]::Round($r.summary.egfr_estimated_ic50_nM.median,1)
    HER2_IC50_nM_Median = [math]::Round($r.summary.her2_estimated_ic50_nM.median,1)
    Both_pIC50_gt_6 = $r.summary.both_ensemble_predictions_pic50_over_6
    PAT_Flagged = $r.summary.flagged_at_frozen_cutoff
    Median_Seed_Tanimoto = [math]::Round($r.summary.nearest_dual_active_fit.median,3)
    Seed_Near_0_8 = $r.summary.nearest_dual_active_fit.high_similarity_to_seed_ge_0_8
  }
} | Format-Table -AutoSize
```

## Provenance and safeguards

- Verifies frozen dataset, M4 manifest, fit-CV, M4.11 freeze, RF/GINE checkpoints, calibration, cutoff.
- Verifies M5.2c 300-epoch parent VAE, M5.4 fine-tuning checkpoint/report and exact generator candidate CSV SHA-256; accepts only the 20- and 300-epoch fine-tune recipes.
- Requires 400 FIT-role dual-active seeds; no reserved potency role is used during generation or screening.
- Validates the input `VAEFT1-` IDs, canonical SMILES, novelty flags, chemical descriptors and nearest-dual-active seed similarity.
- Reports pIC50 and converted IC50 nM, frozen PAT score and threshold flag, chemical review flags and empirical **descriptive** nearest-neighbor groups. Group-specific breakdowns are for interpretation; do not posthoc change M4 scoring.
- Files contain structural IDs, SMILES, predictions and chemical descriptors. Review intellectual-property/data-sharing permissions before publishing.

## Key limitations

The dual-active training seeds were part of the original RF/GINE FIT set; higher generated similarity to these compounds can appear to improve predictor scores without demonstrating real biological activity. A fingerprint similarity of 1.0 is not necessarily an exact structural duplicate. The already observed M4 EGFR nominal 90% interval undercoverage (84.6% on exploratory validation) means its uncertainty bounds should be especially cautious on generated candidates. The VAE generator is not trained with any experimental outcomes of its generated compounds. The reported F1, AP, cutoff flags and pIC50 are **predictions**, not experimental findings.
