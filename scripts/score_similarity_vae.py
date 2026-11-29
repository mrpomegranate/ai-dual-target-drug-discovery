"""M5.3: Score an audited M5.2 prior-sampled SMILES-VAE library with frozen M4.11.

Read NO experimental potency. Reuse M5.1's exact inference graph, Morgan RF,
GINE ensemble, calibrator, and PAT utility implementation. A separately saved
VAE checkpoint generates molecules but is NEVER used as an activity predictor.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from rdkit import Chem, rdBase

from scripts import calibrate_similarity_utility as cal
from scripts import evaluate_similarity_dev_validation as dev
from scripts import freeze_similarity_screening as m4screen
from scripts import generate_similarity_brics as brics
from scripts import run_similarity_rf_cv as rf
from scripts import score_similarity_brics as m5score
from scripts import select_similarity_pat_threshold as pat
from scripts import train_fit_smiles_vae as vae

POLICY = "M5.3-unchanged-M4.11-inference-only-SMILES-VAE-screen-v1"
EXPECTED_ROLES = ["fit", "calibration", "threshold", "validation", "test"]
FORBIDDEN_COLUMNS = {
    "egfr_pic50", "her2_pic50", "egfr_pIC50", "her2_pIC50",
    "egfr_mask", "her2_mask", "measured_egfr", "measured_her2",
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_vae_provenance(
    generation: dict, training: dict, *, candidates_path: Path,
    checkpoint_path: Path, training_path: Path, screening_freeze: Path,
) -> int:
    """Require identical unscored VAE candidate bytes and a FIT-only prior model."""
    check(generation.get("status") in {
        "M5_2_VAE_CANDIDATES_GENERATED_NOT_SCORED",
        "M5_2_VAE_PARTIAL_GENERATION_NOT_SCORED",
    }, "VAE generation must be unscored M5.2 output")
    check(generation.get("policy") == vae.POLICY and
          generation.get("generation_method") == "SMILES_VAE_prior",
          "Unexpected VAE generator or policy")
    check(training.get("status") == "M5_2_VAE_FIT_ONLY_TRAINED" and
          training.get("policy") == vae.POLICY and
          training.get("potency_labels_parsed") is False and
          training.get("m4_predictor_modified") is False,
          "VAE train report is not label-free FIT-only original")
    origin = training.get("origin", {})
    check(origin.get("dataset_sha256") == rf.EXPECTED_DATASET and
          origin.get("manifest_sha256") == rf.EXPECTED_MANIFEST and
          origin.get("fit_cv_sha256") == rf.EXPECTED_FOLDS and
          origin.get("screening_freeze_sha256") == rf.sha256_file(screening_freeze),
          "VAE training provenance differs from frozen M4.11")
    check(training.get("training_stats", {}).get("trained_structures") == 5210 and
          training.get("training_stats", {}).get("excluded_long_smiles") == 0,
          "Unexpected VAE training inventory")
    check(training.get("checkpoint_sha256") == rf.sha256_file(checkpoint_path) and
          generation.get("vae_checkpoint_sha256") == rf.sha256_file(checkpoint_path) and
          generation.get("vae_train_report_sha256") == rf.sha256_file(training_path),
          "VAE checkpoint/training report hashes differ")
    check(generation.get("source_dataset_sha256") == rf.EXPECTED_DATASET and
          generation.get("similarity_manifest_sha256") == rf.EXPECTED_MANIFEST and
          generation.get("screening_freeze_sha256") == rf.sha256_file(screening_freeze) and
          generation.get("candidate_csv_sha256") == rf.sha256_file(candidates_path),
          "VAE candidate or M4 provenance hash differs")
    check(generation.get("potency_roles_read") == [] and
          generation.get("model_predictions_calculated") is False and
          generation.get("novelty_reference_roles") == EXPECTED_ROLES,
          "VAE source roles or inference status differ")
    sample = generation.get("sampling_config", {})
    counts = generation.get("counts", {})
    n = counts.get("accepted")
    check(isinstance(n, int) and n > 0 and
          isinstance(sample.get("requested"), int) and
          n <= sample["requested"] and
          sample.get("seed") == 714 and
          math.isfinite(float(sample.get("temperature", float("nan")))) and
          0 < float(sample["temperature"]) <= 2,
          "Invalid VAE sampling report")
    check((generation["status"] == "M5_2_VAE_CANDIDATES_GENERATED_NOT_SCORED") ==
          (n == sample["requested"]), "VAE full/partial count mismatch")
    return n


def validate_vae_candidates(csv_path: Path, expected_n: int) -> list[dict]:
    """Verify ID/SMILES uniqueness, exact canonical structures, numeric descriptors."""
    rows: list[dict] = []
    ids: set[str] = set()
    smiles_set: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        check(m5score.REQUIRED_CANDIDATE_FIELDS.issubset(fields) and
              "generation_method" in fields,
              "VAE CSV lacks required unscored chemistry columns")
        check(not (FORBIDDEN_COLUMNS & fields),
              "VAE candidates must have no experimental potency/mask columns")
        for row in reader:
            cid = row["candidate_id"]
            smiles = row["canonical_isomeric_smiles"]
            check(cid not in ids and smiles not in smiles_set,
                  "Duplicate VAE SMILES or candidate ID")
            check(cid == "VAE1-" + hashlib.sha256(smiles.encode()).hexdigest()[:24],
                  "VAE candidate ID/hash differs from SMILES")
            mol = Chem.MolFromSmiles(smiles)
            check(mol is not None and brics.canon(mol) == smiles,
                  "Invalid/noncanonical VAE SMILES")
            check(row["generation_method"] == "SMILES_VAE_prior" and
                  row["model_scored"] == "0" and
                  row["passes_exact_novelty"] == "1",
                  "VAE candidate was scored or novelty/generator changed")
            check(int(row["generation_round"]) >= 0 and
                  int(row["unassigned_stereocenters"]) >= 0,
                  "Negative sequence batch or stereocenter count")
            similarity = float(row["max_tanimoto_to_fit"])
            check(math.isfinite(similarity) and 0 <= similarity <= 1,
                  "Invalid nearest-FIT similarity")
            for descriptor in ("mw", "clogp", "tpsa", "hbd", "hba", "rotatable", "heavy_atoms"):
                number = float(row[descriptor])
                check(math.isfinite(number), f"Invalid VAE {descriptor}")
            ids.add(cid)
            smiles_set.add(smiles)
            rows.append(row)
    check(len(rows) == expected_n, "VAE CSV row count differs from generation report")
    return rows


def add_predicted_ic50(scored: list[dict]) -> None:
    """Convert pIC50 into estimated IC50 nM, never a measured/dosing concentration."""
    for row in scored:
        for target in ("egfr", "her2"):
            p = float(row[f"{target}_ensemble_pred"])
            estimate = 10 ** (9 - p)
            check(math.isfinite(estimate) and estimate > 0,
                  "Unrepresentable model-equivalent IC50 concentration")
            row[f"{target}_estimated_ic50_nM"] = estimate
        row["both_ensemble_predictions_pic50_over_6"] = int(
            float(row["egfr_ensemble_pred"]) > 6.0 and
            float(row["her2_ensemble_pred"]) > 6.0
        )


def make_summary(scored: list[dict]) -> dict:
    summary = m5score.summarize(scored)
    summary["both_ensemble_predictions_pic50_over_6"] = sum(
        r["both_ensemble_predictions_pic50_over_6"] for r in scored
    )
    for target in ("egfr", "her2"):
        values = sorted(r[f"{target}_estimated_ic50_nM"] for r in scored)
        n = len(values)
        summary[f"{target}_estimated_ic50_nM"] = {
            "min": values[0], "median": (
                values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2
            ), "max": values[-1],
        }
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    base = Path("reports/milestones")
    p.add_argument("--dataset", type=Path,
                   default=Path("data/interim/M2_1_scaffold_split_molecules.csv"))
    p.add_argument("--manifest", type=Path,
                   default=Path("data/interim/M4_0_similarity_080_candidate_manifest.csv"))
    p.add_argument("--fit-cv", type=Path,
                   default=base / "M4_1_similarity_080_integrity_fit_cv_folds.csv")
    p.add_argument("--freeze", type=Path,
                   default=base / "M4_3_similarity_080_FROZEN.json")
    p.add_argument("--selection", type=Path,
                   default=base / "M4_6_similarity_080_ensemble_selection.json")
    p.add_argument("--refit", type=Path,
                   default=base / "M4_7_similarity_080_refit.json")
    p.add_argument("--calibration", type=Path,
                   default=base / "M4_8_similarity_080_calibrated_utility.json")
    p.add_argument("--threshold", type=Path,
                   default=base / "M4_9_similarity_080_PAT_threshold.json")
    p.add_argument("--validation", type=Path,
                   default=base / "M4_10_similarity_080_dev_validation.json")
    p.add_argument("--screening-freeze", type=Path,
                   default=base / "M4_11_similarity_080_SCREENING_FROZEN.json")
    p.add_argument("--generation-report", type=Path,
                   default=base / "M5_2_similarity_080_SMILES_VAE_candidates.json")
    p.add_argument("--candidates", type=Path,
                   default=base / "M5_2_similarity_080_SMILES_VAE_candidates_candidates.csv")
    p.add_argument("--vae-training-report", type=Path,
                   default=base / "M5_2_similarity_080_SMILES_VAE_training.json")
    p.add_argument("--vae-checkpoint", type=Path,
                   default=Path("artifacts/models/M5_2_similarity_080_SMILES_VAE_fit_only.pt"))
    p.add_argument("--out-prefix", type=Path,
                   default=base / "M5_3_similarity_080_VAE40_screened")
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--preflight", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    paths = m5score.output_paths(args.out_prefix)
    check(not any(path.exists() for path in paths.values()),
          "M5.3 refuses to overwrite previous screening artifacts")
    refit_receipt, model_paths = cal.verify_refit(
        manifest=args.manifest, cv=args.fit_cv, freeze=args.freeze,
        selection=args.selection, dataset=args.dataset, refit=args.refit,
        model_dir=args.model_dir,
    )
    calibration = cal.read_object(args.calibration)
    calibrators = pat.validate_calibration(
        calibration, dataset=args.dataset, manifest=args.manifest,
        cv=args.fit_cv, freeze=args.freeze, selection=args.selection,
        refit=args.refit, models=model_paths,
    )
    threshold = cal.read_object(args.threshold)
    cutoff = dev.validate_threshold_receipt(
        threshold, dataset=args.dataset, manifest=args.manifest,
        cv=args.fit_cv, freeze=args.freeze, selection=args.selection,
        refit=args.refit, calibration=args.calibration,
        models=model_paths, calibrators=calibrators,
    )
    receipt_paths = {
        "freeze": args.freeze, "selection": args.selection, "refit": args.refit,
        "calibration": args.calibration, "threshold": args.threshold,
        "validation": args.validation,
    }
    computed = m4screen.audit_receipts(receipt_paths, model_dir=args.model_dir)
    frozen = cal.read_object(args.screening_freeze)
    check(frozen.get("status") == "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN" and
          frozen.get("report_sha256") == computed["report_sha256"] and
          frozen.get("model_sha256") == computed["model_sha256"] and
          frozen.get("source_dataset_sha256") == rf.EXPECTED_DATASET and
          frozen.get("similarity_manifest_sha256") == rf.EXPECTED_MANIFEST and
          frozen.get("external_confirmation_obtained") is False,
          "M4.11 freeze and model/report hashes have diverged")
    check(math.isclose(float(frozen["utility_cutoff"]), cutoff, abs_tol=1e-12,
                       rel_tol=0), "Frozen M4.11 cutoff mismatch")
    generation = cal.read_object(args.generation_report)
    training = cal.read_object(args.vae_training_report)
    expected = validate_vae_provenance(
        generation, training, candidates_path=args.candidates,
        checkpoint_path=args.vae_checkpoint,
        training_path=args.vae_training_report,
        screening_freeze=args.screening_freeze,
    )
    candidates = validate_vae_candidates(args.candidates, expected)
    if args.preflight:
        print(json.dumps({
            "status": "M5_3_VAE_PREFLIGHT_PASSED", "candidates": len(candidates),
            "vae_checkpoint_sha256": rf.sha256_file(args.vae_checkpoint),
            "candidate_csv_sha256": rf.sha256_file(args.candidates),
            "screening_freeze_sha256": rf.sha256_file(args.screening_freeze),
            "model_sha256": {k: rf.sha256_file(p) for k, p in model_paths.items()},
            "frozen_cutoff": cutoff, "potency_labels_parsed": False,
            "model_predictions_calculated": False,
        }, indent=2, sort_keys=True))
        return 0
    forests, gine = cal.load_predictive_models(model_paths, refit_receipt,
                                                device=args.device)
    rf_predictions, gine_predictions, spread = m5score.predict_inference(
        candidates, forests, gine, device=args.device,
    )
    scored = m5score.score_rows(candidates, rf_predictions, gine_predictions,
                                spread, calibrators, cutoff=cutoff)
    add_predicted_ic50(scored)
    report = {
        "status": "M5_3_VAE_INFERENCE_ONLY_SCREEN_COMPLETE",
        "policy": POLICY,
        "candidate_generator": "M5.2_unconditional_SMILES_VAE_prior",
        "candidate_count": len(candidates),
        "model": "M4.11_RF90_GINE10_unchanged",
        "ensemble_weights": {"rf": cal.RF_WEIGHT, "gine": cal.GINE_WEIGHT},
        "frozen_pat_utility_cutoff": cutoff,
        "utility_formula": frozen["pat_scoring_rule"],
        "summary": make_summary(scored),
        "non_fit_potency_parsed": False,
        "any_experimental_potency_parsed": False,
        "any_model_training_recalibration_or_threshold_selection": False,
        "top_ranked_candidate_id": scored[0]["candidate_id"],
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": rf.EXPECTED_FOLDS,
            "m4_screening_freeze_sha256": rf.sha256_file(args.screening_freeze),
            "vae_training_report_sha256": rf.sha256_file(args.vae_training_report),
            "vae_checkpoint_sha256": rf.sha256_file(args.vae_checkpoint),
            "vae_generation_report_sha256": rf.sha256_file(args.generation_report),
            "vae_candidate_csv_sha256": rf.sha256_file(args.candidates),
            "model_sha256": {k: rf.sha256_file(p) for k, p in model_paths.items()},
            "rdkit_version": rdBase.rdkitVersion,
        },
        "limitations": [
            "Inferred IC50 nM is converted from predicted pIC50; no activity or concentrations were measured.",
            "No calibrated coverage is guaranteed on generated, chemically shifted structures.",
            "ECFP4 maximum similarity to FIT is descriptive, not verified applicability-domain coverage.",
            "All results are in-silico screening hypotheses; experimental evaluation is required.",
            "The M4 PAT score showed no Precision@10/20/40 increase in exploratory validation.",
            "Do not tune frozen M4 models or calibration on M5 generated-screening outcomes.",
        ],
    }
    m5score.write_csv(paths["scored"], scored)
    report["scored_csv_sha256"] = rf.sha256_file(paths["scored"])
    report["outputs"] = {key: str(path) for key, path in paths.items()}
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "summary": report["summary"],
        "top_ranked_candidate_id": report["top_ranked_candidate_id"],
        "outputs": report["outputs"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
