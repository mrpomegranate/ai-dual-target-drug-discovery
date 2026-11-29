"""M5.5: score M5.4 dual-active VAE candidates with frozen M4.11 RF/GINE/PAT.

Supports separately saved 20- and 300-epoch fine-tuned VAE libraries. This
script never reads experimental potency fields, trains a model, or changes
M4 calibration, selection weights, or cutoff. Generated structures are not
experimentally confirmed dual inhibitors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from scripts import calibrate_similarity_utility as cal
from scripts import evaluate_similarity_dev_validation as dev
from scripts import finetune_dual_active_vae as ft
from scripts import freeze_similarity_screening as m4screen
from scripts import generate_similarity_brics as brics
from scripts import run_similarity_rf_cv as rf
from scripts import score_similarity_brics as scorer
from scripts import score_similarity_vae as vae_scorer
from scripts import select_similarity_pat_threshold as pat
from scripts import train_fit_smiles_vae as vae

POLICY = "M5.5-frozen-M4.11-dual-active-VAE-inference-v1"
EXPECTED_ROLES = ["fit", "calibration", "threshold", "validation", "test"]
FORBIDDEN_FIELDS = vae_scorer.FORBIDDEN_COLUMNS | {
    "egfr_ensemble_pred", "her2_ensemble_pred", "pat_symmetric_lower_bound_utility",
    "egfr_lower_bound", "her2_lower_bound", "pat_flag_frozen_cutoff",
    "egfr_estimated_ic50_nM", "her2_estimated_ic50_nM",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_finetune_provenance(
    generation: dict, training: dict, parent: dict, *,
    candidates_path: Path, checkpoint_path: Path, training_path: Path,
    parent_checkpoint_path: Path, parent_report_path: Path,
    screening_freeze_path: Path,
) -> int:
    """Chain M5.4 outputs to 300ep original VAE and unchanged M4.11 by hashes."""
    require(generation.get("status") in {
        "M5_4_DUAL_ACTIVE_VAE_CANDIDATES_GENERATED_NOT_SCORED",
        "M5_4_DUAL_ACTIVE_VAE_PARTIAL_GENERATION_NOT_SCORED",
    } and generation.get("policy") == ft.POLICY and
            generation.get("generation_method") ==
            "SMILES_VAE_dual_active_finetuned_prior",
            "M5.4 generation status, policy, or method differs")
    require(training.get("status") == "M5_4_DUAL_ACTIVE_VAE_FINETUNED" and
            training.get("policy") == ft.POLICY and
            training.get("seed_count") == 400 and
            training.get("potency_roles_read") == ["fit"] and
            training.get("non_fit_potency_read") is False and
            training.get("m4_predictor_modified") is False and
            training.get("model_predictions_calculated") is False,
            "Fine-tune report must use exactly 400 FIT dual-active seeds")
    require(parent.get("status") == "M5_2_VAE_FIT_ONLY_TRAINED" and
            parent.get("policy") == vae.POLICY and
            parent.get("potency_labels_parsed") is False and
            parent.get("m4_predictor_modified") is False and
            parent.get("architecture", {}).get("epochs") == 300 and
            parent.get("training_stats", {}).get("trained_structures") == 5210,
            "Parent must be unchanged 300-epoch label-free FIT VAE")
    require(parent.get("checkpoint_sha256") == rf.sha256_file(parent_checkpoint_path),
            "Parent checkpoint hash differs from recorded pretrained model")
    parent_meta = {
        "parent_checkpoint_sha256": rf.sha256_file(parent_checkpoint_path),
        "parent_report_sha256": rf.sha256_file(parent_report_path),
    }
    require(training.get("parent") == parent_meta and
            generation.get("parent_checkpoint_sha256") ==
            parent_meta["parent_checkpoint_sha256"],
            "Fine-tune parent lineage does not match VAE-300")
    origin = training.get("origin", {})
    require(origin.get("dataset_sha256") == rf.EXPECTED_DATASET and
            origin.get("manifest_sha256") == rf.EXPECTED_MANIFEST and
            origin.get("fit_cv_sha256") == rf.EXPECTED_FOLDS and
            origin.get("screening_freeze_sha256") ==
            rf.sha256_file(screening_freeze_path) and
            parent.get("origin") == origin,
            "Frozen FIT and screening provenance changed")
    require(training.get("checkpoint_sha256") == rf.sha256_file(checkpoint_path)
            and generation.get("finetune_checkpoint_sha256") ==
            rf.sha256_file(checkpoint_path)
            and generation.get("finetune_report_sha256") ==
            rf.sha256_file(training_path)
            and generation.get("candidate_csv_sha256") ==
            rf.sha256_file(candidates_path),
            "Fine-tuned model, report, or candidate bytes changed")
    require(generation.get("source_dataset_sha256") == rf.EXPECTED_DATASET and
            generation.get("similarity_manifest_sha256") == rf.EXPECTED_MANIFEST and
            generation.get("screening_freeze_sha256") ==
            rf.sha256_file(screening_freeze_path) and
            generation.get("potency_roles_read") == [] and
            generation.get("source_finetune_potency_roles_read") == ["fit"] and
            generation.get("non_fit_potency_read") is False and
            generation.get("model_predictions_calculated") is False and
            generation.get("novelty_reference_roles") == EXPECTED_ROLES,
            "Fine-tuned generation accessed reserved labels or altered origin")
    config = training.get("finetune", {})
    require(config.get("epochs") in (20, 300) and
            config.get("seed") == 715 and
            config.get("batch_size") == 32 and
            math.isclose(float(config.get("learning_rate", 0)), 0.0001,
                         abs_tol=1e-15, rel_tol=0) and
            math.isclose(float(config.get("beta", 0)), 0.1,
                         abs_tol=1e-12, rel_tol=0),
            "Unrecognized M5.4 control fine-tuning recipe")
    sample = generation.get("sampling_config", {})
    counts = generation.get("counts", {})
    n = counts.get("accepted")
    require(type(n) is int and n > 0 and
            type(sample.get("requested")) is int and 0 < n <= sample["requested"]
            and sample.get("seed") == 714 and
            sample.get("attempts") == 30000 and
            sample.get("batch_size") == 256 and
            math.isclose(float(sample.get("temperature", 0)), 0.8,
                         abs_tol=1e-12, rel_tol=0),
            "M5.4 generation budget or accepted count differs")
    full = generation["status"] == "M5_4_DUAL_ACTIVE_VAE_CANDIDATES_GENERATED_NOT_SCORED"
    require(full == (n == sample["requested"]), "M5.4 full/partial count mismatch")
    nearest = generation.get("nearest_dual_active_fit", {})
    require(nearest.get("count") == n and
            type(nearest.get("high_similarity_to_seed_ge_0_8")) is int and
            0 <= nearest["high_similarity_to_seed_ge_0_8"] <= n,
            "Missing seed-nearest-neighbor provenance")
    require(training.get("seed_ids_sha256") and training.get("seed_smiles_sha256")
            and training.get("base_architecture") == parent.get("architecture") and
            training.get("vocab") == parent.get("vocab"),
            "Fine-tuned VAE architecture or seed identity differs from parent")
    return n


def validate_ft_candidates(csv_path: Path, expected_n: int, nearest: dict) -> list[dict]:
    """Require exact hashed VAEFT1 identities, no labels, and seed similarities."""
    rows: list[dict] = []
    seen_ids: set[str] = set()
    seen_smiles: set[str] = set()
    high = 0
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        require(scorer.REQUIRED_CANDIDATE_FIELDS.issubset(fields)
                and {"generation_method", "max_tanimoto_to_dual_active_fit"}.issubset(fields),
                "Fine-tuned candidate columns are incomplete")
        require(not fields.intersection(FORBIDDEN_FIELDS),
                "Unscored VAE input contains target labels or predictions")
        for row in reader:
            cid = row["candidate_id"]
            smiles = row["canonical_isomeric_smiles"]
            require(cid == "VAEFT1-" + hashlib.sha256(smiles.encode()).hexdigest()[:24],
                    "Candidate identity does not match hashed SMILES")
            require(cid not in seen_ids and smiles not in seen_smiles,
                    "Duplicate generated molecule or candidate ID")
            seen_ids.add(cid)
            seen_smiles.add(smiles)
            molecule = Chem.MolFromSmiles(smiles)
            require(molecule is not None and brics.canon(molecule) == smiles,
                    "Invalid or noncanonical candidate molecule")
            require(row["generation_method"] ==
                    "SMILES_VAE_dual_active_finetuned_prior"
                    and row["model_scored"] == "0"
                    and row["passes_exact_novelty"] == "1",
                    "Unexpected generator, novelty or scoring flag")
            require(int(row["generation_round"]) >= 0 and
                    int(row["unassigned_stereocenters"]) >= 0,
                    "Invalid generation round or stereo count")
            fit_sim = float(row["max_tanimoto_to_fit"])
            seed_sim = float(row["max_tanimoto_to_dual_active_fit"])
            require(math.isfinite(fit_sim) and math.isfinite(seed_sim) and
                    0 <= seed_sim <= 1 and 0 <= fit_sim <= 1 and
                    seed_sim <= fit_sim + 2e-6,
                    "Seed similarity cannot exceed nearest full-FIT similarity")
            high += int(seed_sim >= 0.8)
            for name in ("mw", "clogp", "tpsa", "hbd", "hba",
                         "rotatable", "heavy_atoms"):
                require(math.isfinite(float(row[name])), f"Nonfinite {name}")
            rows.append(row)
    require(len(rows) == expected_n, "Candidate count differs from generation report")
    # Underlying M5.4 report counted unrounded similarities. Boundary ties may
    # differ by 1e-6 after CSV rounding; require strict agreement elsewhere.
    require(abs(high - nearest["high_similarity_to_seed_ge_0_8"]) <= 1,
            "Seed-neighbor counts changed after generation")
    return rows


def similarity_strata(scored: list[dict]) -> dict:
    """Descriptive candidate performance conditional on seed similarity."""
    def band(sim: float) -> str:
        if sim < 0.4:
            return "seed_similarity_lt_0_4"
        if sim < 0.6:
            return "seed_similarity_0_4_to_lt_0_6"
        if sim < 0.8:
            return "seed_similarity_0_6_to_lt_0_8"
        return "seed_similarity_ge_0_8"

    groups: dict[str, list[dict]] = {}
    for r in scored:
        groups.setdefault(band(float(r["max_tanimoto_to_dual_active_fit"])), []).append(r)
    output = {}
    for name, rows in sorted(groups.items()):
        output[name] = {
            "n": len(rows),
            "pat_cutoff_flags": sum(int(r["pat_flag_frozen_cutoff"]) for r in rows),
            "median_pat_utility": float(np.median([
                r["pat_symmetric_lower_bound_utility"] for r in rows
            ])),
            "median_predicted_egfr_pic50": float(np.median([
                r["egfr_ensemble_pred"] for r in rows
            ])),
            "median_predicted_her2_pic50": float(np.median([
                r["her2_ensemble_pred"] for r in rows
            ])),
        }
    return output


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    base = Path("reports/milestones")
    for arg, default in (
        ("dataset", "data/interim/M2_1_scaffold_split_molecules.csv"),
        ("manifest", "data/interim/M4_0_similarity_080_candidate_manifest.csv"),
        ("fit-cv", base / "M4_1_similarity_080_integrity_fit_cv_folds.csv"),
        ("freeze", base / "M4_3_similarity_080_FROZEN.json"),
        ("selection", base / "M4_6_similarity_080_ensemble_selection.json"),
        ("refit", base / "M4_7_similarity_080_refit.json"),
        ("calibration", base / "M4_8_similarity_080_calibrated_utility.json"),
        ("threshold", base / "M4_9_similarity_080_PAT_threshold.json"),
        ("validation", base / "M4_10_similarity_080_dev_validation.json"),
        ("screening-freeze", base / "M4_11_similarity_080_SCREENING_FROZEN.json"),
        ("parent-checkpoint", "artifacts/models/M5_2c_similarity_080_SMILES_VAE_300ep.pt"),
        ("parent-report", base / "M5_2c_similarity_080_SMILES_VAE_300ep_training.json"),
        ("finetune-checkpoint", "artifacts/models/M5_4_similarity_080_DualActive_VAE_finetuned.pt"),
        ("finetune-report", base / "M5_4_similarity_080_DualActive_VAE_finetune.json"),
        ("generation-report", base / "M5_4_similarity_080_DualActive_VAE_candidates.json"),
        ("candidates", base / "M5_4_similarity_080_DualActive_VAE_candidates_candidates.csv"),
        ("out-prefix", base / "M5_5_similarity_080_DualActive_VAE20_screened"),
        ("model-dir", "artifacts/models"),
    ):
        p.add_argument("--" + arg, type=Path, default=Path(default))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--preflight", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    outputs = scorer.output_paths(args.out_prefix)
    require(not any(path.exists() for path in outputs.values()),
            "M5.5 refuses to overwrite existing scoring artifacts")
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
    require(frozen.get("status") == "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN" and
            frozen.get("report_sha256") == computed["report_sha256"] and
            frozen.get("model_sha256") == computed["model_sha256"] and
            frozen.get("source_dataset_sha256") == rf.EXPECTED_DATASET and
            frozen.get("similarity_manifest_sha256") == rf.EXPECTED_MANIFEST and
            frozen.get("external_confirmation_obtained") is False and
            math.isclose(float(frozen["utility_cutoff"]), cutoff,
                         rel_tol=0, abs_tol=1e-12),
            "Frozen M4.11 screening model or cutoff changed")

    generation = cal.read_object(args.generation_report)
    training = cal.read_object(args.finetune_report)
    parent = cal.read_object(args.parent_report)
    expected_n = validate_finetune_provenance(
        generation, training, parent, candidates_path=args.candidates,
        checkpoint_path=args.finetune_checkpoint,
        training_path=args.finetune_report,
        parent_checkpoint_path=args.parent_checkpoint,
        parent_report_path=args.parent_report,
        screening_freeze_path=args.screening_freeze,
    )
    candidates = validate_ft_candidates(
        args.candidates, expected_n, generation["nearest_dual_active_fit"],
    )
    if args.preflight:
        print(json.dumps({
            "status": "M5_5_DUAL_ACTIVE_VAE_PREFLIGHT_PASSED",
            "candidates": len(candidates),
            "finetune_epochs": training["finetune"]["epochs"],
            "finetune_checkpoint_sha256": rf.sha256_file(args.finetune_checkpoint),
            "candidate_csv_sha256": rf.sha256_file(args.candidates),
            "frozen_screening_sha256": rf.sha256_file(args.screening_freeze),
            "frozen_cutoff": cutoff,
            "model_sha256": {name: rf.sha256_file(path)
                             for name, path in model_paths.items()},
            "experimental_potency_parsed": False,
            "model_predictions_calculated": False,
        }, indent=2, sort_keys=True))
        return 0

    forests, gine = cal.load_predictive_models(
        model_paths, refit_receipt, device=args.device,
    )
    rf_pred, gine_pred, spread = scorer.predict_inference(
        candidates, forests, gine, device=args.device,
    )
    scored = scorer.score_rows(
        candidates, rf_pred, gine_pred, spread, calibrators, cutoff=cutoff,
    )
    vae_scorer.add_predicted_ic50(scored)
    summary = vae_scorer.make_summary(scored)
    summary["nearest_dual_active_fit"] = {
        "median": float(np.median([
            float(r["max_tanimoto_to_dual_active_fit"]) for r in scored
        ])),
        "high_similarity_to_seed_ge_0_8": sum(
            float(r["max_tanimoto_to_dual_active_fit"]) >= 0.8 for r in scored
        ),
    }
    summary["seed_similarity_strata"] = similarity_strata(scored)
    summary["similarity_to_fit_bands"] = dict(sorted(Counter(
        scorer.similarity_band(float(r["max_tanimoto_to_fit"])) for r in scored
    ).items()))
    report = {
        "status": "M5_5_DUAL_ACTIVE_VAE_INFERENCE_ONLY_SCREEN_COMPLETE",
        "policy": POLICY,
        "fine_tune_epochs": training["finetune"]["epochs"],
        "candidate_generator": "M5.4_dual_active_FIT_finetuned_SMILES_VAE",
        "candidate_count": len(scored),
        "model": "M4.11_RF90_GINE10_unchanged",
        "ensemble_weights": {"rf": cal.RF_WEIGHT, "gine": cal.GINE_WEIGHT},
        "frozen_pat_utility_cutoff": cutoff,
        "summary": summary,
        "non_fit_potency_parsed": False,
        "any_experimental_potency_parsed": False,
        "any_model_training_recalibration_or_threshold_selection": False,
        "top_ranked_candidate_id": scored[0]["candidate_id"],
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": rf.EXPECTED_FOLDS,
            "m4_screening_freeze_sha256": rf.sha256_file(args.screening_freeze),
            "parent_checkpoint_sha256": rf.sha256_file(args.parent_checkpoint),
            "parent_training_report_sha256": rf.sha256_file(args.parent_report),
            "finetune_checkpoint_sha256": rf.sha256_file(args.finetune_checkpoint),
            "finetune_training_report_sha256": rf.sha256_file(args.finetune_report),
            "generation_report_sha256": rf.sha256_file(args.generation_report),
            "candidate_csv_sha256": rf.sha256_file(args.candidates),
            "model_sha256": {name: rf.sha256_file(path)
                             for name, path in model_paths.items()},
            "rdkit_version": rdBase.rdkitVersion,
        },
        "limitations": [
            "Predicted pIC50/IC50 nM are in-silico estimates, not observed activity.",
            "Dual-active generator seeds belong to the same FIT cohort as the predictors.",
            "Higher seed similarity may inflate model estimates through training overlap.",
            "M4.11 nominal intervals do not guarantee coverage on novel molecules.",
            "High Tanimoto similarity is not proof of activity or synthesis feasibility.",
            "PAT ranking did not improve validation Precision@10/20/40 in M4.10.",
        ],
    }
    scorer.write_csv(outputs["scored"], scored)
    report["scored_csv_sha256"] = rf.sha256_file(outputs["scored"])
    report["outputs"] = {name: str(path) for name, path in outputs.items()}
    outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    outputs["json"].write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "fine_tune_epochs": report["fine_tune_epochs"],
        "summary": summary,
        "top_ranked_candidate_id": report["top_ranked_candidate_id"],
        "outputs": report["outputs"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
