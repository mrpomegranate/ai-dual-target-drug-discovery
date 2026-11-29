"""M5.1: inference-only BRICS screening with unchanged frozen M4 RF90/GINE10.

Check M5.0 candidate hashes, all M4 receipts and model hashes before scoring.
Do not read pIC50 from any M4 role, refit, recalibrate, select a threshold,
or claim activity/coverage on generated molecules. This is computational triage.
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
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from scripts import calibrate_similarity_utility as cal
from scripts import evaluate_similarity_dev_validation as dev
from scripts import freeze_similarity_screening as m4screen
from scripts import generate_similarity_brics as brics
from scripts import run_similarity_rf_cv as rf
from scripts import select_similarity_pat_threshold as pat

POLICY = "M5.1-unmodified-M4.11-inference-only-BRICS-screen-v1"
REQUIRED_CANDIDATE_FIELDS = {
    "candidate_id", "canonical_isomeric_smiles", "generation_round",
    "max_tanimoto_to_fit", "passes_exact_novelty", "model_scored", "mw",
    "clogp", "tpsa", "hbd", "hba", "rotatable", "heavy_atoms",
    "unassigned_stereocenters",
}
# Descriptive chemical review flags only; NOT validated toxicology alerts.
REVIEW_SMARTS = {
    "aldehyde": "[CX3H1](=O)[#6]",
    "epoxide": "[C;r3]1[O;r3][C;r3]1",
    "nitro": "[N+](=O)[O-]",
    "peroxide": "[O;X2]-[O;X2]",
    "alkyl_halide": "[CX4]-[F,Cl,Br,I]",
}
_PATTERNS = {name: Chem.MolFromSmarts(pattern) for name, pattern in REVIEW_SMARTS.items()}
if any(value is None for value in _PATTERNS.values()):
    raise RuntimeError("Invalid M5.1 structural-review SMARTS")


def output_paths(prefix: Path) -> dict[str, Path]:
    return {
        "json": prefix.with_suffix(".json"),
        "scored": prefix.with_name(prefix.name + "_scored_candidates.csv"),
    }


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _float(value: str, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite {name}")
    return result


def validate_candidates(report: dict, csv_path: Path, screening_path: Path) -> list[dict]:
    """Verify exact M5.0 CSV bytes and candidate chemistry without potency data."""
    _check(report.get("status") in {
        "M5_0_CANDIDATES_GENERATED_NOT_SCORED",
        "M5_0_PARTIAL_GENERATION_NOT_SCORED",
    }, "M5.0 report must describe unscored BRICS candidates")
    _check(report.get("policy") == brics.M5_POLICY, "Incorrect M5.0 generation policy")
    _check(report.get("source_dataset_sha256") == rf.EXPECTED_DATASET
           and report.get("similarity_manifest_sha256") == rf.EXPECTED_MANIFEST,
           "M5.0 source/manifest provenance differs from M4")
    _check(report.get("screening_freeze_sha256") == rf.sha256_file(screening_path),
           "M5.0 was generated for another screening freeze")
    _check(report.get("potency_roles_read") == ["fit"]
           and report.get("model_predictions_calculated") is False,
           "M5.0 source roles or scoring declaration differ")
    _check(report.get("novelty_reference_roles") ==
           ["fit", "calibration", "threshold", "validation", "test"],
           "M5.0 novelty reference roles changed")
    _check(report.get("seed_molecules") == brics.EXPECTED_SEEDS,
           "M5.0 seed count differs from audited fit-only seeds")
    _check(report.get("candidate_csv_sha256") == rf.sha256_file(csv_path),
           "M5.0 candidate CSV changed after generation")
    config = report.get("config", {})
    _check(config.get("seed") == 714 and config.get("max_depth") in (1, 2, 3),
           "M5.0 generation settings missing or changed")
    _check(isinstance(config.get("rounds"), int) and config["rounds"] > 0,
           "M5.0 generation rounds invalid")
    counts = report.get("counts", {})
    expected = counts.get("accepted")
    _check(isinstance(expected, int) and expected > 0
           and expected <= config.get("requested", 0),
           "M5.0 accepted count invalid")
    if report["status"] == "M5_0_CANDIDATES_GENERATED_NOT_SCORED":
        _check(expected == config["requested"], "Full-generation count differs")
    else:
        _check(expected < config["requested"], "Partial-generation count differs")
    rows: list[dict] = []
    seen_ids: set[str] = set()
    seen_smiles: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        _check(REQUIRED_CANDIDATE_FIELDS.issubset(reader.fieldnames or []),
               "M5.0 candidate CSV lacks required columns")
        for raw in reader:
            cid, smiles = raw["candidate_id"], raw["canonical_isomeric_smiles"]
            _check(bool(cid) and bool(smiles), "Empty candidate ID or SMILES")
            _check(cid not in seen_ids and smiles not in seen_smiles,
                   "Duplicate M5.0 candidate identity or SMILES")
            seen_ids.add(cid)
            seen_smiles.add(smiles)
            expected_id = "BRICS1-" + hashlib.sha256(smiles.encode()).hexdigest()[:24]
            _check(cid == expected_id, "Candidate ID does not match hashed SMILES")
            mol = Chem.MolFromSmiles(smiles)
            _check(mol is not None and brics.canon(mol) == smiles,
                   "Candidate SMILES are noncanonical or invalid")
            _check(raw["passes_exact_novelty"] == "1" and raw["model_scored"] == "0",
                   "Input contains non-novel or previously scored candidates")
            generation_round = int(raw["generation_round"])
            _check(0 <= generation_round < config["rounds"], "Generation round invalid")
            sim = _float(raw["max_tanimoto_to_fit"], name="nearest-FIT similarity")
            _check(0 <= sim <= 1, "Tanimoto similarity outside [0,1]")
            _check(int(raw["unassigned_stereocenters"]) >= 0,
                   "Invalid unresolved stereocenter count")
            for name in ("mw", "clogp", "tpsa", "hbd", "hba", "rotatable", "heavy_atoms"):
                _float(raw[name], name=name)
            rows.append(dict(raw))
    _check(len(rows) == expected, "M5.0 candidate count differs from report")
    return rows


def fingerprint_matrix(rows: list[dict]) -> np.ndarray:
    """Exact chirality-aware 2048-bit Morgan representation used for M4 RF."""
    _check(bool(rows), "Expected nonempty molecular library")
    maker = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True,
    )
    features = np.empty((len(rows), 2048), dtype=np.uint8)
    for i, row in enumerate(rows):
        mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
        _check(mol is not None, "Invalid molecule for Morgan fingerprints")
        DataStructs.ConvertToNumpyArray(maker.GetFingerprint(mol), features[i])
    return features


def inference_graph(row: dict):
    """Build M3-schema PyG chemistry graph without ANY target or dummy labels.

    Uses the original atom/bond feature encoders so generated molecules are
    featurized identically to M4, but no MoleculeRecord/y/y_mask is constructed.
    """
    import torch
    from torch_geometric.data import Data
    from dual_target.features import molecular_graph as mg

    mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot create inference graph from invalid SMILES")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = torch.tensor([mg._atom_features(a) for a in mol.GetAtoms()], dtype=torch.long)
    ends: list[list[int]] = []
    bond_features: list[list[int]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = mg._bond_features(bond)
        ends.extend(([i, j], [j, i]))
        bond_features.extend((feat, feat))
    edge_index = (torch.tensor(ends, dtype=torch.long).t().contiguous()
                  if ends else torch.empty((2, 0), dtype=torch.long))
    edge_attr = (torch.tensor(bond_features, dtype=torch.long)
                 if bond_features else torch.empty((0, len(mg.BOND_FEATURE_NAMES)), dtype=torch.long))
    return Data(
        x=x, edge_index=edge_index, edge_attr=edge_attr,
        num_nodes=mol.GetNumAtoms(), structure_id=row["candidate_id"],
        smiles=row["canonical_isomeric_smiles"],
        graph_schema_version=mg.GRAPH_SCHEMA_VERSION,
    )


def predict_inference(rows: list[dict], forests: dict, model, *, device: str
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply M4 forest/GINE exactly; do not train or access labels."""
    import torch
    from torch_geometric.loader import DataLoader

    features = fingerprint_matrix(rows)
    rf_pred = np.empty((len(rows), 2), dtype=float)
    rf_sd = np.empty_like(rf_pred)
    for j, target in enumerate(cal.TARGETS):
        estimator = forests[target]
        rf_pred[:, j] = estimator.predict(features)
        tree_preds = np.stack([tree.predict(features) for tree in estimator.estimators_])
        rf_sd[:, j] = np.std(tree_preds, axis=0, ddof=0)
    graphs = [inference_graph(row) for row in rows]
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in DataLoader(graphs, batch_size=64, shuffle=False, num_workers=0):
            yhat = model(batch.to(device)).detach().cpu().numpy()
            _check(yhat.ndim == 2 and yhat.shape[1] == 2 and np.isfinite(yhat).all(),
                   "Invalid GINE inference predictions")
            predictions.append(yhat)
    gine_pred = np.concatenate(predictions, axis=0)
    _check(gine_pred.shape == rf_pred.shape and np.isfinite(rf_pred).all()
           and np.isfinite(rf_sd).all() and np.isfinite(gine_pred).all()
           and (rf_sd >= 0).all(), "Invalid model prediction arrays")
    return rf_pred, gine_pred, rf_sd


def similarity_band(value: float) -> str:
    """Descriptive bands, not a validated classifier or AD coverage rule."""
    if not 0 <= value <= 1:
        raise ValueError("Invalid similarity")
    if value >= 0.8:
        return "high_similarity_to_fit"
    if value >= 0.6:
        return "moderate_similarity_to_fit"
    return "low_similarity_to_fit"


def chemistry_review_flags(smiles: str) -> list[str]:
    """Flag simple substructures for human review (not toxicity prediction)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid screening candidate SMILES")
    return [name for name, pattern in _PATTERNS.items() if mol.HasSubstructMatch(pattern)]


def score_rows(rows: list[dict], rf_pred: np.ndarray, gine_pred: np.ndarray,
               spread: np.ndarray, calibrators: dict, *, cutoff: float) -> list[dict]:
    """Apply frozen M4.8 PAT and M4.9 cutoff; output no experimental labels."""
    if not math.isfinite(cutoff):
        raise ValueError("Frozen cutoff must be finite")
    if not rows or rf_pred.shape != (len(rows), 2) or gine_pred.shape != rf_pred.shape or (
        spread.shape != rf_pred.shape
    ) or not (np.isfinite(rf_pred).all() and np.isfinite(gine_pred).all()
               and np.isfinite(spread).all() and (spread >= 0).all()):
        raise ValueError("Unaligned/invalid inference predictions")
    ensemble = cal.RF_WEIGHT * rf_pred + cal.GINE_WEIGHT * gine_pred
    lower = np.empty_like(ensemble)
    interval_low = np.empty_like(ensemble)
    interval_high = np.empty_like(ensemble)
    for j, target in enumerate(cal.TARGETS):
        params = calibrators[target]
        lower[:, j], interval_low[:, j], interval_high[:, j], _ = cal.calibrated_scores(
            ensemble[:, j], spread[:, j],
            float(params["lower_bound_normalized_quantile"]),
            float(params["two_sided_half_width"]),
        )
    scored: list[dict] = []
    for i, original in enumerate(rows):
        row = dict(original)
        row["model_scored"] = 1
        for j, target in enumerate(cal.TARGETS):
            row.update({
                f"{target}_rf_pred": float(rf_pred[i, j]),
                f"{target}_gine_pred": float(gine_pred[i, j]),
                f"{target}_ensemble_pred": float(ensemble[i, j]),
                f"{target}_rf_tree_sd": float(spread[i, j]),
                f"{target}_lower_bound": float(lower[i, j]),
                f"{target}_interval_90_lo": float(interval_low[i, j]),
                f"{target}_interval_90_hi": float(interval_high[i, j]),
            })
        row["deterministic_utility"] = float(min(ensemble[i]) - cal.ACTIVITY_THRESHOLD)
        row["pat_symmetric_lower_bound_utility"] = float(min(lower[i]) - cal.ACTIVITY_THRESHOLD)
        row["pat_flag_frozen_cutoff"] = int(row["pat_symmetric_lower_bound_utility"] >= cutoff)
        row["similarity_band_descriptive"] = similarity_band(
            float(row["max_tanimoto_to_fit"]),
        )
        alerts = chemistry_review_flags(row["canonical_isomeric_smiles"])
        row["chemical_review_flags"] = ";".join(alerts)
        row["chemical_review_flag_count"] = len(alerts)
        row["stereochemistry_review_needed"] = int(int(row["unassigned_stereocenters"]) > 0)
        row["predicted_activity_is_experimental"] = 0
        scored.append(row)
    scored.sort(key=lambda r: (-r["pat_symmetric_lower_bound_utility"], r["candidate_id"]))
    for position, row in enumerate(scored, start=1):
        row["pat_rank"] = position
    return scored


def summarize(scored: list[dict]) -> dict:
    _check(bool(scored), "Cannot summarize empty scored library")
    def stats(key: str) -> dict:
        values = np.array([r[key] for r in scored], dtype=float)
        return {"min": float(np.min(values)), "median": float(np.median(values)),
                "max": float(np.max(values))}
    flags = Counter(
        name for r in scored for name in r["chemical_review_flags"].split(";") if name
    )
    return {
        "scored": len(scored),
        "flagged_at_frozen_cutoff": sum(r["pat_flag_frozen_cutoff"] for r in scored),
        "stereochemistry_review_needed": sum(r["stereochemistry_review_needed"] for r in scored),
        "any_chemical_review_flags": sum(bool(r["chemical_review_flags"]) for r in scored),
        "chemical_review_flag_types": dict(sorted(flags.items())),
        "similarity_bands": dict(sorted(Counter(
            r["similarity_band_descriptive"] for r in scored
        ).items())),
        "egfr_ensemble_pIC50": stats("egfr_ensemble_pred"),
        "her2_ensemble_pIC50": stats("her2_ensemble_pred"),
        "pat_utility": stats("pat_symmetric_lower_bound_utility"),
        "max_tanimoto_to_fit": stats("max_tanimoto_to_fit"),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    _check(bool(rows), "Cannot write empty screening result")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
    p.add_argument("--m5-report", type=Path,
                   default=base / "M5_0_similarity_080_BRICS_candidates.json")
    p.add_argument("--candidates", type=Path,
                   default=base / "M5_0_similarity_080_BRICS_candidates_candidates.csv")
    p.add_argument("--out-prefix", type=Path,
                   default=base / "M5_1_similarity_080_BRICS_screened")
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--preflight", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    paths = output_paths(args.out_prefix)
    if any(p.exists() for p in paths.values()):
        raise FileExistsError("M5.1 output exists; refusing to overwrite")

    refit_receipt, model_paths = cal.verify_refit(
        manifest=args.manifest, cv=args.fit_cv, freeze=args.freeze,
        selection=args.selection, dataset=args.dataset, refit=args.refit,
        model_dir=args.model_dir,
    )
    calibration = cal.read_object(args.calibration)
    calibrators = pat.validate_calibration(
        calibration, dataset=args.dataset, manifest=args.manifest, cv=args.fit_cv,
        freeze=args.freeze, selection=args.selection, refit=args.refit,
        models=model_paths,
    )
    threshold = cal.read_object(args.threshold)
    cutoff = dev.validate_threshold_receipt(
        threshold, dataset=args.dataset, manifest=args.manifest,
        cv=args.fit_cv, freeze=args.freeze, selection=args.selection,
        refit=args.refit, calibration=args.calibration,
        models=model_paths, calibrators=calibrators,
    )
    receipt_paths = {
        "freeze": args.freeze, "selection": args.selection,
        "refit": args.refit, "calibration": args.calibration,
        "threshold": args.threshold, "validation": args.validation,
    }
    computed_m4 = m4screen.audit_receipts(receipt_paths, model_dir=args.model_dir)
    frozen_m4 = cal.read_object(args.screening_freeze)
    _check(frozen_m4.get("status") == "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN"
           and frozen_m4.get("report_sha256") == computed_m4["report_sha256"]
           and frozen_m4.get("model_sha256") == computed_m4["model_sha256"]
           and frozen_m4.get("source_dataset_sha256") == rf.EXPECTED_DATASET
           and frozen_m4.get("similarity_manifest_sha256") == rf.EXPECTED_MANIFEST
           and frozen_m4.get("external_confirmation_obtained") is False,
           "M4.11 screening freeze differs from audited unchanged pipeline")
    _check(math.isclose(float(frozen_m4["utility_cutoff"]), cutoff, abs_tol=1e-12,
                        rel_tol=0), "Frozen screening cutoff mismatch")

    m5_report = cal.read_object(args.m5_report)
    candidates = validate_candidates(m5_report, args.candidates, args.screening_freeze)
    if args.preflight:
        print(json.dumps({
            "status": "M5_1_PREFLIGHT_PASSED",
            "candidates": len(candidates),
            "source_candidate_csv_sha256": rf.sha256_file(args.candidates),
            "screening_freeze_sha256": rf.sha256_file(args.screening_freeze),
            "model_sha256": {k: rf.sha256_file(v) for k, v in model_paths.items()},
            "frozen_cutoff": cutoff,
            "potency_labels_parsed": False,
            "model_predictions_calculated": False,
        }, indent=2, sort_keys=True))
        return 0

    forests, gine = cal.load_predictive_models(model_paths, refit_receipt,
                                                device=args.device)
    rf_pred, gine_pred, spread = predict_inference(candidates, forests, gine,
                                                   device=args.device)
    scored = score_rows(candidates, rf_pred, gine_pred, spread,
                        calibrators, cutoff=cutoff)
    report = {
        "status": "M5_1_BRICS_INFERENCE_ONLY_SCREEN_COMPLETE",
        "policy": POLICY,
        "candidate_generator": "BRICS_not_VAE",
        "candidate_count": len(candidates),
        "model": "M4.11_RF90_GINE10_unchanged",
        "ensemble_weights": {"rf": cal.RF_WEIGHT, "gine": cal.GINE_WEIGHT},
        "frozen_pat_utility_cutoff": cutoff,
        "utility_formula": frozen_m4["pat_scoring_rule"],
        "structural_review_rules": REVIEW_SMARTS,
        "similarity_bands_descriptive_only": {"high": ">=0.8", "moderate": "[0.6,0.8)",
                                              "low": "<0.6"},
        "summary": summarize(scored),
        "non_fit_potency_parsed": False,
        "any_experimental_potency_parsed": False,
        "any_model_training_recalibration_or_threshold_selection": False,
        "top_ranked_candidate_id": scored[0]["candidate_id"],
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": rf.EXPECTED_FOLDS,
            "m4_screening_freeze_sha256": rf.sha256_file(args.screening_freeze),
            "m4_calibration_sha256": rf.sha256_file(args.calibration),
            "m4_threshold_sha256": rf.sha256_file(args.threshold),
            "m5_generation_report_sha256": rf.sha256_file(args.m5_report),
            "m5_candidate_csv_sha256": rf.sha256_file(args.candidates),
            "model_sha256": {k: rf.sha256_file(v) for k, v in model_paths.items()},
            "rdkit_version": rdBase.rdkitVersion,
        },
        "limitations": [
            "Generated molecules have no measured EGFR/HER2 potency; predictions are hypotheses.",
            "M4 EGFR nominal 90% intervals covered only 84.6% in exploratory validation.",
            "Conformal lower bounds/intervals have no guaranteed coverage on generated structures.",
            "RF tree spread is a heuristic proxy, not certified predictive uncertainty.",
            "M4 PAT did not improve Precision@10/20/40 or group diversity@20 in validation.",
            "M5.0 novelty means absent from the 10,866 curated molecules, not globally novel.",
            "Similarity bands and SMARTS flags are descriptive, not AD/toxicity verdicts.",
            "High predicted utility does not establish synthesizability, binding or efficacy.",
            "Ranking is NOT a chemically diverse top-20 selection; do that separately.",
        ],
    }
    write_csv(paths["scored"], scored)
    report["scored_csv_sha256"] = rf.sha256_file(paths["scored"])
    report["outputs"] = {k: str(v) for k, v in paths.items()}
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "summary": report["summary"],
        "top_ranked_candidate_id": report["top_ranked_candidate_id"],
        "outputs": report["outputs"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
