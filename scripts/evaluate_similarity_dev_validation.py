"""M4.10: evaluate the frozen similarity-separated model on development validation.

One read-only exploratory evaluation. Model weights, model files, calibration
quantiles, and binary utility cutoff remain frozen from M4.6--M4.9. Parse
potency labels ONLY for M4 validation-role molecules, never retrospective test.

Run as ``python -m scripts.evaluate_similarity_dev_validation --help``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from scripts import calibrate_similarity_utility as cal
from scripts import run_similarity_rf_cv as rf
from scripts import select_similarity_pat_threshold as pat

VALIDATION_N = 1096
VALIDATION_LABEL_N = {"egfr": 871, "her2": 348}
VALIDATION_PAIRED_N = 123
TOP_K = (10, 20, 40)


def output_paths(prefix: Path) -> dict[str, Path]:
    return {
        "json": prefix.with_suffix(".json"),
        "predictions": prefix.with_name(prefix.name + "_validation_predictions.csv"),
        "ranking": prefix.with_name(prefix.name + "_ranking_at_k.csv"),
        "groups": prefix.with_name(prefix.name + "_similarity_group_metrics.csv"),
    }


def validate_threshold_receipt(
    receipt: dict, *, dataset: Path, manifest: Path, cv: Path, freeze: Path,
    selection: Path, refit: Path, calibration: Path, models: dict[str, Path],
    calibrators: dict[str, dict],
) -> float:
    """Require immutable M4.9 decision rule and all upstream provenance."""
    if (
        receipt.get("status") != "M4_9_THRESHOLD_SELECTED_PAT_UTILITY_UNVALIDATED"
        or receipt.get("potency_roles_parsed") != ["threshold"]
        or receipt.get("threshold_molecules") != pat.THRESHOLD_N
        or receipt.get("paired_n") != pat.THRESHOLD_PAIRED_N
        or receipt.get("utility_score_frozen_by_M4_8") is not True
        or receipt.get("decision_rule") != "PAT symmetric lower-bound utility >= selected_cutoff"
        or receipt.get("objective") != "maximize_paired_F1_on_threshold_role_tie_break_higher_cutoff"
    ):
        raise ValueError("Invalid M4.9 threshold-selection receipt")
    cutoff = receipt.get("selected_cutoff")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff):
        raise ValueError("Selected M4.9 cutoff must be finite")
    weights = receipt.get("weights", {})
    if not (
        math.isclose(float(weights.get("rf", -1)), cal.RF_WEIGHT, abs_tol=1e-10)
        and math.isclose(float(weights.get("gine", -1)), cal.GINE_WEIGHT, abs_tol=1e-10)
    ):
        raise ValueError("M4.9 weights differ from frozen selection")
    provenance = {
        "dataset_sha256": rf.sha256_file(dataset),
        "manifest_sha256": rf.sha256_file(manifest),
        "fit_cv_sha256": rf.sha256_file(cv),
        "freeze_sha256": rf.sha256_file(freeze),
        "selection_sha256": rf.sha256_file(selection),
        "refit_sha256": rf.sha256_file(refit),
        "calibration_sha256": rf.sha256_file(calibration),
        "model_sha256": {name: rf.sha256_file(path) for name, path in models.items()},
    }
    if any(receipt.get("provenance", {}).get(name) != value
           for name, value in provenance.items()):
        raise ValueError("M4.9 provenance differs from frozen model and calibration")
    recorded = receipt.get("one_sided_target_corrections", {})
    if set(recorded) != set(cal.TARGETS) or any(
        not math.isclose(
            float(recorded[target]),
            float(calibrators[target]["lower_bound_normalized_quantile"]),
            abs_tol=1e-10,
        )
        for target in cal.TARGETS
    ):
        raise ValueError("M4.9 corrections differ from M4.8 calibrators")
    return float(cutoff)


def load_validation_records(
    dataset: Path, metadata: dict[str, dict],
) -> tuple[cal.CalibrationRecord, ...]:
    """Read all IDs/masks, but parse pIC50 only when role == validation."""
    rf.require_sha(dataset, rf.EXPECTED_DATASET, "M4 curated source")
    seen: set[str] = set()
    selected: list[cal.CalibrationRecord] = []
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
            "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("M4 curated source schema differs")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in seen or sid not in metadata:
                raise ValueError(f"Repeated or unknown molecule {sid}")
            seen.add(sid)
            info = metadata[sid]
            if (
                row["scaffold_group_id"] != info["scaffold"]
                or row["egfr_mask"] != str(info["egfr_mask"])
                or row["her2_mask"] != str(info["her2_mask"])
            ):
                raise ValueError(f"M4 molecule masks or scaffold changed: {sid}")
            if info["role"] != "validation":
                continue  # DO NOT parse fit/calibration/threshold/test potency.
            if not row["canonical_isomeric_smiles"]:
                raise ValueError(f"No SMILES for validation molecule {sid}")
            selected.append(cal.CalibrationRecord(
                sid=sid, smiles=row["canonical_isomeric_smiles"],
                scaffold=info["scaffold"], group=info["group"],
                egfr=cal.parse_calibration_label(
                    row["egfr_pic50"], info["egfr_mask"], sid=sid, target="egfr"),
                her2=cal.parse_calibration_label(
                    row["her2_pic50"], info["her2_mask"], sid=sid, target="her2"),
            ))
    if seen != set(metadata) or len(selected) != VALIDATION_N:
        raise ValueError("Validation source or dataset coverage differs from M4 freeze")
    selected.sort(key=lambda row: row.sid)
    counts = {target: sum(getattr(row, target) is not None for row in selected)
              for target in cal.TARGETS}
    paired = sum(row.egfr is not None and row.her2 is not None for row in selected)
    if counts != VALIDATION_LABEL_N or paired != VALIDATION_PAIRED_N:
        raise ValueError("Validation label-availability counts differ from frozen audit")
    return tuple(selected)


def score_validation_records(
    records: tuple[cal.CalibrationRecord, ...], rf_pred: np.ndarray,
    gine_pred: np.ndarray, tree_sd: np.ndarray, calibrators: dict,
    *, cutoff: float,
) -> list[dict]:
    """Apply frozen ensemble, M4.8 calibrators, and M4.9 cutoff without fitting."""
    if not math.isfinite(cutoff):
        raise ValueError("Nonfinite frozen utility cutoff")
    rows = pat.score_threshold_records(records, rf_pred, gine_pred, tree_sd, calibrators)
    ensemble = cal.RF_WEIGHT * rf_pred + cal.GINE_WEIGHT * gine_pred
    for j, target in enumerate(cal.TARGETS):
        params = calibrators[target]
        lower, interval_lo, interval_hi, prediction = cal.calibrated_scores(
            ensemble[:, j], tree_sd[:, j],
            float(params["lower_bound_normalized_quantile"]),
            float(params["two_sided_half_width"]),
        )
        for i, row in enumerate(rows):
            if not math.isclose(float(row[f"{target}_lower_bound"]), float(lower[i]), abs_tol=1e-8):
                raise ValueError("PAT scorer and calibration scorer differ")
            row[f"{target}_interval_90_lo"] = float(interval_lo[i])
            row[f"{target}_interval_90_hi"] = float(interval_hi[i])
            row[f"{target}_rf_tree_sd"] = float(tree_sd[i, j])
            row[f"{target}_rf_pred"] = float(rf_pred[i, j])
            row[f"{target}_gine_pred"] = float(gine_pred[i, j])
            if not math.isclose(float(row[f"{target}_ensemble_pred"]), float(prediction[i]), abs_tol=1e-8):
                raise ValueError("Ensemble prediction mismatch")
    for row in rows:
        row["pat_flag_frozen_cutoff"] = int(row["pat_symmetric_lower_bound_utility"] >= cutoff)
    return rows


def target_metrics(rows: list[dict], target: str) -> dict:
    measured = [row for row in rows if row[f"{target}_mask"] == 1]
    if not measured:
        raise ValueError(f"No measured {target} validation labels")
    observed = np.array([float(row[f"{target}_pic50"]) for row in measured])
    pred = np.array([row[f"{target}_ensemble_pred"] for row in measured], dtype=float)
    lows = np.array([row[f"{target}_interval_90_lo"] for row in measured])
    highs = np.array([row[f"{target}_interval_90_hi"] for row in measured])
    lower = np.array([row[f"{target}_lower_bound"] for row in measured])
    groups: dict[str, list[float]] = defaultdict(list)
    for row, error in zip(measured, np.abs(observed - pred), strict=True):
        groups[row["similarity_group_id"]].append(float(error))
    rho = (float(spearmanr(observed, pred).statistic)
           if len(observed) > 1 and np.ptp(observed) and np.ptp(pred) else None)
    return {
        "n": len(measured),
        "mae": float(np.mean(np.abs(observed - pred))),
        "spearman": rho if rho is not None and math.isfinite(rho) else None,
        "group_macro_mae": float(np.mean([np.mean(x) for x in groups.values()])),
        "measured_similarity_groups": len(groups),
        "interval_90_empirical_coverage": float(np.mean((observed >= lows) & (observed <= highs))),
        "interval_90_mean_width": float(np.mean(highs - lows)),
        "one_sided_95_empirical_lower_coverage": float(np.mean(observed >= lower)),
    }


def rank_on_paired_validation(rows: list[dict]) -> tuple[dict, list[dict]]:
    paired = [row for row in rows if row["paired_observed_dual_active"] != ""]
    if len(paired) != VALIDATION_PAIRED_N:
        raise ValueError("Paired validation counts differ from frozen role")
    label = np.array([r["paired_observed_dual_active"] for r in paired], dtype=int)
    if not (0 < label.sum() < len(label)):
        raise ValueError("Need both measured dual-activity classes")
    utility = np.array([r["pat_symmetric_lower_bound_utility"] for r in paired])
    deterministic = np.array([r["deterministic_utility"] for r in paired])
    simultaneous_lower = np.mean([
        float(r["egfr_pic50"] >= r["egfr_lower_bound"]
              and r["her2_pic50"] >= r["her2_lower_bound"])
        for r in paired
    ])
    overall = {
        "n": len(paired), "positives": int(label.sum()),
        "prevalence": float(label.mean()),
        "pat_average_precision": float(average_precision_score(label, utility)),
        "deterministic_average_precision": float(average_precision_score(label, deterministic)),
        "paired_simultaneous_95_one_sided_lower_coverage": float(simultaneous_lower),
    }
    ranks = []
    for method, key in (("deterministic", "deterministic_utility"),
                        ("calibrated_PAT", "pat_symmetric_lower_bound_utility")):
        ordered = sorted(paired, key=lambda r: (-r[key], r["m18c_structure_id"]))
        for k in TOP_K:
            top = ordered[:k]
            hits = sum(r["paired_observed_dual_active"] for r in top)
            ranks.append({
                "ranking": method, "k": k, "paired_n": len(paired),
                "positives": int(label.sum()),
                "precision_at_k": hits / k,
                "recall_at_k": hits / int(label.sum()),
                "enrichment_over_prevalence": (hits / k) / float(label.mean()),
                "unique_similarity_groups_at_k": len({r["similarity_group_id"] for r in top}),
                "unique_scaffolds_at_k": len({r["original_scaffold_group_id"] for r in top}),
            })
    return overall, ranks


def similarity_group_metrics(rows: list[dict]) -> list[dict]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["similarity_group_id"]].append(r)
    result = []
    for group, subset in sorted(by_group.items()):
        record = {
            "similarity_group_id": group,
            "molecules": len(subset),
            "original_scaffolds": len({r["original_scaffold_group_id"] for r in subset}),
        }
        for target in cal.TARGETS:
            measured = [r for r in subset if r[f"{target}_mask"]]
            record[f"{target}_n"] = len(measured)
            record[f"{target}_mae"] = (
                float(np.mean([abs(r[f"{target}_pic50"] - r[f"{target}_ensemble_pred"])
                               for r in measured])) if measured else ""
            )
            record[f"{target}_coverage_90"] = (
                float(np.mean([
                    r[f"{target}_interval_90_lo"] <= r[f"{target}_pic50"]
                    <= r[f"{target}_interval_90_hi"] for r in measured
                ])) if measured else ""
            )
        result.append(record)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "manifest", "fit-cv", "freeze", "selection", "refit",
                "calibration", "threshold", "out-prefix"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--preflight", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    paths = output_paths(args.out_prefix)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("M4.10 outputs already exist; refuse overwrite")
    refit, models = cal.verify_refit(
        manifest=args.manifest, cv=args.fit_cv, freeze=args.freeze,
        selection=args.selection, dataset=args.dataset, refit=args.refit,
        model_dir=args.model_dir,
    )
    calibration = cal.read_object(args.calibration)
    calibrators = pat.validate_calibration(
        calibration, dataset=args.dataset, manifest=args.manifest, cv=args.fit_cv,
        freeze=args.freeze, selection=args.selection, refit=args.refit,
        models=models,
    )
    frozen_threshold = cal.read_object(args.threshold)
    cutoff = validate_threshold_receipt(
        frozen_threshold, dataset=args.dataset, manifest=args.manifest,
        cv=args.fit_cv, freeze=args.freeze, selection=args.selection,
        refit=args.refit, calibration=args.calibration, models=models,
        calibrators=calibrators,
    )
    metadata = rf.load_frozen_metadata(args.manifest, args.fit_cv, args.freeze)
    if args.preflight:
        print(json.dumps({
            "status": "PREFLIGHT_PASSED",
            "validation_molecules_expected": VALIDATION_N,
            "paired_labels_expected": VALIDATION_PAIRED_N,
            "potency_labels_parsed": False,
            "frozen_cutoff": cutoff,
            "model_sha256": {name: rf.sha256_file(path) for name, path in models.items()},
            "threshold_sha256": rf.sha256_file(args.threshold),
        }, sort_keys=True, indent=2))
        return 0
    records = load_validation_records(args.dataset, metadata)
    forests, model = cal.load_predictive_models(models, refit, device=args.device)
    rf_predictions, gine_predictions, spread = cal.predict_all(
        records, forests, model, device=args.device,
    )
    rows = score_validation_records(
        records, rf_predictions, gine_predictions, spread,
        calibrators, cutoff=cutoff,
    )
    scores = np.array([r["pat_symmetric_lower_bound_utility"] for r in rows
                       if r["paired_observed_dual_active"] != ""], dtype=float)
    labels = np.array([r["paired_observed_dual_active"] for r in rows
                       if r["paired_observed_dual_active"] != ""], dtype=int)
    cutoff_metrics = pat.confusion_at_cutoff(scores, labels, cutoff)
    pair_report, ranking = rank_on_paired_validation(rows)
    targets = {target: target_metrics(rows, target) for target in cal.TARGETS}
    groups = similarity_group_metrics(rows)
    output = {
        "status": "M4_10_EXPLORATORY_DEVELOPMENT_VALIDATION_COMPLETE",
        "not_independent_confirmation": True,
        "no_model_or_calibration_or_cutoff_updates": True,
        "potency_roles_parsed": ["validation"],
        "validation_molecules": len(records),
        "weights": {"rf": cal.RF_WEIGHT, "gine": cal.GINE_WEIGHT},
        "frozen_pat_utility_cutoff": cutoff,
        "per_target": targets,
        "paired_dual": {**pair_report, "frozen_cutoff_metrics": cutoff_metrics},
        "ranking_at_k": ranking,
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": rf.EXPECTED_FOLDS,
            "freeze_sha256": rf.sha256_file(args.freeze),
            "selection_sha256": rf.sha256_file(args.selection),
            "refit_sha256": rf.sha256_file(args.refit),
            "calibration_sha256": rf.sha256_file(args.calibration),
            "threshold_sha256": rf.sha256_file(args.threshold),
            "model_sha256": {name: rf.sha256_file(path) for name, path in models.items()},
        },
        "limitations": [
            "M4 validation is exploratory: source cohort has been previously inspected in M3.",
            "The M4 test is retrospective, not independent external confirmation.",
            "Calibrated interval and lower-bound coverage may degrade under chemical shift.",
            "Only molecules measured for both targets support paired activity metrics.",
            "RF tree spread is a heuristic uncertainty proxy, not a posterior probability.",
            "Model and utility settings must not change in response to these validation metrics.",
        ],
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    write_csv(paths["predictions"], rows)
    write_csv(paths["ranking"], ranking)
    write_csv(paths["groups"], groups)
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": output["status"],
        "per_target": targets,
        "paired_dual": output["paired_dual"],
        "frozen_pat_utility_cutoff": cutoff,
        "outputs": output["outputs"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
