"""M4.9: choose a dual-activity decision cutoff on THRESHOLD-role labels only.

The frozen M4.8 calibration quantiles are reused without modification. The
PAT-inspired utility ranks candidates regardless of the binary cutoff; this
step only chooses a separate decision cutoff by paired-label F1. Never read
validation, retrospective-test, fit, or calibration potency in this stage.

Use ``python -m scripts.select_similarity_pat_threshold --help``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from scripts import calibrate_similarity_utility as cal
from scripts import run_similarity_rf_cv as rf

THRESHOLD_N = 1737
THRESHOLD_LABEL_N = {"egfr": 1448, "her2": 508}
THRESHOLD_PAIRED_N = 219
TOP_K = (10, 20, 40)  # Declared in the original HW11 PAT protocol.


def output_paths(prefix: Path) -> dict[str, Path]:
    return {
        "json": prefix.with_suffix(".json"),
        "predictions": prefix.with_name(prefix.name + "_threshold_predictions.csv"),
        "ranking": prefix.with_name(prefix.name + "_ranking_at_k.csv"),
    }


def validate_calibration(calibration: dict, *, dataset: Path, manifest: Path,
                         cv: Path, freeze: Path, selection: Path, refit: Path,
                         models: dict[str, Path]) -> dict[str, dict]:
    """Verify the frozen calibration receipt without reading calibration labels."""
    if (
        calibration.get("status") != "M4_8_ENSEMBLE_CALIBRATED_PAT_SCORE_DEFINED_NOT_VALIDATED"
        or calibration.get("used_potency_roles") != ["calibration"]
        or calibration.get("calibration_molecules") != cal.CALIBRATION_N
        or calibration.get("no_threshold_selected") is not True
        or calibration.get("no_validation_or_test_potency_access") is not True
    ):
        raise ValueError("M4.8 receipt does not certify calibration-only processing")
    weights = calibration.get("weights", {})
    if not (
        math.isclose(float(weights.get("rf", -1)), cal.RF_WEIGHT, abs_tol=1e-10)
        and math.isclose(float(weights.get("gine", -1)), cal.GINE_WEIGHT, abs_tol=1e-10)
    ):
        raise ValueError("M4.8 weights differ from selected model")
    expect = {
        "dataset_sha256": rf.sha256_file(dataset),
        "manifest_sha256": rf.sha256_file(manifest),
        "fit_cv_manifest_sha256": rf.sha256_file(cv),
        "freeze_sha256": rf.sha256_file(freeze),
        "selection_sha256": rf.sha256_file(selection),
        "refit_sha256": rf.sha256_file(refit),
        "model_sha256": {key: rf.sha256_file(path) for key, path in models.items()},
    }
    if any(calibration.get("provenance", {}).get(key) != val
           for key, val in expect.items()):
        raise ValueError("M4.8 calibration provenance changed since the refit")
    if expect["dataset_sha256"] != rf.EXPECTED_DATASET or (
        expect["manifest_sha256"] != rf.EXPECTED_MANIFEST
        or expect["fit_cv_manifest_sha256"] != rf.EXPECTED_FOLDS
    ):
        raise ValueError("Dataset or frozen partition changed")
    if calibration.get("marginal_one_sided_nominal") != 0.95 or (
        calibration.get("marginal_two_sided_nominal") != 0.90
    ):
        raise ValueError("M4.8 marginal calibration specifications changed")
    per_target = calibration.get("per_target", {})
    if set(per_target) != set(cal.TARGETS):
        raise ValueError("Missing M4.8 target calibrator")
    for target in cal.TARGETS:
        result = per_target[target]
        if (
            result.get("n") != cal.CALIBRATION_LABEL_N[target]
            or result.get("lower_bound_alpha") != cal.ONE_SIDED_ALPHA
            or result.get("two_sided_alpha") != cal.TWO_SIDED_ALPHA
            or result.get("rf_tree_spread_floor") != cal.SPREAD_FLOOR
        ):
            raise ValueError(f"M4.8 {target} calibrator configuration differs")
        for key in ("lower_bound_normalized_quantile", "two_sided_half_width"):
            value = result.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid M4.8 {target} {key}")
    return per_target


def load_threshold_records(dataset: Path, metadata: dict[str, dict]) -> tuple[cal.CalibrationRecord, ...]:
    """Read pIC50 ONLY for threshold-role molecules, never other roles."""
    rf.require_sha(dataset, rf.EXPECTED_DATASET, "M4 curated source")
    seen: set[str] = set()
    selected: list[cal.CalibrationRecord] = []
    with dataset.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
            "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("M4 source schema differs")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in seen or sid not in metadata:
                raise ValueError(f"Duplicate or unknown molecule: {sid}")
            seen.add(sid)
            info = metadata[sid]
            if (
                row["scaffold_group_id"] != info["scaffold"]
                or row["egfr_mask"] != str(info["egfr_mask"])
                or row["her2_mask"] != str(info["her2_mask"])
            ):
                raise ValueError(f"M4 source molecule masks/scaffold changed: {sid}")
            if info["role"] != "threshold":
                continue  # IMPORTANT: do not parse reserved/fit/calibration labels.
            if not row["canonical_isomeric_smiles"]:
                raise ValueError(f"Missing threshold SMILES: {sid}")
            selected.append(cal.CalibrationRecord(
                sid=sid, smiles=row["canonical_isomeric_smiles"],
                scaffold=info["scaffold"], group=info["group"],
                egfr=cal.parse_calibration_label(
                    row["egfr_pic50"], info["egfr_mask"], sid=sid, target="egfr"),
                her2=cal.parse_calibration_label(
                    row["her2_pic50"], info["her2_mask"], sid=sid, target="her2"),
            ))
    if seen != set(metadata) or len(selected) != THRESHOLD_N:
        raise ValueError("Threshold source or role coverage differs from frozen M4")
    selected.sort(key=lambda record: record.sid)
    counts = {t: sum(getattr(row, t) is not None for row in selected)
              for t in cal.TARGETS}
    paired = sum(row.egfr is not None and row.her2 is not None for row in selected)
    if counts != THRESHOLD_LABEL_N or paired != THRESHOLD_PAIRED_N:
        raise ValueError("Threshold labels differ from frozen availability audit")
    return tuple(selected)


def score_threshold_records(records: tuple[cal.CalibrationRecord, ...],
                            rf_predictions: np.ndarray, gine_predictions: np.ndarray,
                            tree_spread: np.ndarray, calibrators: dict) -> list[dict]:
    """Apply M4.8 calibrators as-is; never recalibrate or refit on threshold."""
    n = len(records)
    if n == 0 or any(array.shape != (n, 2)
                     for array in (rf_predictions, gine_predictions, tree_spread)):
        raise ValueError("Expected aligned nonempty [N, 2] M4.7 predictions")
    if not (np.isfinite(rf_predictions).all() and np.isfinite(gine_predictions).all()
            and np.isfinite(tree_spread).all() and np.all(tree_spread >= 0)):
        raise ValueError("Nonfinite model predictions or invalid RF tree spread")
    if len({row.sid for row in records}) != n:
        raise ValueError("Repeated molecule IDs")
    prediction = cal.RF_WEIGHT * rf_predictions + cal.GINE_WEIGHT * gine_predictions
    lower = np.empty_like(prediction)
    for i, target in enumerate(cal.TARGETS):
        params = calibrators[target]
        lower[:, i], _, _, _ = cal.calibrated_scores(
            prediction[:, i], tree_spread[:, i],
            float(params["lower_bound_normalized_quantile"]),
            float(params["two_sided_half_width"]),
        )
    rows = []
    for i, record in enumerate(records):
        paired = record.egfr is not None and record.her2 is not None
        out = {
            "m18c_structure_id": record.sid,
            "similarity_group_id": record.group,
            "original_scaffold_group_id": record.scaffold,
            "egfr_mask": int(record.egfr is not None),
            "her2_mask": int(record.her2 is not None),
            "egfr_pic50": record.egfr if record.egfr is not None else "",
            "her2_pic50": record.her2 if record.her2 is not None else "",
            "egfr_ensemble_pred": float(prediction[i, 0]),
            "her2_ensemble_pred": float(prediction[i, 1]),
            "egfr_lower_bound": float(lower[i, 0]),
            "her2_lower_bound": float(lower[i, 1]),
            "deterministic_utility": float(min(prediction[i]) - cal.ACTIVITY_THRESHOLD),
            "pat_symmetric_lower_bound_utility": float(min(lower[i]) - cal.ACTIVITY_THRESHOLD),
            "paired_observed_dual_active": (
                int(record.egfr > 6.0 and record.her2 > 6.0) if paired else ""
            ),
        }
        rows.append(out)
    return rows


def confusion_at_cutoff(scores: np.ndarray, labels: np.ndarray, cutoff: float) -> dict:
    """Binary decision is `utility >= cutoff` (distinct from ranked top-K)."""
    if scores.ndim != 1 or labels.ndim != 1 or len(scores) != len(labels) or (
        len(scores) == 0 or not np.isfinite(scores).all() or not np.isfinite(cutoff)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected aligned finite scores and binary labels")
    positive = scores >= cutoff
    tp = int(np.count_nonzero(positive & (labels == 1)))
    fp = int(np.count_nonzero(positive & (labels == 0)))
    fn = int(np.count_nonzero(~positive & (labels == 1)))
    tn = int(np.count_nonzero(~positive & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "predicted_positive": tp + fp}


def select_f1_cutoff(scores: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    """Choose higher cutoff on tied F1; only paired threshold labels qualify."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    if scores.ndim != 1 or labels.ndim != 1 or len(scores) != len(labels) or (
        len(scores) < 2 or not np.isfinite(scores).all()
        or not np.isin(labels, (0, 1)).all()
        or len(set(labels.tolist())) != 2
    ):
        raise ValueError("Threshold selection requires both paired classes")
    best = None
    for cutoff in np.unique(scores):
        metric = confusion_at_cutoff(scores, labels, float(cutoff))
        key = (metric["f1"], float(cutoff))
        if best is None or key > best[0]:
            best = (key, metric)
    assert best is not None
    return float(best[0][1]), best[1]


def ranking_at_k(rows: list[dict]) -> list[dict]:
    """Diagnostic ranking on experimentally paired threshold records only."""
    paired = [row for row in rows if row["paired_observed_dual_active"] != ""]
    if len(paired) != THRESHOLD_PAIRED_N:
        raise ValueError("Paired threshold count differs from frozen mask audit")
    positives = sum(row["paired_observed_dual_active"] for row in paired)
    if positives == 0 or positives == len(paired):
        raise ValueError("Threshold paired labels require both activity classes")
    result = []
    for method, score_key in (
        ("deterministic", "deterministic_utility"),
        ("calibrated_PAT", "pat_symmetric_lower_bound_utility"),
    ):
        ranked = sorted(paired, key=lambda row: (-row[score_key], row["m18c_structure_id"]))
        for k in TOP_K:
            sample = ranked[:k]
            tp = sum(row["paired_observed_dual_active"] for row in sample)
            result.append({
                "ranking": method, "k": k, "paired_n": len(paired),
                "positives": positives, "precision_at_k": tp / k,
                "recall_at_k": tp / positives,
                "enrichment_over_prevalence": (tp / k) / (positives / len(paired)),
                "unique_similarity_groups_at_k": len({r["similarity_group_id"] for r in sample}),
                "unique_scaffolds_at_k": len({r["original_scaffold_group_id"] for r in sample}),
            })
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot save empty result CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--fit-cv", type=Path, required=True)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--refit", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    p.add_argument("--out-prefix", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--preflight", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    paths = output_paths(args.out_prefix)
    if any(path.exists() for path in paths.values()):
        p.error("M4.9 outputs already exist; refuse to overwrite")
    receipt, model_paths = cal.verify_refit(
        manifest=args.manifest, cv=args.fit_cv, freeze=args.freeze,
        selection=args.selection, dataset=args.dataset, refit=args.refit,
        model_dir=args.model_dir,
    )
    calibration = cal.read_object(args.calibration)
    calibrators = validate_calibration(
        calibration, dataset=args.dataset, manifest=args.manifest, cv=args.fit_cv,
        freeze=args.freeze, selection=args.selection, refit=args.refit,
        models=model_paths,
    )
    metadata = rf.load_frozen_metadata(args.manifest, args.fit_cv, args.freeze)
    if args.preflight:
        print(json.dumps({
            "status": "PREFLIGHT_PASSED",
            "threshold_molecules_expected": THRESHOLD_N,
            "paired_labels_expected": THRESHOLD_PAIRED_N,
            "potency_labels_parsed": False,
            "model_sha256": {k: rf.sha256_file(v) for k, v in model_paths.items()},
            "calibration_sha256": rf.sha256_file(args.calibration),
            "ranking_score": "PAT symmetric min calibrated lower bounds - 6",
        }, indent=2, sort_keys=True))
        return 0
    records = load_threshold_records(args.dataset, metadata)
    forests, model = cal.load_predictive_models(model_paths, receipt, device=args.device)
    rf_pred, gine_pred, spreads = cal.predict_all(records, forests, model, device=args.device)
    rows = score_threshold_records(records, rf_pred, gine_pred, spreads, calibrators)
    paired = [row for row in rows if row["paired_observed_dual_active"] != ""]
    score = np.asarray([r["pat_symmetric_lower_bound_utility"] for r in paired])
    labels = np.asarray([r["paired_observed_dual_active"] for r in paired], dtype=int)
    cutoff, cutoff_metrics = select_f1_cutoff(score, labels)
    report = {
        "status": "M4_9_THRESHOLD_SELECTED_PAT_UTILITY_UNVALIDATED",
        "potency_roles_parsed": ["threshold"],
        "threshold_molecules": len(records),
        "paired_n": len(paired),
        "paired_positives": int(labels.sum()),
        "paired_prevalence": float(labels.mean()),
        "decision_rule": "PAT symmetric lower-bound utility >= selected_cutoff",
        "utility_score_frozen_by_M4_8": True,
        "objective": "maximize_paired_F1_on_threshold_role_tie_break_higher_cutoff",
        "selected_cutoff": cutoff,
        "selected_cutoff_metrics_development_only": cutoff_metrics,
        "zero_cutoff_metrics_development_only": confusion_at_cutoff(score, labels, 0.0),
        "paired_average_precision_threshold_role_diagnostic": float(average_precision_score(labels, score)),
        "ranking_at_k_development_only": ranking_at_k(rows),
        "weights": {"rf": cal.RF_WEIGHT, "gine": cal.GINE_WEIGHT},
        "one_sided_target_corrections": {t: float(calibrators[t]["lower_bound_normalized_quantile"])
                                         for t in cal.TARGETS},
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": rf.EXPECTED_FOLDS,
            "freeze_sha256": rf.sha256_file(args.freeze),
            "selection_sha256": rf.sha256_file(args.selection),
            "refit_sha256": rf.sha256_file(args.refit),
            "calibration_sha256": rf.sha256_file(args.calibration),
            "model_sha256": {k: rf.sha256_file(v) for k, v in model_paths.items()},
        },
        "scientific_limitations": [
            "Threshold F1 and ranking metrics are development-set estimates; not final validation.",
            "Paired EGFR/HER2 outcomes exist only for measured-on-both compounds.",
            "The selected binary cutoff does not change ranking order or calibration quantiles.",
            "One-sided conformal coverage is not guaranteed under chemical distribution shift.",
            "Retrospective M4 test uses previously inspected source molecules; no independent confirmation.",
        ],
        "output_files": {k: str(v) for k, v in paths.items()},
    }
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    write_csv(paths["predictions"], rows)
    write_csv(paths["ranking"], report["ranking_at_k_development_only"])
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True,
                                        allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "paired_n": report["paired_n"],
        "paired_positives": report["paired_positives"],
        "selected_cutoff": cutoff,
        "selected_cutoff_metrics_development_only": cutoff_metrics,
        "paired_average_precision_threshold_role_diagnostic": report[
            "paired_average_precision_threshold_role_diagnostic"],
        "output_files": report["output_files"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
