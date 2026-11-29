"""M4.11: freeze completed M4 similarity-screening pipeline (read-only audit).

This script reads finalized experiment JSON receipts and checks local checkpoint
hashes. It never parses molecular potency rows or refits/calibrates models.
It does not establish external experimental validation or guaranteed coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

DATASET_SHA = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
MANIFEST_SHA = "ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327"
CV_SHA = "596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86"
MODEL_NAMES = ("rf_egfr", "rf_her2", "gine")
EXPECTED_WEIGHTS = {"rf": 0.9, "gine": 0.1}
STATUSES = {
    "freeze": "FROZEN_FOR_FIT_ONLY_DEVELOPMENT",
    "selection": "FIT_ONLY_ENSEMBLE_WEIGHT_SELECTED_FOR_REFIT",
    "refit": "FIT_ONLY_SELECTED_ENSEMBLE_REFIT_COMPLETE_NOT_CALIBRATED",
    "calibration": "M4_8_ENSEMBLE_CALIBRATED_PAT_SCORE_DEFINED_NOT_VALIDATED",
    "threshold": "M4_9_THRESHOLD_SELECTED_PAT_UTILITY_UNVALIDATED",
    "validation": "M4_10_EXPLORATORY_DEVELOPMENT_VALIDATION_COMPLETE",
}


def sha256_file(path: Path) -> str:
    """Hash an input file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_weights(report: dict[str, Any], role: str) -> None:
    weights = report.get("weights", {})
    for name, value in EXPECTED_WEIGHTS.items():
        observed = weights.get(name)
        _require(isinstance(observed, (int, float)) and
                 math.isclose(observed, value, abs_tol=1e-10, rel_tol=0),
                 f"{role}: unexpected {name} weight")


def _require_link(report: dict[str, Any], key: str, expected: str, role: str) -> None:
    _require(report.get("provenance", {}).get(key) == expected,
             f"{role}: {key} linkage is incorrect")


def audit_receipts(
    paths: dict[str, Path], *, model_dir: Path,
) -> dict[str, Any]:
    """Verify integrity of frozen receipts and checkpoints; no label CSV is read."""
    required = set(STATUSES)
    _require(set(paths) == required, f"Expected exactly {sorted(required)} receipts")
    reports = {name: read_json_object(path) for name, path in paths.items()}
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for role, status in STATUSES.items():
        _require(reports[role].get("status") == status,
                 f"{role}: unexpected status")

    for role in ("refit", "calibration", "threshold", "validation"):
        _check_weights(reports[role], role)
    selection = reports["selection"]
    for key, expected in (("selected_rf_weight", 0.9),
                          ("selected_gine_weight", 0.1)):
        observed = selection.get(key)
        _require(isinstance(observed, (int, float)) and
                 math.isclose(observed, expected, abs_tol=1e-10, rel_tol=0),
                 f"selection: unexpected {key}")
    _require(reports["calibration"].get("used_potency_roles") == ["calibration"],
             "Calibration must use calibration-only potency")
    _require(reports["threshold"].get("potency_roles_parsed") == ["threshold"],
             "Threshold must use threshold-only potency")
    valid = reports["validation"]
    _require(valid.get("potency_roles_parsed") == ["validation"],
             "Validation must use validation-only potency")
    _require(valid.get("no_model_or_calibration_or_cutoff_updates") is True,
             "Validation must not modify model/calibration/cutoff")
    _require(valid.get("not_independent_confirmation") is True,
             "Validation must be labeled exploratory")

    _require_link(reports["calibration"], "refit_sha256", hashes["refit"], "calibration")
    _require_link(reports["calibration"], "selection_sha256", hashes["selection"], "calibration")
    _require_link(reports["threshold"], "calibration_sha256", hashes["calibration"], "threshold")
    _require_link(valid, "threshold_sha256", hashes["threshold"], "validation")
    for role in ("calibration", "threshold", "validation"):
        _require_link(reports[role], "freeze_sha256", hashes["freeze"], role)
        _require_link(reports[role], "dataset_sha256", DATASET_SHA, role)
        _require_link(reports[role], "manifest_sha256", MANIFEST_SHA, role)
    for role, key in (("calibration", "fit_cv_manifest_sha256"),
                      ("threshold", "fit_cv_sha256"),
                      ("validation", "fit_cv_sha256")):
        _require_link(reports[role], key, CV_SHA, role)

    refit_models = reports["refit"].get("model_files", {})
    _require(set(refit_models) == set(MODEL_NAMES),
             "Refit checkpoint inventory is incomplete")
    actual_model_hashes: dict[str, str] = {}
    artifact_paths: dict[str, str] = {}
    for name in MODEL_NAMES:
        info = refit_models[name]
        # Use the reviewed basename, not untrusted path traversal in a receipt.
        basename = info["path"].replace("\\", "/").split("/")[-1]
        _require(basename and basename not in (".", ".."),
                 f"Invalid checkpoint basename for {name}")
        target = model_dir / basename
        _require(target.is_file(), f"Missing checkpoint: {target}")
        actual = sha256_file(target)
        _require(actual == info.get("sha256"), f"Refit checkpoint hash mismatch: {name}")
        actual_model_hashes[name] = actual
        artifact_paths[name] = str(target)
    for role in ("calibration", "threshold", "validation"):
        _require(reports[role].get("provenance", {}).get("model_sha256") == actual_model_hashes,
                 f"{role}: checkpoint provenance does not match")

    cutoff = reports["threshold"].get("selected_cutoff")
    _require(isinstance(cutoff, (int, float)) and math.isfinite(cutoff),
             "Missing finite utility cutoff")
    frozen_cutoff = valid.get("frozen_pat_utility_cutoff")
    _require(isinstance(frozen_cutoff, (int, float)) and
             math.isclose(cutoff, frozen_cutoff, rel_tol=0, abs_tol=1e-12),
             "Frozen validation cutoff differs from threshold selection")

    egfr = valid.get("per_target", {}).get("egfr", {})
    her2 = valid.get("per_target", {}).get("her2", {})
    paired = valid.get("paired_dual", {})
    _require((egfr.get("n"), her2.get("n"), paired.get("n")) == (871, 348, 123),
             "Unexpected validation label counts")
    for target, item in (("egfr", egfr), ("her2", her2)):
        for metric in ("mae", "interval_90_empirical_coverage",
                       "one_sided_95_empirical_lower_coverage"):
            value = item.get(metric)
            _require(isinstance(value, (float, int)) and math.isfinite(value),
                     f"Missing finite {target} {metric}")
        _require(0 <= item["interval_90_empirical_coverage"] <= 1,
                 f"Invalid {target} interval coverage")
        _require(0 <= item["one_sided_95_empirical_lower_coverage"] <= 1,
                 f"Invalid {target} lower-bound coverage")

    warnings = []
    for target, item in (("egfr", egfr), ("her2", her2)):
        if item["interval_90_empirical_coverage"] < 0.9:
            warnings.append(
                f"{target.upper()} nominal 90% interval undercovers on exploratory "
                "validation; do not claim guaranteed coverage"
            )
    warnings += [
        (
            "The same 10,866 source molecules were used in an earlier M3 analysis; "
            "M4 development validation and retrospective test are not pristine external confirmation."
        ),
        (
            "0.80 ECFP4/Tanimoto connected-component partitioning uses full-source unlabeled structures; "
            "the setting is partly transductive."
        ),
        "The M4 selected ensemble has only a tiny fit-only balanced-MAE advantage over RF alone.",
        "Never tune, refit or recalibrate based on these validation results.",
        (
            "Predicted potency and lower bounds do not establish in vitro efficacy, binding, "
            "synthesizability, or clinical activity."
        ),
    ]
    return {
        "status": "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN",
        "claim_level": "computational_screening_research_only",
        "model_selection": "fit_only_OOF_balanced_MAE",
        "source_dataset_sha256": DATASET_SHA,
        "similarity_manifest_sha256": MANIFEST_SHA,
        "fit_cv_manifest_sha256": CV_SHA,
        "similarity_cutoff": 0.8,
        "ensemble_weights": EXPECTED_WEIGHTS,
        "pat_scoring_rule": reports["calibration"]["scoring_rule"],
        "utility_cutoff": float(cutoff),
        "report_sha256": hashes,
        "model_sha256": actual_model_hashes,
        "model_files": artifact_paths,
        "validation_summary": {
            "egfr_n": egfr["n"],
            "egfr_mae": egfr["mae"],
            "egfr_interval_90_coverage": egfr["interval_90_empirical_coverage"],
            "her2_n": her2["n"],
            "her2_mae": her2["mae"],
            "her2_interval_90_coverage": her2["interval_90_empirical_coverage"],
            "paired_n": paired["n"],
            "paired_positives": paired["positives"],
            "deterministic_AP": paired["deterministic_average_precision"],
            "PAT_AP": paired["pat_average_precision"],
            "frozen_cutoff_f1": paired["frozen_cutoff_metrics"]["f1"],
        },
        "potency_labels_read_by_freeze_script": False,
        "new_model_training_or_calibration_performed": False,
        "external_confirmation_obtained": False,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("reports/milestones")
    parser.add_argument("--freeze", type=Path,
                        default=base / "M4_3_similarity_080_FROZEN.json")
    parser.add_argument("--selection", type=Path,
                        default=base / "M4_6_similarity_080_ensemble_selection.json")
    parser.add_argument("--refit", type=Path,
                        default=base / "M4_7_similarity_080_refit.json")
    parser.add_argument("--calibration", type=Path,
                        default=base / "M4_8_similarity_080_calibrated_utility.json")
    parser.add_argument("--threshold", type=Path,
                        default=base / "M4_9_similarity_080_PAT_threshold.json")
    parser.add_argument("--validation", type=Path,
                        default=base / "M4_10_similarity_080_dev_validation.json")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--out", type=Path,
                        default=base / "M4_11_similarity_080_SCREENING_FROZEN.json")
    args = parser.parse_args(argv)
    paths = {name: getattr(args, name) for name in STATUSES}
    report = audit_receipts(paths, model_dir=args.model_dir)
    if args.out.exists():
        parser.error(f"Refusing to overwrite existing freeze receipt: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
                        + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "validation_summary": report["validation_summary"],
        "warnings": report["warnings"],
        "saved": str(args.out),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
