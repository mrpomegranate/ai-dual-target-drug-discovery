"""Synthetic receipt-integrity tests, no curated data or GPU required."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import freeze_similarity_screening as mod


def fixture_receipts(tmp_path: Path) -> tuple[dict[str, Path], Path]:
    models = tmp_path / "models"
    models.mkdir()
    refit_models = {}
    for name in mod.MODEL_NAMES:
        path = models / f"synthetic_{name}.bin"
        path.write_bytes(name.encode())
        refit_models[name] = {"path": str(path), "sha256": mod.sha256_file(path)}
    data = {
        "freeze": {"status": mod.STATUSES["freeze"]},
        "selection": {"status": mod.STATUSES["selection"],
                      "selected_rf_weight": 0.9, "selected_gine_weight": 0.1},
        "refit": {"status": mod.STATUSES["refit"], "weights": mod.EXPECTED_WEIGHTS,
                  "model_files": refit_models},
        "calibration": {"status": mod.STATUSES["calibration"],
                        "weights": mod.EXPECTED_WEIGHTS,
                        "used_potency_roles": ["calibration"],
                        "scoring_rule": "synthetic-score", "provenance": {}},
        "threshold": {"status": mod.STATUSES["threshold"],
                      "weights": mod.EXPECTED_WEIGHTS,
                      "potency_roles_parsed": ["threshold"],
                      "selected_cutoff": -1.33, "provenance": {}},
        "validation": {"status": mod.STATUSES["validation"],
                       "weights": mod.EXPECTED_WEIGHTS,
                       "potency_roles_parsed": ["validation"],
                       "no_model_or_calibration_or_cutoff_updates": True,
                       "not_independent_confirmation": True,
                       "frozen_pat_utility_cutoff": -1.33,
                       "per_target": {
                           "egfr": {"n": 871, "mae": 0.8,
                                    "interval_90_empirical_coverage": 0.846,
                                    "one_sided_95_empirical_lower_coverage": 0.96},
                           "her2": {"n": 348, "mae": 0.5,
                                    "interval_90_empirical_coverage": 0.92,
                                    "one_sided_95_empirical_lower_coverage": 0.97},
                       },
                       "paired_dual": {"n": 123, "positives": 83,
                                       "deterministic_average_precision": 0.962,
                                       "pat_average_precision": 0.966,
                                       "frozen_cutoff_metrics": {"f1": 0.88}},
                       "provenance": {}},
    }
    for role in ("calibration", "threshold", "validation"):
        data[role]["provenance"].update({
            "dataset_sha256": mod.DATASET_SHA,
            "manifest_sha256": mod.MANIFEST_SHA,
            "freeze_sha256": "placeholder",
            "model_sha256": {k: v["sha256"] for k, v in refit_models.items()},
            "fit_cv_manifest_sha256" if role == "calibration" else "fit_cv_sha256": mod.CV_SHA,
        })
    paths = {name: tmp_path / f"{name}.json" for name in data}
    def write(role: str) -> None:
        paths[role].write_text(json.dumps(data[role]) + "\n", encoding="utf-8")
    for name in ("freeze", "selection", "refit"):
        write(name)
    data["calibration"]["provenance"].update({
        "freeze_sha256": mod.sha256_file(paths["freeze"]),
        "selection_sha256": mod.sha256_file(paths["selection"]),
        "refit_sha256": mod.sha256_file(paths["refit"]),
    })
    write("calibration")
    data["threshold"]["provenance"].update({
        "freeze_sha256": mod.sha256_file(paths["freeze"]),
        "calibration_sha256": mod.sha256_file(paths["calibration"]),
    })
    write("threshold")
    data["validation"]["provenance"].update({
        "freeze_sha256": mod.sha256_file(paths["freeze"]),
        "threshold_sha256": mod.sha256_file(paths["threshold"]),
    })
    write("validation")
    return paths, models


def test_accepts_consistent_receipts(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    report = mod.audit_receipts(paths, model_dir=models)
    assert report["status"] == "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN"
    assert any("EGFR" in warning for warning in report["warnings"])
    assert report["potency_labels_read_by_freeze_script"] is False


def test_rejects_modified_checkpoint(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    (models / "synthetic_gine.bin").write_bytes(b"modified")
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        mod.audit_receipts(paths, model_dir=models)


def test_rejects_changed_threshold(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    data = json.loads(paths["validation"].read_text())
    data["frozen_pat_utility_cutoff"] = 0.0
    paths["validation"].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="cutoff differs"):
        mod.audit_receipts(paths, model_dir=models)


def test_rejects_bad_calibration_link(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    data = json.loads(paths["calibration"].read_text())
    data["provenance"]["refit_sha256"] = "bad"
    paths["calibration"].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="refit_sha256 linkage"):
        mod.audit_receipts(paths, model_dir=models)


def test_rejects_non_validation_potency(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    data = json.loads(paths["validation"].read_text())
    data["potency_roles_parsed"] = ["validation", "test"]
    paths["validation"].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="validation-only"):
        mod.audit_receipts(paths, model_dir=models)


def test_rejects_changed_selected_weight(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    data = json.loads(paths["selection"].read_text())
    data["selected_rf_weight"] = 0.75
    paths["selection"].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unexpected selected_rf_weight"):
        mod.audit_receipts(paths, model_dir=models)


def test_rejects_wrong_root_type(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]")
    with pytest.raises(TypeError, match="Expected JSON object"):
        mod.read_json_object(path)


def test_cli_writes_once(tmp_path: Path) -> None:
    paths, models = fixture_receipts(tmp_path)
    out = tmp_path / "final.json"
    args = []
    for name in mod.STATUSES:
        args += [f"--{name}", str(paths[name])]
    args += ["--model-dir", str(models), "--out", str(out)]
    assert mod.main(args) == 0
    assert out.is_file()
    with pytest.raises(SystemExit):
        mod.main(args)
