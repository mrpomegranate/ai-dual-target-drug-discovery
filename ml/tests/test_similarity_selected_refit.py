"""Synthetic evidence checks for M4.7; never reads reserved real labels."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import refit_similarity_ensemble as mod
from scripts import run_similarity_rf_cv as rf


def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(rf, "require_sha", lambda *args: None)
    paths = {name: tmp_path / f"{name}.json"
             for name in ("selection", "rf", "gine", "freeze", "manifest", "cv")}
    for path in paths.values():
        path.write_text("{}", encoding="utf-8")
    freeze_sha = rf.sha256_file(paths["freeze"])
    rf_report = {
        "status": "FIT_ONLY_REFERENCE_RF_OOF_COMPLETE",
        "configuration": {
            "n_estimators": 200, "max_features": "sqrt", "random_state": 714,
            "radius": 2, "fingerprint_bits": 2048, "include_chirality": True,
        },
        "non_fit_potency_parsed": False,
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "cv_sha256": rf.EXPECTED_FOLDS,
            "freeze_receipt_sha256": freeze_sha,
        },
    }
    gine_report = {
        "status": "FIT_ONLY_REFERENCE_GINE_OOF_COMPLETE",
        "non_fit_potency_parsed": False,
        "graph_inner_stop_key": "similarity_group_id",
        "configuration": {
            "architecture": "gine", "seed": 719,
            "max_epochs": 80, "patience": 12,
        },
        "fold_training": [
            {"fold": number, "selected_epoch": epoch}
            for number, epoch in enumerate(mod.EXPECTED_EPOCHS)
        ],
        "dataset_sha256": rf.EXPECTED_DATASET,
        "manifest_sha256": rf.EXPECTED_MANIFEST,
        "cv_sha256": rf.EXPECTED_FOLDS,
        "freeze_receipt_sha256": freeze_sha,
    }
    selection = {
        "status": "FIT_ONLY_ENSEMBLE_WEIGHT_SELECTED_FOR_REFIT",
        "selection_criterion": mod.EXPECTED_SELECTION,
        "potency_roles_parsed": ["fit"],
        "selected_rf_weight": 0.9,
        "selected_gine_weight": 0.09999999999999998,
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": rf.EXPECTED_FOLDS,
            "freeze_sha256": freeze_sha,
            "rf_json_sha256": rf.sha256_file(paths["rf"]),
            "gine_json_sha256": rf.sha256_file(paths["gine"]),
        },
    }
    return paths, selection, rf_report, gine_report


def checked(paths, selection, rf_report, gine_report):
    return mod.require_report_links(
        selection, rf_report, gine_report,
        selection_path=paths["selection"], rf_path=paths["rf"],
        gine_path=paths["gine"], freeze=paths["freeze"],
        manifest=paths["manifest"], cv=paths["cv"],
    )


def test_valid_refit_plan_selects_median_48(tmp_path, monkeypatch):
    parts = evidence(tmp_path, monkeypatch)
    w_rf, w_gine, epochs, config = checked(*parts)
    assert w_rf == 0.9
    assert w_gine == pytest.approx(0.1)
    assert epochs == 48
    assert config["architecture"] == "gine"


def test_rejects_weight_changed_after_selection(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    selection["selected_rf_weight"] = 0.75
    with pytest.raises(ValueError, match="weights"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_utility_optimized_as_potency_weight(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    selection["selection_criterion"] = "maximize_dual_AP"
    with pytest.raises(ValueError, match="objective"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_non_fit_selection_labels(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    selection["potency_roles_parsed"] = ["fit", "calibration"]
    with pytest.raises(ValueError, match="FIT"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_reference_json_changed(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    selection["provenance"]["rf_json_sha256"] = "wrong"
    with pytest.raises(ValueError, match="different frozen"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_non_similarity_inner_stopping(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    gine_report["graph_inner_stop_key"] = "original_scaffold_group_id"
    with pytest.raises(ValueError, match="similarity-group"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_new_epoch_decision(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    gine_report["fold_training"][0]["selected_epoch"] = 80
    with pytest.raises(ValueError, match="reviewed M4.5"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_missing_fold(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    gine_report["fold_training"].pop()
    with pytest.raises(ValueError, match="five unique"):
        checked(paths, selection, rf_report, gine_report)


def test_rejects_changed_forest_recipe(tmp_path, monkeypatch):
    paths, selection, rf_report, gine_report = evidence(tmp_path, monkeypatch)
    rf_report["configuration"]["max_features"] = 0.5
    with pytest.raises(ValueError, match="RF reference"):
        checked(paths, selection, rf_report, gine_report)


def test_output_paths_have_distinct_model_artifacts(tmp_path):
    paths = mod._output_paths(tmp_path / "refit_summary", tmp_path / "models")
    assert len({str(p) for p in paths.values()}) == 4
    assert paths["report"].name == "refit_summary.json"
    assert paths["rf_egfr"].suffix == ".joblib"
    assert paths["gine"].suffix == ".pt"


def test_forests_fit_only_measured_labels(monkeypatch):
    monkeypatch.setattr(rf, "N_FIT", 4)
    monkeypatch.setattr(rf, "FP_BITS", 4)
    monkeypatch.setattr(rf, "N_TREES", 5)
    records = (
        rf.FitRecord("m1", "C", "s1", "g1", 0, 7.0, 6.0),
        rf.FitRecord("m2", "CC", "s2", "g2", 1, 8.0, None),
        rf.FitRecord("m3", "CCC", "s3", "g3", 2, None, 7.0),
        rf.FitRecord("m4", "CCCC", "s4", "g4", 3, 6.0, 8.0),
    )
    matrix = np.asarray([[1, 1, 0, 0], [0, 1, 0, 1],
                         [0, 0, 1, 1], [1, 0, 1, 0]], dtype=np.uint8)
    fitted = mod.train_target_forests(records, matrix)
    assert fitted["egfr"][1] == 3
    assert fitted["her2"][1] == 3
    assert np.isfinite(fitted["egfr"][0].predict(matrix)).all()


def test_read_object_rejects_wrong_type(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(TypeError, match="Expected JSON object"):
        mod.read_object(p)
