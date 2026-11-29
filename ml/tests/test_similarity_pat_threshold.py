"""M4.9 tests: frozen PAT utility and threshold-only label boundary."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import calibrate_similarity_utility as cal
from scripts import select_similarity_pat_threshold as stage


def make_records(n: int = 8) -> tuple[cal.CalibrationRecord, ...]:
    return tuple(
        cal.CalibrationRecord(
            sid=f"sid{i}", smiles="CCO", scaffold=f"BM{i // 2}",
            group=f"SIM{i // 2}", egfr=6.5 + i / 10, her2=5.8 + i / 10,
        ) for i in range(n)
    )


def test_output_names_are_distinct(tmp_path: Path):
    output = stage.output_paths(tmp_path / "M4_9_similarity_080_threshold")
    assert len(set(output.values())) == 3
    assert all(str(path).startswith(str(tmp_path)) for path in output.values())


def test_threshold_loader_skips_all_other_potency_roles(tmp_path: Path):
    path = tmp_path / "molecules.csv"
    fields = ["m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
              "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50"]
    items = [
        ("fit1", "fit", "not-a-number", "not-a-number"),
        ("cal1", "calibration", "not-a-number", "not-a-number"),
        ("val1", "validation", "not-a-number", "not-a-number"),
        ("test1", "test", "not-a-number", "not-a-number"),
        ("threshold1", "threshold", "6.6", "7.1"),
    ]
    metadata = {}
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for sid, role, egfr, her2 in items:
            writer.writerow({"m18c_structure_id": sid, "canonical_isomeric_smiles": "CCO",
                             "scaffold_group_id": sid, "egfr_mask": "1", "her2_mask": "1",
                             "egfr_pic50": egfr, "her2_pic50": her2})
            metadata[sid] = {"role": role, "scaffold": sid, "group": f"SIM-{sid}",
                             "egfr_mask": 1, "her2_mask": 1}
    with (patch.object(stage.rf, "require_sha"),
          patch.object(stage, "THRESHOLD_N", 1),
          patch.object(stage, "THRESHOLD_LABEL_N", {"egfr": 1, "her2": 1}),
          patch.object(stage, "THRESHOLD_PAIRED_N", 1)):
        result = stage.load_threshold_records(path, metadata)
    assert len(result) == 1
    assert result[0].sid == "threshold1"
    assert result[0].egfr == pytest.approx(6.6)
    assert result[0].her2 == pytest.approx(7.1)


def test_loader_rejects_invalid_threshold_potency(tmp_path: Path):
    path = tmp_path / "molecules.csv"
    path.write_text(
        "m18c_structure_id,canonical_isomeric_smiles,scaffold_group_id,egfr_mask,her2_mask,egfr_pic50,her2_pic50\n"
        "sid1,CCO,BM1,1,0,not-a-number,\n", encoding="utf-8",
    )
    meta = {"sid1": {"role": "threshold", "scaffold": "BM1",
                     "group": "SIM1", "egfr_mask": 1, "her2_mask": 0}}
    with (patch.object(stage.rf, "require_sha"),
          patch.object(stage, "THRESHOLD_N", 1),
          pytest.raises(ValueError)):
        stage.load_threshold_records(path, meta)


def test_scoring_reuses_calibration_not_refit_or_recalibration():
    records = make_records(8)
    rf_prediction = np.column_stack((np.full(8, 7.0), np.full(8, 6.4)))
    gine_prediction = np.column_stack((np.full(8, 8.0), np.full(8, 7.4)))
    spread = np.full((8, 2), 0.2)
    calibrators = {
        "egfr": {"lower_bound_normalized_quantile": 1.4, "two_sided_half_width": 1.5},
        "her2": {"lower_bound_normalized_quantile": 1.3, "two_sided_half_width": 1.1},
    }
    with patch.object(cal, "calibrate_target", side_effect=AssertionError("recalibration forbidden")):
        scored = stage.score_threshold_records(records, rf_prediction, gine_prediction,
                                               spread, calibrators)
    assert len(scored) == 8
    # Ensemble EGFR 7.1 minus .28; HER2 6.5 minus .26.
    assert scored[0]["egfr_lower_bound"] == pytest.approx(6.82)
    assert scored[0]["her2_lower_bound"] == pytest.approx(6.24)
    assert scored[0]["pat_symmetric_lower_bound_utility"] == pytest.approx(0.24)
    assert scored[0]["deterministic_utility"] == pytest.approx(0.5)
    assert scored[0]["paired_observed_dual_active"] == 0
    assert scored[3]["paired_observed_dual_active"] == 1


def test_scoring_does_not_impute_missing_her2():
    records = list(make_records(2))
    records[0] = replace(records[0], her2=None)
    preds = np.full((2, 2), 7.0)
    spread = np.full((2, 2), 0.1)
    calibrators = {target: {"lower_bound_normalized_quantile": 1.0,
                            "two_sided_half_width": 0.2} for target in cal.TARGETS}
    result = stage.score_threshold_records(tuple(records), preds, preds,
                                           spread, calibrators)
    assert result[0]["her2_mask"] == 0
    assert result[0]["her2_pic50"] == ""
    assert result[0]["paired_observed_dual_active"] == ""
    assert math.isfinite(result[0]["her2_lower_bound"])


def test_scoring_rejects_incomplete_predictions():
    records = make_records(2)
    calibrators = {target: {"lower_bound_normalized_quantile": 1.0,
                            "two_sided_half_width": 0.2} for target in cal.TARGETS}
    with pytest.raises(ValueError, match="aligned"):
        stage.score_threshold_records(records, np.ones((2, 2)), np.ones((1, 2)),
                                      np.ones((2, 2)), calibrators)


def test_confusion_cutoff_uses_greater_than_or_equal():
    actual = stage.confusion_at_cutoff(
        np.array([1.0, 0.8, 0.8, -1.0]), np.array([1, 1, 0, 0]), 0.8,
    )
    assert (actual["tp"], actual["fp"], actual["tn"], actual["fn"]) == (2, 1, 1, 0)
    assert actual["precision"] == pytest.approx(2 / 3)
    assert actual["recall"] == 1.0
    assert actual["f1"] == pytest.approx(0.8)


def test_select_f1_score_uses_only_eligible_labels():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    labels = np.array([1, 0, 1, 0])
    cutoff, result = stage.select_f1_cutoff(scores, labels)
    assert cutoff == pytest.approx(0.7)
    assert result["f1"] == pytest.approx(0.8)


def test_f1_refuses_absent_class():
    with pytest.raises(ValueError, match="both paired classes"):
        stage.select_f1_cutoff(np.array([0.1, 0.2]), np.array([1, 1]))


def test_f1_refuses_nan_score():
    with pytest.raises(ValueError):
        stage.select_f1_cutoff(np.array([0.1, np.nan]), np.array([1, 0]))


def test_rank_k_compares_deterministic_vs_pat():
    records = make_records(6)
    rows = []
    for i, rec in enumerate(records):
        rows.append({
            "m18c_structure_id": rec.sid,
            "similarity_group_id": rec.group,
            "original_scaffold_group_id": rec.scaffold,
            "paired_observed_dual_active": int(i in (0, 1, 2)),
            "deterministic_utility": float(-i),
            "pat_symmetric_lower_bound_utility": float(i),
        })
    with (patch.object(stage, "THRESHOLD_PAIRED_N", 6),
          patch.object(stage, "TOP_K", (2, 4))):
        ranked = stage.ranking_at_k(rows)
    assert len(ranked) == 4
    assert ranked[0]["precision_at_k"] == 1.0
    assert ranked[2]["precision_at_k"] == 0.0
    assert ranked[0]["unique_similarity_groups_at_k"] == 1


def test_ranking_rejects_wrong_pair_count():
    with pytest.raises(ValueError, match="Paired threshold count"):
        stage.ranking_at_k([])


def test_write_csv_roundtrip(tmp_path: Path):
    out = tmp_path / "example.csv"
    stage.write_csv(out, [{"a": "x", "b": 1}])
    with out.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert rows == [{"a": "x", "b": "1"}]


def test_calibration_receipt_requires_original_model_and_input_hashes(tmp_path: Path):
    files = {name: tmp_path / name for name in (
        "dataset", "manifest", "cv", "freeze", "selection", "refit",
        "rf_egfr", "rf_her2", "gine",
    )}
    for name, path in files.items():
        path.write_text(name, encoding="utf-8")
    sha = {name: stage.rf.sha256_file(path) for name, path in files.items()}
    payload = {
        "status": "M4_8_ENSEMBLE_CALIBRATED_PAT_SCORE_DEFINED_NOT_VALIDATED",
        "used_potency_roles": ["calibration"],
        "calibration_molecules": 1737,
        "no_threshold_selected": True,
        "no_validation_or_test_potency_access": True,
        "weights": {"rf": 0.9, "gine": 0.1},
        "marginal_one_sided_nominal": 0.95,
        "marginal_two_sided_nominal": 0.90,
        "per_target": {
            "egfr": {"n": 1448, "lower_bound_alpha": 0.05, "two_sided_alpha": 0.1,
                     "rf_tree_spread_floor": 0.1, "lower_bound_normalized_quantile": 1.42,
                     "two_sided_half_width": 1.4},
            "her2": {"n": 508, "lower_bound_alpha": 0.05, "two_sided_alpha": 0.1,
                     "rf_tree_spread_floor": 0.1, "lower_bound_normalized_quantile": 1.39,
                     "two_sided_half_width": 1.13},
        },
        "provenance": {
            "dataset_sha256": sha["dataset"],
            "manifest_sha256": sha["manifest"],
            "fit_cv_manifest_sha256": sha["cv"],
            "freeze_sha256": sha["freeze"],
            "selection_sha256": sha["selection"],
            "refit_sha256": sha["refit"],
            "model_sha256": {k: sha[k] for k in ("rf_egfr", "rf_her2", "gine")},
        },
    }
    args = {
        "dataset": files["dataset"],
        "manifest": files["manifest"],
        "cv": files["cv"],
        "freeze": files["freeze"],
        "selection": files["selection"],
        "refit": files["refit"],
        "models": {k: files[k] for k in ("rf_egfr", "rf_her2", "gine")},
    }
    with (patch.object(stage.rf, "EXPECTED_DATASET", sha["dataset"]),
          patch.object(stage.rf, "EXPECTED_MANIFEST", sha["manifest"]),
          patch.object(stage.rf, "EXPECTED_FOLDS", sha["cv"])):
        actual = stage.validate_calibration(payload, **args)
        assert actual["egfr"]["lower_bound_normalized_quantile"] == 1.42
        payload["provenance"]["refit_sha256"] = "tampered"
        with pytest.raises(ValueError, match="provenance"):
            stage.validate_calibration(payload, **args)


def test_preflight_does_not_load_any_potency(tmp_path: Path, capsys):
    args = []
    for name in ("dataset", "manifest", "fit-cv", "freeze", "selection",
                 "refit", "calibration"):
        args.extend((f"--{name}", str(tmp_path / name)))
    args.extend(("--out-prefix", str(tmp_path / "report"), "--preflight"))
    with (patch.object(stage.cal, "verify_refit", return_value=({}, {})),
          patch.object(stage.cal, "read_object", return_value={}),
          patch.object(stage, "validate_calibration", return_value={}),
          patch.object(stage.rf, "load_frozen_metadata", return_value={}),
          patch.object(stage.rf, "sha256_file", return_value="fake-sha"),
          patch.object(stage, "load_threshold_records",
                       side_effect=AssertionError("preflight read threshold potency"))):
        assert stage.main(args) == 0
    assert "PREFLIGHT_PASSED" in capsys.readouterr().out
