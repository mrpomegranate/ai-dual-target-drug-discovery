"""M4.10: immutable validation-only scoring and leakage checks."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import calibrate_similarity_utility as cal
from scripts import evaluate_similarity_dev_validation as stage


def examples(n: int = 6) -> tuple[cal.CalibrationRecord, ...]:
    return tuple(cal.CalibrationRecord(
        sid=f"val{i}", smiles="CCO", scaffold=f"BM{i // 2}",
        group=f"SIM-{i // 2}", egfr=6.5 + i / 4, her2=5.5 + i / 3,
    ) for i in range(n))


def calibrators():
    return {t: {"lower_bound_normalized_quantile": 1.5,
                "two_sided_half_width": 1.0} for t in cal.TARGETS}


def scored(n: int = 6):
    records = examples(n)
    rf = np.tile(np.array([[6.5, 6.5]]), (n, 1))
    gine = np.tile(np.array([[7.5, 6.5]]), (n, 1))
    sd = np.full((n, 2), 0.2)
    return stage.score_validation_records(records, rf, gine, sd, calibrators(), cutoff=0.0)


def test_output_paths_are_distinct(tmp_path: Path):
    paths = stage.output_paths(tmp_path / "M4_10_similarity_080_dev_validation")
    assert len(set(paths.values())) == 4
    assert all(str(v).startswith(str(tmp_path)) for v in paths.values())


def test_validation_loader_skips_all_other_potency_roles(tmp_path: Path):
    path = tmp_path / "data.csv"
    fields = ["m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
              "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50"]
    inputs = [
        ("fit", "fit", "DONT-PARSE", "DONT-PARSE"),
        ("cal", "calibration", "DONT-PARSE", "DONT-PARSE"),
        ("thresh", "threshold", "DONT-PARSE", "DONT-PARSE"),
        ("val", "validation", "7.1", "6.8"),
        ("test", "test", "DONT-PARSE", "DONT-PARSE"),
    ]
    metadata = {}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for sid, role, egfr, her2 in inputs:
            writer.writerow({"m18c_structure_id": sid, "canonical_isomeric_smiles": "CCO",
                             "scaffold_group_id": f"BM-{sid}", "egfr_mask": "1",
                             "her2_mask": "1", "egfr_pic50": egfr, "her2_pic50": her2})
            metadata[sid] = {"role": role, "scaffold": f"BM-{sid}",
                             "group": f"SIM-{sid}", "egfr_mask": 1, "her2_mask": 1}
    with (patch.object(stage.rf, "require_sha"),
          patch.object(stage, "VALIDATION_N", 1),
          patch.object(stage, "VALIDATION_LABEL_N", {"egfr": 1, "her2": 1}),
          patch.object(stage, "VALIDATION_PAIRED_N", 1)):
        loaded = stage.load_validation_records(path, metadata)
    assert len(loaded) == 1
    assert loaded[0].sid == "val"
    assert loaded[0].egfr == pytest.approx(7.1)


def test_validation_loader_rejects_bad_source(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text(
        "m18c_structure_id,canonical_isomeric_smiles,scaffold_group_id,egfr_mask,her2_mask,egfr_pic50,her2_pic50\n"
        "val,CCO,BM,1,1,not-number,6.8\n", encoding="utf-8",
    )
    meta = {"val": {"role": "validation", "scaffold": "BM", "group": "SIM",
                    "egfr_mask": 1, "her2_mask": 1}}
    with (patch.object(stage.rf, "require_sha"),
          pytest.raises(ValueError)):
        stage.load_validation_records(path, meta)


def test_validation_scores_reuse_frozen_calibration(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Recalibration not allowed")
    monkeypatch.setattr(cal, "calibrate_target", forbidden)
    rows = scored(6)
    assert len(rows) == 6
    assert rows[0]["egfr_ensemble_pred"] == pytest.approx(6.6)
    assert rows[0]["egfr_lower_bound"] == pytest.approx(6.3)
    assert rows[0]["egfr_interval_90_lo"] == pytest.approx(5.6)
    assert rows[0]["her2_interval_90_hi"] == pytest.approx(7.5)
    assert rows[0]["pat_symmetric_lower_bound_utility"] == pytest.approx(0.2)
    assert rows[0]["pat_flag_frozen_cutoff"] == 1


def test_masked_target_does_not_create_false_dual_label():
    records = list(examples(2))
    records[0] = replace(records[0], her2=None)
    preds = np.full((2, 2), 6.5)
    rows = stage.score_validation_records(tuple(records), preds, preds,
                                          np.full((2, 2), 0.1), calibrators(), cutoff=0.0)
    assert rows[0]["her2_mask"] == 0
    assert rows[0]["paired_observed_dual_active"] == ""
    assert rows[0]["her2_pic50"] == ""


def test_nonfinite_predictions_are_rejected():
    pred = np.full((2, 2), 6.0)
    pred[0, 1] = float("nan")
    with pytest.raises(ValueError):
        stage.score_validation_records(examples(2), pred, pred,
                                       np.full((2, 2), 0.1), calibrators(), cutoff=0.0)


def test_target_metrics_and_intervals():
    rows = scored(6)
    value = stage.target_metrics(rows, "egfr")
    assert value["n"] == 6
    assert 0 <= value["interval_90_empirical_coverage"] <= 1
    assert value["interval_90_mean_width"] == pytest.approx(2.0)
    assert value["measured_similarity_groups"] == 3
    assert value["mae"] >= 0


def test_pair_ranking_top_k_is_deterministic_and_paired_only():
    rows = scored(6)
    with (patch.object(stage, "VALIDATION_PAIRED_N", 6),
          patch.object(stage, "TOP_K", (2, 4))):
        overall, rankings = stage.rank_on_paired_validation(rows)
    assert len(rankings) == 4
    assert overall["n"] == 6
    assert 0 < overall["positives"] < 6
    assert all(0 <= r["precision_at_k"] <= 1 for r in rankings)
    assert {r["ranking"] for r in rankings} == {"deterministic", "calibrated_PAT"}


def test_rank_requires_both_classes():
    rows = scored(4)
    for row in rows:
        row["paired_observed_dual_active"] = 1
    with (patch.object(stage, "VALIDATION_PAIRED_N", 4),
          pytest.raises(ValueError, match="both measured")):
        stage.rank_on_paired_validation(rows)


def test_similarity_group_metrics_cover_all_molecules():
    rows = scored(6)
    groups = stage.similarity_group_metrics(rows)
    assert len(groups) == 3
    assert sum(row["molecules"] for row in groups) == 6
    assert all(row["egfr_n"] == 2 for row in groups)


def test_threshold_receipt_rejects_modified_cutoff_or_provenance(tmp_path: Path):
    names = ("dataset", "manifest", "cv", "freeze", "selection", "refit",
             "calibration", "rf_egfr", "rf_her2", "gine")
    paths = {n: tmp_path / n for n in names}
    for name, path in paths.items():
        path.write_text(name)
    hashes = {n: stage.rf.sha256_file(p) for n, p in paths.items()}
    receipt = {
        "status": "M4_9_THRESHOLD_SELECTED_PAT_UTILITY_UNVALIDATED",
        "potency_roles_parsed": ["threshold"],
        "threshold_molecules": 1737, "paired_n": 219,
        "utility_score_frozen_by_M4_8": True,
        "decision_rule": "PAT symmetric lower-bound utility >= selected_cutoff",
        "objective": "maximize_paired_F1_on_threshold_role_tie_break_higher_cutoff",
        "selected_cutoff": -1.3333364463775563,
        "weights": {"rf": 0.9, "gine": 0.1},
        "one_sided_target_corrections": {"egfr": 1.5, "her2": 1.5},
        "provenance": {
            "dataset_sha256": hashes["dataset"], "manifest_sha256": hashes["manifest"],
            "fit_cv_sha256": hashes["cv"], "freeze_sha256": hashes["freeze"],
            "selection_sha256": hashes["selection"], "refit_sha256": hashes["refit"],
            "calibration_sha256": hashes["calibration"],
            "model_sha256": {key: hashes[key] for key in ("rf_egfr", "rf_her2", "gine")},
        },
    }
    args = {key: paths[key] for key in ("dataset", "manifest", "cv", "freeze",
                                       "selection", "refit", "calibration")}
    args.update(models={k: paths[k] for k in ("rf_egfr", "rf_her2", "gine")},
                calibrators=calibrators())
    assert stage.validate_threshold_receipt(receipt, **args) == pytest.approx(-1.3333364463775563)
    receipt["provenance"]["calibration_sha256"] = "tampered"
    with pytest.raises(ValueError, match="provenance"):
        stage.validate_threshold_receipt(receipt, **args)
    receipt["provenance"]["calibration_sha256"] = hashes["calibration"]
    receipt["selected_cutoff"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        stage.validate_threshold_receipt(receipt, **args)


def test_write_csv_round_trip(tmp_path: Path):
    path = tmp_path / "validation.csv"
    stage.write_csv(path, [{"a": 1, "b": "x"}])
    with path.open(encoding="utf-8", newline="") as fp:
        assert list(csv.DictReader(fp)) == [{"a": "1", "b": "x"}]


def test_preflight_never_reads_validation_or_test_labels(tmp_path: Path, capsys):
    args = []
    for name in ("dataset", "manifest", "fit-cv", "freeze", "selection",
                 "refit", "calibration", "threshold", "out-prefix"):
        args.extend((f"--{name}", str(tmp_path / name)))
    args.append("--preflight")
    with (patch.object(stage.cal, "verify_refit", return_value=({}, {})),
          patch.object(stage.cal, "read_object", return_value={}),
          patch.object(stage.pat, "validate_calibration", return_value={}),
          patch.object(stage, "validate_threshold_receipt", return_value=-1.3333),
          patch.object(stage.rf, "load_frozen_metadata", return_value={}),
          patch.object(stage, "load_validation_records",
                       side_effect=AssertionError("preflight cannot read any labels")),
          patch.object(stage.rf, "sha256_file", return_value="hash")):
        assert stage.main(args) == 0
    assert "PREFLIGHT_PASSED" in capsys.readouterr().out


def test_report_is_not_written_if_preflight_fails(tmp_path: Path):
    out = tmp_path / "result"
    args = ["--dataset", str(tmp_path / "data"), "--manifest", str(tmp_path / "manifest"),
            "--fit-cv", str(tmp_path / "cv"), "--freeze", str(tmp_path / "freeze"),
            "--selection", str(tmp_path / "selection"), "--refit", str(tmp_path / "refit"),
            "--calibration", str(tmp_path / "calibration"),
            "--threshold", str(tmp_path / "threshold"),
            "--out-prefix", str(out), "--preflight"]
    with (patch.object(stage.cal, "verify_refit", side_effect=ValueError("hash mismatch")),
          pytest.raises(ValueError)):
        stage.main(args)
    assert not stage.output_paths(out)["json"].exists()


def test_output_schema_is_json_serializable():
    rows = scored(6)
    result = stage.target_metrics(rows, "egfr")
    assert json.loads(json.dumps(result)) == result
