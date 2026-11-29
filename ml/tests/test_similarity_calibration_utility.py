"""M4.8 tests for finite-sample calibration and asymmetric label access."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import calibrate_similarity_utility as cal


def _rows(n: int = 50) -> tuple[cal.CalibrationRecord, ...]:
    return tuple(
        cal.CalibrationRecord(
            sid=f"sid-{i:03d}", smiles="CCO", scaffold=f"BM-{i}", group=f"SIM-{i}",
            egfr=6.0 + (i % 7) * 0.2, her2=5.5 + (i % 9) * 0.1,
        )
        for i in range(n)
    )


def test_quantile_uses_finite_sample_order_statistic():
    scores = np.arange(1, 100, dtype=float)
    # k = ceil((99+1) * .95) = 95, no interpolation.
    assert cal.finite_sample_quantile(scores, alpha=0.05) == 95.0


def test_quantile_refuses_too_few_rows():
    with pytest.raises(ValueError, match="Not enough"):
        cal.finite_sample_quantile(np.arange(5), alpha=0.05)


def test_quantile_refuses_nonfinite_and_invalid_alpha():
    with pytest.raises(ValueError, match="finite"):
        cal.finite_sample_quantile(np.array([1.0, np.nan]), alpha=0.10)
    with pytest.raises(ValueError, match="alpha"):
        cal.finite_sample_quantile(np.arange(30), alpha=0)


def test_calibrated_one_sided_lower_bound_uses_rf_spread_floor():
    lower, two_lo, two_hi, pred = cal.calibrated_scores(
        np.array([7.0, 6.0]), np.array([0.02, 0.30]), 2.0, 0.5,
    )
    np.testing.assert_allclose(lower, [6.8, 5.4])
    np.testing.assert_allclose(two_lo, [6.5, 5.5])
    np.testing.assert_allclose(two_hi, [7.5, 6.5])
    np.testing.assert_allclose(pred, [7, 6])


def test_calibrate_target_uses_one_sided_and_two_sided_separately():
    y = np.linspace(5.0, 8.0, 30)
    yhat = y + 0.2
    out = cal.calibrate_target(y, yhat, np.ones(30) * 0.2)
    assert out["n"] == 30
    assert out["lower_bound_normalized_quantile"] == pytest.approx(1.0)
    assert out["two_sided_half_width"] == pytest.approx(0.2)


def test_calibrate_target_rejects_negative_tree_spread():
    with pytest.raises(ValueError, match="nonnegative"):
        cal.calibrate_target(np.ones(30), np.ones(30), np.ones(30) * -0.1)


def test_symmetric_utility_uses_weaker_lower_bound():
    records = _rows(50)
    rf_preds = np.ones((50, 2)) * np.array([7.0, 6.1])
    gine_preds = np.ones((50, 2)) * np.array([6.0, 8.0])
    sd = np.ones((50, 2)) * 0.15
    quantiles, scored = cal.build_outputs(records, rf_preds, gine_preds, sd)
    assert len(scored) == 50
    assert set(quantiles) == {"egfr", "her2"}
    first = scored[0]
    assert first["egfr_ensemble_pred"] == pytest.approx(6.9)
    assert first["her2_ensemble_pred"] == pytest.approx(6.29)
    assert first["pat_symmetric_lower_bound_utility"] == pytest.approx(
        min(first["egfr_lower_bound"], first["her2_lower_bound"]) - 6.0
    )


def test_missing_label_is_not_treated_as_inactive():
    records = list(_rows(50))
    records[0] = replace(records[0], her2=None)
    rf_preds = np.ones((50, 2)) * 6.5
    gine_preds = np.ones((50, 2)) * 6.5
    sd = np.ones((50, 2)) * 0.2
    quantiles, scored = cal.build_outputs(tuple(records), rf_preds, gine_preds, sd)
    assert quantiles["egfr"]["n"] == 50
    assert quantiles["her2"]["n"] == 49
    assert scored[0]["her2_mask"] == 0
    assert scored[0]["her2_pic50"] == ""
    assert math.isfinite(scored[0]["her2_ensemble_pred"])


def test_parse_calibration_labels_enforces_missing_masks():
    assert cal.parse_calibration_label("", 0, sid="a", target="egfr") is None
    with pytest.raises(ValueError, match="populated"):
        cal.parse_calibration_label("6.0", 0, sid="a", target="egfr")
    with pytest.raises(ValueError, match="Missing"):
        cal.parse_calibration_label("", 1, sid="a", target="her2")


def test_calibration_loader_skips_non_calibration_potency(tmp_path: Path):
    data = tmp_path / "source.csv"
    fields = ["m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
              "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50"]
    with data.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(zip(fields, ["fit-1", "CCO", "scaf-1", "1", "1",
                                           "not-a-number", "not-a-number"], strict=True)))
        writer.writerow(dict(zip(fields, ["cal-1", "CCC", "scaf-2", "1", "0", "6.25", ""], strict=True)))
    metadata = {
        "fit-1": {"role": "fit", "scaffold": "scaf-1", "group": "grp-1",
                  "egfr_mask": 1, "her2_mask": 1},
        "cal-1": {"role": "calibration", "scaffold": "scaf-2", "group": "grp-2",
                  "egfr_mask": 1, "her2_mask": 0},
    }
    with (
        patch.object(cal.rf, "require_sha"),
        patch.object(cal, "CALIBRATION_N", 1),
        patch.object(cal, "CALIBRATION_LABEL_N", {"egfr": 1, "her2": 0}),
    ):
        result = cal.load_calibration_records(data, metadata)
    assert len(result) == 1
    assert result[0].sid == "cal-1"
    assert result[0].egfr == 6.25
    assert result[0].her2 is None


def test_report_outputs_have_distinct_names(tmp_path: Path):
    paths = cal.output_paths(tmp_path / "M4_8_similarity_080_calibrated_utility")
    assert len(set(paths.values())) == 2
    assert paths["json"].suffix == ".json"
    assert paths["predictions"].suffix == ".csv"
