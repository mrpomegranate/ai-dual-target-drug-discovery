"""Synthetic-only tests for M4.6; no private datasets or reserved labels."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "select_similarity_ensemble.py"
spec = importlib.util.spec_from_file_location("select_similarity_ensemble", SCRIPT)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def sample_rows():
    return [{
        "m18c_structure_id": f"mol{i}", "similarity_group_id": f"sim{i}",
        "original_scaffold_group_id": f"scaf{i}", "holdout_fold": i % 5,
        "egfr_mask": 1, "her2_mask": 1,
        "egfr_pic50": float(5 + i), "her2_pic50": float(5 + i),
        "egfr_rf_pred": float(5 + i), "her2_rf_pred": float(5 + i),
        "egfr_gine_pred": float(6 + i), "her2_gine_pred": float(6 + i),
    } for i in range(5)]


def test_weight_one_selects_perfect_rf():
    selected, candidates = mod.select_weight(sample_rows())
    assert selected["rf_weight"] == 1.0
    assert len(candidates) == len(mod.RF_WEIGHTS)
    assert selected["metrics"]["balanced_mae"] == 0.0


def test_weight_zero_is_gine_only():
    metrics, pred = mod.score_weight(sample_rows(), 0.0)
    assert metrics["egfr"]["mae"] == 1.0
    assert pred[0]["egfr_ensemble_pred"] == 6.0


def test_invalid_weight_rejected():
    with pytest.raises(ValueError):
        mod.score_weight(sample_rows(), 1.5)


def test_empty_or_duplicate_grid_rejected():
    for bad in ((), (0.5, 0.5)):
        with pytest.raises(ValueError):
            mod.select_weight(sample_rows(), bad)


def test_nonmatching_gine_label_fails():
    a = {"id": {"m18c_structure_id": "id", "holdout_fold": 1,
                "similarity_group_id": "g", "original_scaffold_group_id": "s",
                "egfr_mask": 1, "her2_mask": 0, "egfr_pic50": 6.0,
                "her2_pic50": None, "egfr_pred": 6.1, "her2_pred": 6.2}}
    b = {"id": dict(a["id"], egfr_pic50=6.5)}
    with pytest.raises(ValueError, match="label mismatch"):
        mod.align_oof(a, b)


def test_fit_only_oof_csv_rejects_missing_ids(tmp_path):
    path = tmp_path / "oof.csv"
    frozen = {"one": ("g", "s", 0, 1, 0), "two": ("g2", "s2", 1, 1, 0)}
    row = {"m18c_structure_id": "one", "similarity_group_id": "g",
           "original_scaffold_group_id": "s", "holdout_fold": 0,
           "egfr_mask": 1, "her2_mask": 0, "egfr_pic50": 6.0,
           "her2_pic50": "", "egfr_pred": 6.0, "her2_pred": 6.0}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="do not match"):
        mod.load_oof(path, frozen)


def test_fit_only_oof_csv_rejects_masked_label(tmp_path):
    path = tmp_path / "oof.csv"
    frozen = {"one": ("g", "s", 0, 1, 0)}
    row = {"m18c_structure_id": "one", "similarity_group_id": "g",
           "original_scaffold_group_id": "s", "holdout_fold": 0,
           "egfr_mask": 1, "her2_mask": 0, "egfr_pic50": 6.0,
           "her2_pic50": 6.5, "egfr_pred": 6.0, "her2_pred": 6.0}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="Masked target"):
        mod.load_oof(path, frozen)


def test_partial_labels_used_only_when_observed():
    rows = sample_rows()
    rows[0]["her2_mask"] = 0
    rows[0]["her2_pic50"] = None
    metrics, output = mod.score_weight(rows, 1.0)
    assert metrics["egfr"]["n"] == 5
    assert metrics["her2"]["n"] == 4
    assert metrics["dual"]["paired_n"] == 4
    assert output[0]["her2_ensemble_pred"] == 5.0
