"""M4 FIT-only activity audit: no non-FIT label access, integrity and class counts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "audit_similarity_fit_labels.py"
spec = importlib.util.spec_from_file_location("audit_similarity_fit_labels", PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def demo_assignment(sid: str, role: str, mask1: int = 1, mask2: int = 1):
    return mod.Assignment(sid, "s_" + sid, "sim_" + sid, role, mask1, mask2)


def test_strict_dual_activity_and_missing_label_masks():
    labels = (
        mod.FitLabel("a", "s1", "g1", 0, 7.0, 7.1),
        mod.FitLabel("b", "s2", "g2", 1, 6.0, 8.0),
        mod.FitLabel("c", "s3", "g3", 2, 6.1, None),
        mod.FitLabel("d", "s4", "g4", 3, 5.0, 4.0),
    )
    c = mod.count_classes(labels)
    assert c["paired_labels"] == 3
    assert c["dual_active"] == 1
    assert c["not_dual_active"] == 2
    assert c["her2_only_active"] == 1
    assert c["neither_active"] == 1
    assert c["egfr_active"] == 2
    assert c["egfr_nonactive"] == 2


def test_bad_fit_activity_label_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        mod.parse_fit_label("NaN", 1, "EGFR")
    with pytest.raises(ValueError, match="Masked FIT"):
        mod.parse_fit_label("7", 0, "EGFR")


def test_non_fit_potency_not_parsed(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text(
        "m18c_structure_id,scaffold_group_id,egfr_mask,her2_mask,egfr_pic50,her2_pic50\n"
        "fit1,s_fit1,1,1,7.5,6.5\n"
        "val1,s_val1,1,1,HIDDEN_INVALID,HIDDEN_INVALID\n"
        "test1,s_test1,1,1,HIDDEN_INVALID,HIDDEN_INVALID\n"
        "cal1,s_cal1,1,1,HIDDEN_INVALID,HIDDEN_INVALID\n"
        "thr1,s_thr1,1,1,HIDDEN_INVALID,HIDDEN_INVALID\n", encoding="utf-8"
    )
    assigns = {sid: demo_assignment(sid, role) for sid, role in (
        ("fit1", "fit"), ("val1", "validation"), ("test1", "test"),
        ("cal1", "calibration"), ("thr1", "threshold"),
    )}
    rows = mod.read_fit_labels_only(path, assigns, {"fit1": 0})
    assert len(rows) == 1
    assert rows[0].egfr == 7.5


def test_non_fit_still_checks_masks(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "m18c_structure_id,scaffold_group_id,egfr_mask,her2_mask,egfr_pic50,her2_pic50\n"
        "fit1,s_fit1,1,1,7.5,6.5\n"
        "test1,s_test1,0,1,BAD,7\n", encoding="utf-8",
    )
    assigns = {sid: demo_assignment(sid, role) for sid, role in (
        ("fit1", "fit"), ("test1", "test"),
    )}
    with pytest.raises(ValueError, match="masks differ"):
        mod.read_fit_labels_only(source, assigns, {"fit1": 0})


def test_cv_group_and_scaffold_disjoint(tmp_path):
    assignments = {f"fit{i}": demo_assignment(f"fit{i}", "fit") for i in range(5)}
    path = tmp_path / "folds.csv"
    path.write_text(
        "m18c_structure_id,similarity_group_id,original_scaffold_group_id,holdout_fold\n"
        + "".join(f"fit{i},sim_fit{i},s_fit{i},{i}\n" for i in range(5)), encoding="utf-8"
    )
    assert mod.read_fit_folds(path, assignments) == {f"fit{i}": i for i in range(5)}
    assignments["fit4"] = mod.Assignment("fit4", "s_fit4", "sim_fit0", "fit", 1, 1)
    with pytest.raises(ValueError, match="metadata differs"):
        mod.read_fit_folds(path, assignments)


def test_fold_class_warnings_if_no_negative_class():
    rows = tuple(mod.FitLabel(f"x{i}", f"s{i}", f"g{i}", i // 2, 7.0, 7.2)
                 for i in range(10))
    totals, folds, warnings = mod.audit_fit_folds(rows, n_folds=5, min_dual_class=1)
    assert totals["dual_active"] == 10
    assert len(folds) == 5
    assert any("insufficient paired" in warning for warning in warnings)
