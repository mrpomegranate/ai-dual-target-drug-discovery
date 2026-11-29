"""Focused M4.5 reference GINE orchestration tests (synthetic data)."""

import csv
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_similarity_gine_cv as m4
from scripts import run_similarity_rf_cv as rf


def large_synthetic_records() -> tuple[rf.FitRecord, ...]:
    return tuple(
        rf.FitRecord(
            sid=f"m{i:05d}", smiles="CCO", scaffold=f"bm{i}", group=f"sim{i}",
            fold=i % 5, egfr=6.0 + (i % 3), her2=5.0 + (i % 4),
        )
        for i in range(5210)
    )


def tiny_records() -> tuple[rf.FitRecord, ...]:
    return (
        rf.FitRecord("a", "CCO", "bm1", "sim1", 0, 7.1, 6.8),
        rf.FitRecord("b", "CCN", "bm2", "sim2", 1, 5.9, None),
        rf.FitRecord("c", "COC", "bm3", "sim3", 2, 5.0, 5.5),
        rf.FitRecord("d", "CNC", "bm4", "sim4", 3, None, 6.0),
        rf.FitRecord("e", "CCC", "bm5", "sim5", 4, 7.5, 7.1),
    )


def write_rf_oof(path: Path, rows: tuple[rf.FitRecord, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "m18c_structure_id", "similarity_group_id", "original_scaffold_group_id",
            "holdout_fold", "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
            "egfr_pred", "her2_pred",
        ])
        w.writeheader()
        for r in reversed(rows):
            w.writerow({
                "m18c_structure_id": r.sid, "similarity_group_id": r.group,
                "original_scaffold_group_id": r.scaffold,
                "holdout_fold": r.fold,
                "egfr_mask": int(r.egfr is not None),
                "her2_mask": int(r.her2 is not None),
                "egfr_pic50": r.egfr if r.egfr is not None else "",
                "her2_pic50": r.her2 if r.her2 is not None else "",
                "egfr_pred": 6.2, "her2_pred": 6.3,
            })


def test_similarity_isolation_passes_for_5210_synthetic_molecules():
    rows = large_synthetic_records()
    for fold in range(5):
        m4.assert_fold_isolation(rows, fold)


def test_rejects_sim_component_crossing_cv_folds():
    rows = list(large_synthetic_records())
    r = rows[1]
    rows[1] = rf.FitRecord(r.sid, r.smiles, r.scaffold, rows[0].group, r.fold, r.egfr, r.her2)
    with pytest.raises(ValueError, match="group leakage"):
        m4.assert_fold_isolation(tuple(rows), 0)


def test_rejects_scaffold_crossing_cv_folds():
    rows = list(large_synthetic_records())
    r = rows[1]
    rows[1] = rf.FitRecord(r.sid, r.smiles, rows[0].scaffold, r.group, r.fold, r.egfr, r.her2)
    with pytest.raises(ValueError, match="scaffold leakage"):
        m4.assert_fold_isolation(tuple(rows), 0)


def test_strict_rf_alignment_sorts_to_frozen_fit_order(tmp_path: Path):
    rows = tiny_records()
    path = tmp_path / "rf.csv"
    write_rf_oof(path, rows)
    array = m4.load_rf_predictions(path, rows)
    assert array.shape == (len(rows), 2)
    np.testing.assert_allclose(array, 6.2 * np.ones((5, 2)), atol=0.1)  # next test exact
    assert array[0, 0] == 6.2 and array[4, 1] == 6.3


def test_rejects_wrong_rf_cv_assignment(tmp_path: Path):
    rows = tiny_records()
    path = tmp_path / "rf.csv"
    write_rf_oof(path, rows)
    content = path.read_text(encoding="utf-8")
    path.write_text(content.replace("sim1", "wrong_sim"), encoding="utf-8")
    with pytest.raises(ValueError, match="group or CV fold"):
        m4.load_rf_predictions(path, rows)


def test_rejects_wrong_observed_potency(tmp_path: Path):
    rows = tiny_records()
    path = tmp_path / "rf.csv"
    write_rf_oof(path, rows)
    content = path.read_text(encoding="utf-8")
    path.write_text(content.replace("7.1,6.8", "8.1,6.8"), encoding="utf-8")
    with pytest.raises(ValueError, match="observed potency"):
        m4.load_rf_predictions(path, rows)


def test_rejects_nonfinite_rf_predictions(tmp_path: Path):
    rows = tiny_records()
    path = tmp_path / "rf.csv"
    write_rf_oof(path, rows)
    content = path.read_text(encoding="utf-8")
    path.write_text(content.replace("6.2,6.3", "nan,6.3", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        m4.load_rf_predictions(path, rows)


def test_m4_comparison_exactly_matches_ids_and_ensemble_weights():
    rows = tiny_records()
    a = np.array([[6.7, 6.6], [6.0, 6.5], [5.5, 5.6], [6.2, 5.9], [7.0, 7.1]])
    b = np.array([[6.8, 6.9], [6.4, 6.0], [5.4, 5.3], [6.0, 6.4], [7.2, 7.3]])
    metrics = m4.compare_oof(rows, a, b)
    expected = rf.evaluate_oof(rows, 0.75 * a + 0.25 * b)[2]
    assert set(metrics) == {"rf", "gine", "rf75_gine25"}
    assert metrics["rf75_gine25"]["pooled"] == expected
    assert metrics["rf75_gine25"]["pooled"]["dual"]["n"] == 3


def test_preflight_does_not_import_training_or_parse_potency(monkeypatch, capsys):
    monkeypatch.setattr(m4.rf, "load_frozen_metadata", lambda *_: {"never_open_labels": True})
    monkeypatch.setattr(m4.rf, "require_sha", lambda *_: None)
    m4.main([
        "--dataset", "none.csv", "--manifest", "none.csv", "--fit-cv", "none.csv",
        "--freeze", "none.json", "--out-prefix", "out/m4", "--preflight",
    ])
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "PREFLIGHT_PASSED"
    assert data["potency_labels_parsed"] is False
    assert data["inner_stop_groups"] == "frozen_similarity_components"


def test_graph_build_propagates_similarity_not_original_scaffold(monkeypatch):
    @dataclass
    class FakeMoleculeRecord:
        structure_id: str
        smiles: str
        scaffold_group_id: str
        egfr_mask: int
        her2_mask: int
        egfr_pic50: float | None
        her2_pic50: float | None

    def fake_graph(row):
        return SimpleNamespace(scaffold_group_id=row.scaffold_group_id, identity=row.structure_id)

    pkg = types.ModuleType("dual_target")
    pkg.__path__ = []
    sub_data = types.ModuleType("dual_target.data")
    sub_data.__path__ = []
    sub_features = types.ModuleType("dual_target.features")
    sub_features.__path__ = []
    sub_dataset = types.ModuleType("dual_target.data.modeling_dataset")
    sub_dataset.MoleculeRecord = FakeMoleculeRecord
    sub_graph = types.ModuleType("dual_target.features.molecular_graph")
    sub_graph.molecule_to_graph = fake_graph
    monkeypatch.setitem(sys.modules, "dual_target", pkg)
    monkeypatch.setitem(sys.modules, "dual_target.data", sub_data)
    monkeypatch.setitem(sys.modules, "dual_target.features", sub_features)
    monkeypatch.setitem(sys.modules, "dual_target.data.modeling_dataset", sub_dataset)
    monkeypatch.setitem(sys.modules, "dual_target.features.molecular_graph", sub_graph)
    graph = m4.make_sim_graph(tiny_records()[0])
    assert graph.scaffold_group_id == "sim1"
    assert graph.original_scaffold_group_id == "bm1"
    assert graph.similarity_group_id == "sim1"
