"""Focused leakage/provenance and regression tests for the M4.4 RF reference."""

import csv
from pathlib import Path

import numpy as np
import pytest

from scripts import run_similarity_rf_cv as m4


def example_records() -> tuple[m4.FitRecord, ...]:
    """Tiny, synthetic training fixture; no experimental cancer data."""
    result = []
    smiles = ("CCO", "CCN", "CCC", "CCCl", "CCBr", "CCF", "COC", "CNC", "CCS", "C=CO",
              "CC=O", "CC#N", "CC(=O)O", "CC(C)O", "CC(C)N", "CC(C)C", "CCOC", "CCNC", "CCCO", "CCCN")
    for i, smi in enumerate(smiles):
        fold = i // 4
        egfr = None if i % 3 == 0 else float(5.5 + (i % 5) / 4)
        her2 = None if i % 3 == 1 else float(5.7 + (i % 6) / 5)
        result.append(m4.FitRecord(
            sid=f"M{i:02}", smiles=smi, scaffold=f"S{i}",
            group=f"G{i}", fold=fold, egfr=egfr, her2=her2,
        ))
    return tuple(result)


def test_fingerprint_features_match_records():
    rows = example_records()
    features = m4.make_features(rows)
    assert features.shape == (20, 2048)
    assert features.dtype == np.uint8
    assert np.any(features)


def test_fit_cv_predicts_each_held_fold():
    rows = example_records()
    preds = m4.fit_predict_cv(rows, m4.make_features(rows), n_trees=3)
    assert preds.shape == (20, 2)
    assert np.isfinite(preds).all()


def test_cv_rejects_leaky_similarity_group():
    rows = list(example_records())
    r = rows[4]
    rows[4] = m4.FitRecord(r.sid, r.smiles, r.scaffold, rows[0].group, r.fold, r.egfr, r.her2)
    with pytest.raises(ValueError, match="Similarity component"):
        m4.fit_predict_cv(tuple(rows), m4.make_features(tuple(rows)), n_trees=3)


def test_masked_label_must_be_blank():
    with pytest.raises(ValueError, match="Masked"):
        m4._parse_fit_label({"egfr_pic50": "7.2"}, 0, "egfr")
    assert m4._parse_fit_label({"egfr_pic50": ""}, 0, "egfr") is None
    assert m4._parse_fit_label({"egfr_pic50": "6.2"}, 1, "egfr") == 6.2


def test_rejects_invalid_observed_label():
    with pytest.raises(ValueError, match="Non-finite"):
        m4._parse_fit_label({"her2_pic50": "nan"}, 1, "her2")


def test_loader_does_not_parse_reserved_potency(tmp_path: Path, monkeypatch):
    rows = example_records()[:2]
    source = tmp_path / "dataset.csv"
    with source.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
            "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        ])
        w.writeheader()
        w.writerow({
            "m18c_structure_id": "A", "canonical_isomeric_smiles": rows[0].smiles,
            "scaffold_group_id": "S1", "egfr_mask": "1", "her2_mask": "0",
            "egfr_pic50": "7.1", "her2_pic50": "",
        })
        w.writerow({
            "m18c_structure_id": "B", "canonical_isomeric_smiles": rows[1].smiles,
            "scaffold_group_id": "S2", "egfr_mask": "1", "her2_mask": "1",
            "egfr_pic50": "NOT_A_NUMBER", "her2_pic50": "ALSO_NOT_A_NUMBER",
        })
    monkeypatch.setattr(m4, "require_sha", lambda *args: None)
    monkeypatch.setattr(m4, "N_FIT", 1)
    meta = {
        "A": {"scaffold": "S1", "group": "G1", "role": "fit", "fold": 0,
              "egfr_mask": 1, "her2_mask": 0},
        "B": {"scaffold": "S2", "group": "G2", "role": "test", "egfr_mask": 1,
              "her2_mask": 1},
    }
    selected = m4.load_fit_only(source, meta)
    assert len(selected) == 1
    assert selected[0].sid == "A"
    assert selected[0].her2 is None


def test_group_and_dual_metrics():
    rows = example_records()
    preds = np.column_stack([
        np.linspace(5, 7.2, len(rows)), np.linspace(5.3, 7.8, len(rows))
    ])
    oof, groups, overall, folds, diagnostics = m4.evaluate_oof(rows, preds)
    assert len(oof) == 20
    assert len(groups) == 20
    assert set(folds) == {"0", "1", "2", "3", "4"}
    assert overall["egfr"]["n"] == sum(r.egfr is not None for r in rows)
    assert overall["her2"]["n"] == sum(r.her2 is not None for r in rows)
    assert overall["dual"]["n"] == sum(r.egfr is not None and r.her2 is not None for r in rows)
    assert diagnostics["largest_holdout_group"]["molecules"] == 1


def test_dual_activity_requires_both_observed():
    rows = (
        m4.FitRecord("x", "CCO", "a", "a", 0, 7.0, None),
        m4.FitRecord("y", "CCN", "b", "b", 1, 7.2, 7.5),
    )
    oof, _, overall, _, _ = m4.evaluate_oof(rows, np.array([[7.1, 8.3], [7.3, 7.4]]))
    assert oof[0]["dual_active"] is None
    assert oof[1]["dual_active"] == 1
    assert overall["dual"]["n"] == 1
    assert overall["dual"]["average_precision"] is None


def test_provenance_rejects_bad_hash(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("anything", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        m4.load_frozen_metadata(manifest, tmp_path / "cv.csv", tmp_path / "freeze.json")


def test_cv_reports_unmatched_training_feature_bank():
    rows = example_records()
    with pytest.raises(ValueError, match="Mismatched"):
        m4.fit_predict_cv(rows, np.zeros((1, m4.FP_BITS)))
