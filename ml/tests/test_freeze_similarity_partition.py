"""Unit tests for the M4 metadata-only freeze gate."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/freeze_similarity_partition.py"
spec = importlib.util.spec_from_file_location("freeze_similarity_partition", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


def write_csv(path, columns, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def fixture(tmp_path):
    columns = ["m18c_structure_id", "original_scaffold_group_id", "similarity_group_id",
               "outer_role", "development_role", "egfr_mask", "her2_mask"]
    rows = []
    for role in mod.ROLES:
        for idx in range(10 if role == "fit" else 1):
            rows.append({"m18c_structure_id": f"{role}-{idx}",
                         "original_scaffold_group_id": f"s-{role}-{idx}",
                         "similarity_group_id": f"g-{role}-{idx}",
                         "outer_role": "train" if role in ("fit", "calibration", "threshold") else role,
                         "development_role": role if role in ("fit", "calibration", "threshold") else "",
                         "egfr_mask": "1", "her2_mask": "1"})
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, columns, rows)
    cv = tmp_path / "folds.csv"
    folds = [{"m18c_structure_id": f"fit-{i}", "similarity_group_id": f"g-fit-{i}",
              "original_scaffold_group_id": f"s-fit-{i}", "holdout_fold": str(i % 5)}
             for i in range(10)]
    write_csv(cv, ["m18c_structure_id", "similarity_group_id", "original_scaffold_group_id", "holdout_fold"], folds)
    return manifest, cv


def test_valid_manifest_and_folds(tmp_path):
    manifest, folds = fixture(tmp_path)
    ids, counts = mod.audit_manifest(manifest)
    assert counts["fit"] == 10
    assert len(ids) == 14
    assert mod.audit_folds(folds, ids) == {i: 2 for i in range(5)}


def test_group_leakage_fails(tmp_path):
    manifest, _ = fixture(tmp_path)
    text = manifest.read_text()
    manifest.write_text(text.replace("g-validation-0", "g-fit-0"))
    with pytest.raises(ValueError, match="crosses"):
        mod.audit_manifest(manifest)


def test_bad_role_fails(tmp_path):
    manifest, _ = fixture(tmp_path)
    text = manifest.read_text()
    manifest.write_text(text.replace("test,,1,1", "test,fit,1,1"))
    with pytest.raises(ValueError, match="Non-training"):
        mod.audit_manifest(manifest)


def test_fold_duplicate_fails(tmp_path):
    manifest, folds = fixture(tmp_path)
    ids, _ = mod.audit_manifest(manifest)
    with folds.open("a", encoding="utf-8") as f:
        f.write("fit-0,g-fit-0,s-fit-0,0\n")
    with pytest.raises(ValueError, match="duplicate"):
        mod.audit_folds(folds, ids)


def test_fold_group_leakage_fails(tmp_path):
    manifest, folds = fixture(tmp_path)
    ids, _ = mod.audit_manifest(manifest)
    with folds.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    rows[1]["similarity_group_id"] = rows[0]["similarity_group_id"]
    write_csv(folds, list(rows[0]), rows)
    with pytest.raises(ValueError, match="differs"):
        mod.audit_folds(folds, ids)


def test_activity_rejects_unready():
    candidate = {"status": "candidate_needs_review_and_freeze"}
    with pytest.raises(ValueError, match="candidate"):
        mod.verify_reports(candidate, {}, {}, {}, {})
