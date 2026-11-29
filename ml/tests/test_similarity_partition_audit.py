"""M4.1 audits must reject split leakage and preserve masks/roles."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "audit_similarity_partition.py"
spec = importlib.util.spec_from_file_location("audit_similarity_partition", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def demo_records():
    # 30 independent groups provide sufficient CV groups in small tests.
    roles = (["fit"] * 15 + ["calibration"] * 5 + ["threshold"] * 4
             + ["validation"] * 3 + ["test"] * 3)
    rows = []
    for i, role in enumerate(roles):
        outer = "train" if role in {"fit", "calibration", "threshold"} else role
        inner = role if outer == "train" else ""
        rows.append(module.Assignment(f"m{i}", f"scaffold{i}", f"sim{i}", outer, inner,
                                      1, int(i % 3 != 0)))
    return tuple(rows)


def test_role_audit_counts():
    info = module.audit_groups(demo_records())
    assert info["fit"]["molecules"] == 15
    assert info["validation"]["molecules"] == 3
    assert info["fit"]["largest_component_fraction"] == pytest.approx(1 / 15, abs=1e-6)


def test_detect_shared_scaffold():
    rows = list(demo_records())
    a, b = rows[0], rows[-1]
    rows[-1] = module.Assignment(b.sid, a.scaffold, b.similarity, b.outer, b.inner, 1, 1)
    with pytest.raises(ValueError, match="scaffold group spans roles"):
        module.audit_groups(tuple(rows))


def test_detect_shared_similarity_group():
    rows = list(demo_records())
    a, b = rows[0], rows[-1]
    rows[-1] = module.Assignment(b.sid, b.scaffold, a.similarity, b.outer, b.inner, 1, 1)
    with pytest.raises(ValueError, match="similarity group spans roles"):
        module.audit_groups(tuple(rows))


def test_fit_cv_is_fit_only_and_unique():
    rows, folds = module.make_fit_folds(demo_records(), n_splits=5)
    assert len(rows) == 15
    assert len({r[0] for r in rows}) == 15
    assert len(folds) == 5
    assert {x["holdout_molecules"] for x in folds} == {3}


def test_read_manifest_rejects_nested_role_errors(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("m18c_structure_id,original_scaffold_group_id,similarity_group_id,outer_role,development_role,egfr_mask,her2_mask\n"
                    "m1,s1,c1,test,fit,1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid role nesting"):
        module.read_manifest(path)


def test_candidate_must_include_pairwise_proof(tmp_path):
    source = tmp_path / "source.csv"
    manifest = tmp_path / "manifest.csv"
    source.write_text("test", encoding="utf-8")
    manifest.write_text("other", encoding="utf-8")
    candidate = {
        "policy": module.EXPECTED_POLICY,
        "status": "candidate_needs_review_and_freeze",
        "dataset_sha256": module.sha256_file(source),
        "manifest_sha256": module.sha256_file(manifest),
        "molecules": 30,
        "tanimoto_threshold": 0.8,
        "maximum_cross_role_tanimoto": 0.8,
        "cross_role_tanimoto_below_cutoff": True,
    }
    with pytest.raises(ValueError, match="pairwise chemical isolation"):
        module.verify_candidate(candidate, source, manifest, demo_records())


def test_audit_source_masks_ignores_potency(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("m18c_structure_id,scaffold_group_id,egfr_mask,her2_mask,egfr_pic50\n"
                      "m1,s1,1,0,UNPARSEABLE_SHOULD_NOT_BE_READ\n", encoding="utf-8")
    a = module.Assignment("m1", "s1", "sim1", "train", "fit", 1, 0)
    module.audit_source_identity(source, (a,))
