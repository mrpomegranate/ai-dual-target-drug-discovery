"""Tests for the standalone M4 similarity partition script."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "prepare_similarity_partition.py"
spec = importlib.util.spec_from_file_location("prepare_similarity_partition", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def fixture_records():
    return (
        mod.Molecule("a1", "CCO", "scaf_a", 1, 1),
        mod.Molecule("a2", "CCN", "scaf_a", 1, 0),
        mod.Molecule("b1", "c1ccccc1", "scaf_b", 1, 1),
        mod.Molecule("c1", "C1CCCCC1", "scaf_c", 0, 1),
        mod.Molecule("d1", "CC(=O)O", "scaf_d", 1, 1),
        mod.Molecule("e1", "N#CCN", "scaf_e", 0, 1),
        mod.Molecule("f1", "CCCl", "scaf_f", 1, 1),
        mod.Molecule("g1", "C=CC", "scaf_g", 1, 1),
        mod.Molecule("h1", "CCBr", "scaf_h", 1, 1),
        mod.Molecule("i1", "CCF", "scaf_i", 1, 1),
    )


def test_scaffold_union_and_similarity_separation():
    rows = fixture_records()
    fps = mod.fingerprints(rows)
    mapping, _ = mod.components(rows, fps, 0.95)
    assert mapping["a1"] == mapping["a2"]
    split, outer, inner = mod.create_partition(rows, mapping, 714)
    assert len(split) == len(rows)
    assert split["a1"] == split["a2"]
    max_sim = mod.cross_partition_similarity(rows, fps, split)
    assert max_sim < .95
    assert sum(x["n"] for x in outer.values()) == len(rows)
    assert sum(x["n"] for x in inner.values()) == outer["train"]["n"]


def test_identical_structures_join_across_distinct_scaffolds():
    rows = (mod.Molecule("one", "CCO", "x", 1, 0),
            mod.Molecule("two", "CCO", "y", 0, 1))
    mapping, edges = mod.components(rows, mod.fingerprints(rows), 0.9)
    assert mapping["one"] == mapping["two"]
    assert edges == 1


def test_invalid_threshold_rejected():
    rows = fixture_records()
    with pytest.raises(ValueError, match="threshold"):
        mod.components(rows, mod.fingerprints(rows), 1.01)


def test_assignment_determinism():
    rows = fixture_records()
    mapping, _ = mod.components(rows, mod.fingerprints(rows), 0.95)
    a = mod.create_partition(rows, mapping, 714)[0]
    b = mod.create_partition(rows, mapping, 714)[0]
    assert a == b


def test_read_molecules_does_not_parse_potency(tmp_path):
    csv_file = tmp_path / "input.csv"
    csv_file.write_text(
        "m18c_structure_id,canonical_isomeric_smiles,scaffold_group_id,egfr_mask,her2_mask,egfr_pic50,her2_pic50\n"
        "x1,CCO,s1,1,0,THIS_IS_NOT_NUMERIC,\n",
        encoding="utf-8",
    )
    rows = mod.read_molecules(csv_file, expected_sha256=None, expected_n=1)
    assert rows[0].sid == "x1"
    assert not hasattr(rows[0], "egfr_pic50")
