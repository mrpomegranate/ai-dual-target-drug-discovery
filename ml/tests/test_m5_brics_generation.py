"""Synthetic-only checks for M5.0 BRICS library generation."""

import csv
import json
from pathlib import Path

import pytest
from rdkit import Chem

from scripts import generate_similarity_brics as m5


def test_config_rejects_unbounded_or_invalid_values():
    with pytest.raises(ValueError, match="requested"):
        m5.GenerationConfig(requested=100, max_enumerated=50)
    with pytest.raises(ValueError, match="max_depth"):
        m5.GenerationConfig(max_depth=4)
    with pytest.raises(ValueError, match="seed"):
        m5.GenerationConfig(seed=-1)


def test_canonicalization_rejects_attachment_and_multiple_fragments():
    with pytest.raises(ValueError, match="attachment"):
        m5.canon(Chem.MolFromSmiles("[3*]OC"))
    with pytest.raises(ValueError, match="single-component"):
        m5.canon(Chem.MolFromSmiles("CC.O"))


def test_canon_is_stable_and_preserves_stereo():
    smiles = "C[C@H](O)CC"
    product = m5.canon(Chem.MolFromSmiles(smiles))
    assert "@" in product
    assert m5.canon(Chem.MolFromSmiles(product)) == product


def test_quality_filters_and_stereochemistry():
    permissive = m5.GenerationConfig(min_mw=10, min_heavy_atoms=1)
    assert m5.quality(Chem.MolFromSmiles("CCOC(=O)c1ccccc1"), permissive) is not None
    assert m5.quality(Chem.MolFromSmiles("C"), m5.GenerationConfig()) is None


def test_fragment_pool_from_smiles():
    seeds = [("a", "CCCOCc1cc(c2ncccc2)ccc1")]
    frags = m5.seed_fragment_pool(seeds)
    assert len(frags) >= 2
    assert frags == sorted(frags)
    assert all("*" in x for x in frags)


def test_fit_only_seed_selection_never_parses_nonfit_potency(tmp_path, monkeypatch):
    path = tmp_path / "source.csv"
    rows = [
        ("a", "CCCOCc1cc(c2ncccc2)ccc1", "f", "1", "1", "6.8", "7.1"),
        ("b", "CCN(CC)CCOC(=O)c1ccccc1", "v", "1", "1", "INVALID_POTENCY", "INVALID_POTENCY"),
        ("c", "CCOC(=O)c1ccc(OC)cc1", "f", "1", "0", "5.0", ""),
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
            "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        ])
        writer.writeheader()
        for sid, smiles, _, em, hm, e, h in rows:
            writer.writerow({
                "m18c_structure_id": sid, "canonical_isomeric_smiles": smiles,
                "scaffold_group_id": "s" + sid, "egfr_mask": em, "her2_mask": hm,
                "egfr_pic50": e, "her2_pic50": h,
            })
    metadata = {sid: {
        "role": "fit" if role == "f" else "validation",
        "scaffold": "s" + sid, "egfr_mask": int(em), "her2_mask": int(hm),
    } for sid, _, role, em, hm, _, _ in rows}
    monkeypatch.setattr(m5.m4rf, "require_sha", lambda *args, **kwargs: None)
    monkeypatch.setattr(m5, "EXPECTED_ALL", 3)
    monkeypatch.setattr(m5, "EXPECTED_SEEDS", 1)
    monkeypatch.setattr(m5, "EXPECTED_FIT", 2)
    seeds, known, fit_smiles = m5.extract_seeds(path, metadata)
    assert len(seeds) == 1 and seeds[0][0] == "a"
    assert len(fit_smiles) == 2
    assert len(known) == 3


def test_brics_generation_produces_novel_unique_candidates():
    pieces = [
        "[14*]c1ccccn1", "[16*]c1cccc([16*])c1", "[3*]O[3*]",
        "[4*]CCC", "[4*]C[8*]",
    ]
    config = m5.GenerationConfig(
        requested=5, max_enumerated=50, fragment_pool=5, rounds=1, max_depth=2,
        min_mw=10, min_heavy_atoms=1,
    )
    known = {"CCCOCCC"}
    records, stats = m5.generate(pieces, known, ["CCCOCc1cc(c2ncccc2)ccc1"], config)
    assert records
    assert len(records) <= config.requested
    assert stats["accepted"] == len(records)
    assert len({r["candidate_id"] for r in records}) == len(records)
    assert all(r["canonical_isomeric_smiles"] not in known for r in records)
    assert all(0 <= r["max_tanimoto_to_fit"] <= 1 for r in records)
    assert all(r["model_scored"] == 0 for r in records)


def test_generation_deterministic_on_small_fragments():
    pieces = [
        "[14*]c1ccccn1", "[16*]c1cccc([16*])c1", "[3*]O[3*]",
        "[4*]CCC", "[4*]C[8*]",
    ]
    cfg = m5.GenerationConfig(requested=4, max_enumerated=50, fragment_pool=5,
                              rounds=1, max_depth=2, min_mw=10, min_heavy_atoms=1)
    left, _ = m5.generate(pieces, set(), ["CCCOCc1cc(c2ncccc2)ccc1"], cfg)
    right, _ = m5.generate(pieces, set(), ["CCCOCc1cc(c2ncccc2)ccc1"], cfg)
    assert left == right


def test_validate_receipts_requires_correct_status(tmp_path, monkeypatch):
    path = tmp_path / "screen.json"
    path.write_text(json.dumps({"status": "WRONG"}), encoding="utf-8")
    monkeypatch.setattr(m5.m4rf, "require_sha", lambda *args, **kwargs: None)
    monkeypatch.setattr(m5.m4rf, "load_frozen_metadata", lambda *args: {})
    with pytest.raises(ValueError, match="M4.11"):
        m5.validate_receipts(path, Path("data"), Path("man"), Path("cv"), Path("freeze"))


def test_write_csv_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="No candidates"):
        m5.write_csv(tmp_path / "empty.csv", [])
