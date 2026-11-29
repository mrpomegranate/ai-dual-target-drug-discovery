"""M5.1 inference-only tests; no dataset, saved models or private labels needed."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from scripts import score_similarity_brics as m5


def fake_candidate(smiles: str, similarity: str = "0.75") -> dict:
    molecule = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return {
        "candidate_id": "BRICS1-" + hashlib.sha256(canonical.encode()).hexdigest()[:24],
        "canonical_isomeric_smiles": canonical,
        "generation_round": "0", "max_tanimoto_to_fit": similarity,
        "passes_exact_novelty": "1", "model_scored": "0", "mw": "100.0",
        "clogp": "1.5", "tpsa": "40", "hbd": "1", "hba": "2",
        "rotatable": "1", "heavy_atoms": "10", "unassigned_stereocenters": "0",
    }


@pytest.fixture
def library(tmp_path: Path):
    csv_path = tmp_path / "candidates.csv"
    screening = tmp_path / "screen.json"
    screening.write_text("frozen screening receipt", encoding="utf-8")
    rows = [fake_candidate("CCO"), fake_candidate("CC(=O)O", "0.81")]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "M5_0_CANDIDATES_GENERATED_NOT_SCORED",
        "policy": m5.brics.M5_POLICY,
        "source_dataset_sha256": m5.rf.EXPECTED_DATASET,
        "similarity_manifest_sha256": m5.rf.EXPECTED_MANIFEST,
        "screening_freeze_sha256": m5.rf.sha256_file(screening),
        "potency_roles_read": ["fit"],
        "model_predictions_calculated": False,
        "seed_molecules": 400,
        "novelty_reference_roles": ["fit", "calibration", "threshold", "validation", "test"],
        "candidate_csv_sha256": m5.rf.sha256_file(csv_path),
        "config": {"seed": 714, "max_depth": 2, "rounds": 8, "requested": 2},
        "counts": {"accepted": 2},
    }
    return csv_path, screening, rows, report


def test_outputs():
    paths = m5.output_paths(Path("reports/M5_1_screen"))
    assert paths["json"].name == "M5_1_screen.json"
    assert paths["scored"].name == "M5_1_screen_scored_candidates.csv"


def test_accept_valid_hashed_candidates(library):
    csv_path, screening, rows, report = library
    loaded = m5.validate_candidates(report, csv_path, screening)
    assert loaded == rows
    assert len({r["candidate_id"] for r in loaded}) == 2


def test_candidate_bytes_changed_fails(library):
    csv_path, screening, _, report = library
    csv_path.write_bytes(csv_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed after generation"):
        m5.validate_candidates(report, csv_path, screening)


def test_other_screening_freeze_fails(library):
    csv_path, screening, _, report = library
    screening.write_text("different", encoding="utf-8")
    with pytest.raises(ValueError, match="another screening freeze"):
        m5.validate_candidates(report, csv_path, screening)


def rewrite_csv(library, fn):
    csv_path, screening, rows, report = library
    rows = [dict(x) for x in rows]
    fn(rows)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["candidate_csv_sha256"] = m5.rf.sha256_file(csv_path)
    return csv_path, screening, report


def test_duplicate_identity_fails(library):
    csv_path, screen, report = rewrite_csv(library, lambda r: r[1].update(r[0]))
    with pytest.raises(ValueError, match="Duplicate"):
        m5.validate_candidates(report, csv_path, screen)


def test_noncanonical_structure_fails(library):
    csv_path, screen, report = rewrite_csv(library,
        lambda rows: rows[0].update(canonical_isomeric_smiles="OCC"))
    with pytest.raises(ValueError, match="hashed SMILES"):
        m5.validate_candidates(report, csv_path, screen)


def test_scored_input_fails(library):
    csv_path, screen, report = rewrite_csv(library,
        lambda rows: rows[0].update(model_scored="1"))
    with pytest.raises(ValueError, match="previously scored"):
        m5.validate_candidates(report, csv_path, screen)


def test_non_novel_flag_fails(library):
    csv_path, screen, report = rewrite_csv(library,
        lambda rows: rows[0].update(passes_exact_novelty="0"))
    with pytest.raises(ValueError, match="non-novel"):
        m5.validate_candidates(report, csv_path, screen)


def test_invalid_similarity_fails(library):
    csv_path, screen, report = rewrite_csv(library,
        lambda rows: rows[0].update(max_tanimoto_to_fit="1.2"))
    with pytest.raises(ValueError, match="Tanimoto"):
        m5.validate_candidates(report, csv_path, screen)


def test_count_mismatch_fails(library):
    csv_path, screen, _, report = library
    report["counts"]["accepted"] = 1
    report["config"]["requested"] = 1
    with pytest.raises(ValueError, match="count differs"):
        m5.validate_candidates(report, csv_path, screen)


def test_partial_status_enforced(library):
    csv_path, screen, _, report = library
    report["status"] = "M5_0_PARTIAL_GENERATION_NOT_SCORED"
    with pytest.raises(ValueError, match="Partial-generation count"):
        m5.validate_candidates(report, csv_path, screen)


def test_sim_bands():
    assert m5.similarity_band(0.8) == "high_similarity_to_fit"
    assert m5.similarity_band(0.7999) == "moderate_similarity_to_fit"
    assert m5.similarity_band(0.6) == "moderate_similarity_to_fit"
    assert m5.similarity_band(0.5999) == "low_similarity_to_fit"
    with pytest.raises(ValueError, match="Invalid similarity"):
        m5.similarity_band(-0.1)


def test_smarts_review_flags():
    assert "nitro" in m5.chemistry_review_flags("O=[N+]([O-])c1ccccc1")
    assert "aldehyde" in m5.chemistry_review_flags("CCC=O")
    assert "peroxide" in m5.chemistry_review_flags("COOC")
    assert m5.chemistry_review_flags("CCO") == []


def test_inference_scores_use_exact_frozen_quantiles_and_cutoff(library):
    _, _, rows, _ = library
    rf_pred = np.array([[7.8, 7.2], [6.0, 6.4]])
    gine_pred = np.array([[7.3, 6.2], [6.3, 6.4]])
    spreads = np.array([[0.50, 0.60], [0.05, 0.10]])
    q = {
        "egfr": {"lower_bound_normalized_quantile": 1.421641002678789,
                 "two_sided_half_width": 1.408164923800408},
        "her2": {"lower_bound_normalized_quantile": 1.3957928322345863,
                 "two_sided_half_width": 1.1349800484459713},
    }
    result = m5.score_rows(rows, rf_pred, gine_pred, spreads, q, cutoff=-1.3333364463775563)
    assert len(result) == 2
    first = next(r for r in result if r["candidate_id"] == rows[0]["candidate_id"])
    assert first["egfr_ensemble_pred"] == pytest.approx(7.75)
    assert first["her2_ensemble_pred"] == pytest.approx(7.1)
    expected_lower_egfr = 7.75 - q["egfr"]["lower_bound_normalized_quantile"] * 0.5
    expected_lower_her2 = 7.1 - q["her2"]["lower_bound_normalized_quantile"] * 0.6
    assert first["egfr_lower_bound"] == pytest.approx(expected_lower_egfr)
    assert first["her2_lower_bound"] == pytest.approx(expected_lower_her2)
    assert first["pat_symmetric_lower_bound_utility"] == pytest.approx(
        min(expected_lower_egfr, expected_lower_her2) - 6,
    )
    assert first["egfr_interval_90_lo"] == pytest.approx(7.75 - 1.408164923800408)
    assert first["pat_flag_frozen_cutoff"] == 1
    assert all(r["predicted_activity_is_experimental"] == 0 for r in result)
    assert all("egfr_pic50" not in r and "her2_pic50" not in r for r in result)
    assert sorted(r["pat_rank"] for r in result) == [1, 2]
    assert result[0]["pat_symmetric_lower_bound_utility"] >= result[1]["pat_symmetric_lower_bound_utility"]
    summary = m5.summarize(result)
    assert summary["scored"] == 2
    assert sum(summary["similarity_bands"].values()) == 2


def test_negative_spread_fails(library):
    _, _, rows, _ = library
    p = np.ones((2, 2))
    sd = np.array([[-0.2, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="Unaligned"):
        m5.score_rows(rows, p, p, sd, {}, cutoff=0.0)


def test_fingerprint_schema():
    rows = [fake_candidate("CCO")]
    x = m5.fingerprint_matrix(rows)
    assert x.shape == (1, 2048)
    assert x.dtype == np.uint8
    assert set(np.unique(x)).issubset({0, 1})


def test_graph_schema_no_dummy_labels():
    pytest.importorskip("torch_geometric")
    from dual_target.data.modeling_dataset import MoleculeRecord
    from dual_target.features.molecular_graph import molecule_to_graph

    row = fake_candidate("C[C@H](O)C(=O)N")
    inference = m5.inference_graph(row)
    old = molecule_to_graph(MoleculeRecord(
        structure_id=row["candidate_id"], smiles=row["canonical_isomeric_smiles"],
        scaffold_group_id="SIM-test", egfr_mask=1, her2_mask=0,
        egfr_pic50=6.5, her2_pic50=None,
    ))
    assert "y" not in inference.keys()
    assert "y_mask" not in inference.keys()
    assert inference.x.equal(old.x)
    assert inference.edge_index.equal(old.edge_index)
    assert inference.edge_attr.equal(old.edge_attr)
    assert inference.graph_schema_version == old.graph_schema_version


def test_output_csv_has_no_experimental_labels(tmp_path, library):
    _, _, rows, _ = library
    p = np.full((2, 2), 6.5)
    sd = np.full((2, 2), 0.1)
    q = {k: {"lower_bound_normalized_quantile": 1.0,
             "two_sided_half_width": 1.0} for k in ("egfr", "her2")}
    scored = m5.score_rows(rows, p, p, sd, q, cutoff=0.0)
    path = tmp_path / "scored.csv"
    m5.write_csv(path, scored)
    with path.open(newline="", encoding="utf-8") as handle:
        csvrows = list(csv.DictReader(handle))
    assert len(csvrows) == 2
    assert "egfr_pic50" not in csvrows[0]
    assert "her2_pic50" not in csvrows[0]
    assert all(x["model_scored"] == "1" for x in csvrows)
