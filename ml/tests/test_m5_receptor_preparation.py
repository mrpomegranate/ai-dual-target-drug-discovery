"""Synthetic-only M5.9a tests; no RCSB network access or potency data."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import prepare_m5_receptors as m5


def atom_line(rec, serial, name, res, chain, num, x, y, z,
              elem="C", *, alt=" ", occupancy=1.0):
    return (f"{rec:<6s}{serial:5d} {name:4s}{alt}{res:3s} {chain}{num:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{20.00:6.2f}          "
            f"{elem:>2s}  ")


def fixture_pdb(pdb_id="TEST", chain="A", ligand="XYZ", lig_num=999,
                alt=" ", include_water=True):
    rows = [
        "HEADER    SYNTHETIC RECEPTOR".ljust(62) + pdb_id,
        "REMARK   2 RESOLUTION.    2.60 ANGSTROMS.",
        "REMARK 465     GLY A  701",
        atom_line("ATOM", 1, "CA", "ALA", chain, 700, 0, 0, 0),
        atom_line("ATOM", 2, "CB", "ALA", chain, 700, 0, 2, 0),
        atom_line("ATOM", 3, "CA", "GLY", chain, 702, 2, 1, 0),
        atom_line("ATOM", 4, "CA", "LEU", "B", 702, 2, 1, 0),
        atom_line("HETATM", 5, "C1", ligand, chain, lig_num, 1, 0, 0, alt=alt),
        atom_line("HETATM", 6, "N1", ligand, chain, lig_num, 1, 1, 0, elem="N"),
        "CONECT    5    6",
    ]
    if include_water:
        rows.append(atom_line("HETATM", 7, "O", "HOH", chain, 101, 1, 2, 0, elem="O"))
    return "\n".join(rows) + "\n"


def spec():
    return m5.ReceptorSpec("egfr", "TEST", "A", "XYZ", 999, 2, 2.6)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_atom_parse_fixed_width():
    atom = m5.parse_atom_line(atom_line("HETATM", 5, "N1", "XYZ", "A", 999,
                                             1, 2, 3, elem="N", occupancy=0.5))
    assert (atom.serial, atom.resname, atom.chain, atom.resseq) == (5, "XYZ", "A", 999)
    assert atom.element == "N"
    assert atom.occupancy == 0.5
    assert atom.coord == (1.0, 2.0, 3.0)


def test_invalid_atom_line_fails():
    with pytest.raises(m5.AuditError):
        m5.parse_atom_line("ATOM  ")


def test_wrong_pdb_id_rejected():
    with pytest.raises(m5.AuditError, match="header ID"):
        m5.parse_pdb(fixture_pdb(), "WRNG")


def test_resolution_mismatch_rejected():
    with pytest.raises(m5.AuditError, match="resolution"):
        m5.analyze_structure(fixture_pdb(), m5.ReceptorSpec("egfr", "TEST", "A", "XYZ", 999, 2, 3.21))


def test_chain_and_ligand_extraction_preserves_coordinates():
    report, outputs = m5.analyze_structure(fixture_pdb(), spec())
    assert report["protein_atoms_written"] == 3
    assert report["selected_ligand_heavy_atoms"] == 2
    assert report["protein_residues_observed"] == 2
    assert report["missing_residues_reported_by_depositors"] == ["GLY 701"]
    assert report["pocket_residues_within_4A"] == ["ALA 700", "GLY 702"]
    assert report["waters_within_4A"] == 1
    assert report["ligand_copies_in_original_asymmetric_unit"] == ["A:999"]
    assert "ALA" in outputs["protein"]
    assert "GLY" in outputs["protein"]
    assert "HOH" not in outputs["protein"]
    assert "HETATM" not in outputs["protein"]
    assert "CONECT    5    6" in outputs["ligand"]
    assert "ATOM" not in outputs["ligand"]
    assert not report["docking_ready"] and report["manual_review_required"]


def test_alternate_ligand_rejected():
    with pytest.raises(m5.AuditError, match="altloc"):
        m5.analyze_structure(fixture_pdb(alt="B"), spec())


def test_protein_altloc_b_logged():
    pdb = fixture_pdb().replace(atom_line("ATOM", 3, "CA", "GLY", "A", 702, 2, 1, 0),
                                atom_line("ATOM", 3, "CA", "GLY", "A", 702, 2, 1, 0, alt="B"))
    report, _ = m5.analyze_structure(pdb, spec())
    assert report["protein_altloc_atoms_excluded"] == 1


def test_zero_occupancy_retained_but_flagged():
    pdb = fixture_pdb().replace(atom_line("ATOM", 1, "CA", "ALA", "A", 700, 0, 0, 0),
                                atom_line("ATOM", 1, "CA", "ALA", "A", 700, 0, 0, 0, occupancy=0.0))
    report, extracted = m5.analyze_structure(pdb, spec())
    assert report["zero_occupancy_protein_atoms"] == 1
    assert report["zero_occupancy_protein_atoms_within_6A"] == ["ALA 700 CA"]
    assert "0.00" in extracted["protein"]


def test_reference_ligand_heavy_atom_count_enforced():
    with pytest.raises(m5.AuditError, match="heavy atom count"):
        m5.analyze_structure(fixture_pdb(), m5.ReceptorSpec("egfr", "TEST", "A", "XYZ", 999, 3, 2.6))


def test_other_chain_cannot_leak_into_receptor():
    report, extracted = m5.analyze_structure(fixture_pdb(), spec())
    assert " B 702" not in extracted["protein"]
    assert report["protein_atoms_written"] == 3


def test_box_center_and_size():
    report, _ = m5.analyze_structure(fixture_pdb(), spec())
    box = report["proposed_vina_box_angstrom"]
    assert (box["center_x"], box["center_y"], box["center_z"]) == (1, 0.5, 0)
    assert box["size_x"] == box["size_y"] == box["size_z"] == 24


def fake_frozen_evidence(tmp_path):
    m4 = tmp_path / "m4.json"
    m4.write_text(json.dumps({"status": "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN"}))
    csv = tmp_path / "m5.csv"
    sdf = tmp_path / "m5.sdf"
    csv.write_text("test,1\n")
    sdf.write_text("test sdf\n")
    report = {
        "status": "M5_8_STRUCTURAL_CHARACTERIZATION_COMPLETE_NOT_DOCKING",
        "experimental_potency_parsed": False,
        "no_model_training_or_reranking": True,
        "summary": {"candidates": 20},
        "input_provenance": {
            "curated_dataset_sha256": m5.EXPECTED_DATASET,
            "shortlist_sha256": m5.EXPECTED_SHORTLIST,
            "m4_screening_sha256": m5.EXPECTED_M4_SCREENING,
        },
        "output_hashes": {"csv": sha(csv), "sdf": sha(sdf)},
    }
    return report, csv, sdf, m4


def test_m58_mismatched_csv_rejected(tmp_path):
    report, csv, sdf, m4 = fake_frozen_evidence(tmp_path)
    reportfile = tmp_path / "report.json"
    reportfile.write_text(json.dumps(report))
    csv.write_text("modified")
    with pytest.raises(m5.AuditError, match="CSV missing or modified"):
        m5.validate_m58(reportfile, csv, sdf, m4)


def test_m58_wrong_lineage_rejected(tmp_path):
    report, csv, sdf, m4 = fake_frozen_evidence(tmp_path)
    report["input_provenance"]["shortlist_sha256"] = "wrong"
    reportfile = tmp_path / "report.json"
    reportfile.write_text(json.dumps(report))
    with pytest.raises(m5.AuditError, match="lineage"):
        m5.validate_m58(reportfile, csv, sdf, m4)


def test_m58_no_potency_read_or_network_for_preflight(tmp_path, monkeypatch):
    # A synthetic freeze can be checked after mocking the expected hash, without
    # looking at the CSV data or calling the network.
    report, csv, sdf, m4 = fake_frozen_evidence(tmp_path)
    monkeypatch.setattr(m5, "EXPECTED_M4_SCREENING", sha(m4))
    report["input_provenance"]["m4_screening_sha256"] = sha(m4)
    reportfile = tmp_path / "report.json"
    reportfile.write_text(json.dumps(report))
    def deny_network(*args, **kwargs):
        raise AssertionError("Network used during preflight")
    monkeypatch.setattr(m5, "urlopen", deny_network)
    provenance = m5.validate_m58(reportfile, csv, sdf, m4)
    assert provenance["m58_csv_sha256"] == sha(csv)


def test_prepare_refuses_overwrite(tmp_path, monkeypatch):
    s = spec()
    monkeypatch.setattr(m5, "RECEPTORS", (s,))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "TEST.pdb").write_text(fixture_pdb())
    prepared = tmp_path / "prepared"
    report = tmp_path / "report.json"
    first = m5.prepare(raw, prepared, report, {"fake_provenance": "test"})
    assert first["status"] == "M5_9A_CHAIN_EXTRACTION_COMPLETE_NOT_DOCKING_READY"
    assert first["receptors"][0]["source_raw"]["sha256"] == sha(raw / "TEST.pdb")
    assert sha(prepared / "TEST_chainA_protein_only.pdb") == first["receptors"][0]["output_files"]["protein"]["sha256"]
    with pytest.raises(FileExistsError):
        m5.prepare(raw, prepared, report, {"fake_provenance": "test"})


def test_prepare_missing_raw_file(tmp_path, monkeypatch):
    monkeypatch.setattr(m5, "RECEPTORS", (spec(),))
    with pytest.raises(FileNotFoundError):
        m5.prepare(tmp_path / "missing", tmp_path / "prepared", tmp_path / "report.json", {})


def test_fetch_existing_does_not_call_network(tmp_path, monkeypatch):
    monkeypatch.setattr(m5, "RECEPTORS", (spec(),))
    (tmp_path / "TEST.pdb").write_text(fixture_pdb())
    monkeypatch.setattr(m5, "urlopen", lambda *args, **kwargs: pytest.fail("Unexpected network"))
    output = m5.fetch_raw(tmp_path)
    assert output["TEST"]["source"] == "existing_local_file"


def test_parse_missing_residues_does_not_infer_unlisted_gaps():
    assert m5.parse_missing_residues(fixture_pdb().splitlines(), "A") == ["GLY 701"]
