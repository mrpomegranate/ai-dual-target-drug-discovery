"""Focused tests for conservative M5.9b receptor-pocket integrity gate."""


import pytest

from scripts import audit_m5_redocking_readiness as gate
from scripts import prepare_m5_receptors as m59a


def pdb_line(record, serial, name, resname, chain, resseq, x, y, z, occ=1.0, altloc=""):
    element = name.strip()[0] if name != "CA" else "C"
    return (f"{record:<6}{serial:5d} {name:4s}{altloc:1s}{resname:3s} {chain}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{10.0:6.2f}          {element:>2s}  \n")


def test_missing_segments_merge_consecutive():
    result = gate.contiguous_missing_segments(["GLY 3", "ALA 5", "LYS 4", "SER 9"])
    assert result == [{"first": 3, "last": 5, "count": 3},
                      {"first": 9, "last": 9, "count": 1}]


def test_missing_segments_reject_duplicate():
    with pytest.raises(gate.AuditError):
        gate.contiguous_missing_segments(["GLY 3", "GLY 3"])


def test_missing_segments_reject_malformed():
    with pytest.raises(gate.AuditError):
        gate.contiguous_missing_segments(["GLY"])


def test_min_distance_and_empty():
    a = m59a.parse_atom_line(pdb_line("ATOM", 1, "C", "ALA", "A", 4, 0, 0, 0))
    b = m59a.parse_atom_line(pdb_line("HETATM", 2, "C", "AQ4", "A", 999, 3, 4, 0))
    assert gate.min_distance([a], [b]) == pytest.approx(5)
    assert gate.min_distance([], [b]) is None


def test_expected_binding_identity_rejects_swaps():
    entry = {"target": "egfr", "pdb_id": "1M17", "protein_chain": "A",
             "co_crystal_ligand": "AQ4", "selected_ligand_heavy_atoms": 29}
    assert gate.match_expected_receptor(entry) == ("1M17", "A", "AQ4", 29)
    with pytest.raises(gate.AuditError):
        gate.match_expected_receptor({**entry, "co_crystal_ligand": "03P"})


def test_report_not_frozen_blocks(tmp_path):
    with pytest.raises(gate.AuditError, match="M5.9a extraction"):
        gate.verify_files({"status": "not_finished"}, tmp_path, tmp_path)


def test_report_wrong_lineage_blocks(tmp_path):
    with pytest.raises(gate.AuditError, match="lineage"):
        gate.verify_files({"status": "M5_9A_CHAIN_EXTRACTION_COMPLETE_NOT_DOCKING_READY",
                           "potency_labels_parsed": False, "models_or_candidates_modified": False,
                           "safe_to_claim_validated_docking": False,
                           "prior_provenance": {"curated_dataset_sha256": "bad"}}, tmp_path, tmp_path)


def test_software_inventory_does_not_call_dock():
    inv = gate.environment_inventory()
    assert "vina" in inv["executables_on_path"]
    assert "meeko" in inv["python_packages_importable"]


def test_inspect_finds_near_missing_flank(tmp_path):
    entry = {"target": "egfr", "pdb_id": "1M17", "protein_chain": "A",
             "co_crystal_ligand": "AQ4", "selected_ligand_heavy_atoms": 29,
             "protein_atoms_written": 8, "missing_residues_reported_by_depositors": ["GLY 6", "LEU 7"],
             "zero_occupancy_protein_atoms": 0, "protein_altloc_atoms_excluded": 0,
             "zero_occupancy_protein_atoms_within_6A": [],
             "pocket_residues_within_4A": ["ALA 5"], "waters_within_4A": 0}
    protein = tmp_path / "protein.pdb"
    lines = []
    for resid, x in ((5, 0), (8, 6)):
        for i, name in enumerate(("N", "CA", "C", "O")):
            lines.append(pdb_line("ATOM", len(lines) + 1, name, "ALA", "A", resid,
                                  x + i * 0.01, 0, 0))
    protein.write_text("".join(lines) + "END\n", encoding="ascii")
    lig = tmp_path / "lig.pdb"
    lig.write_text("".join(pdb_line("HETATM", 100 + i, "C", "AQ4", "A", 999,
                                    1 + 0.01 * i, 0, 0) for i in range(29)), encoding="ascii")
    raw = tmp_path / "raw.pdb"
    raw.write_text(protein.read_text() + lig.read_text(), encoding="ascii")
    result = gate.inspect_receptor(entry, raw, protein, lig)
    assert result["missing_segments_near_ligand_by_flank"] == 1
    assert result["missing_pocket_residue_backbone"] == []
    assert not result["docking_ready"]


def test_preflight_rejects_changed_raw_file(tmp_path):
    # Source integrity is essential; mismatched raw PDB cannot pass.
    raw = tmp_path / "1M17.pdb"
    raw.write_text("changed")
    entry = {"target": "egfr", "pdb_id": "1M17", "protein_chain": "A",
             "co_crystal_ligand": "AQ4", "selected_ligand_heavy_atoms": 29,
             "source_raw": {"sha256": gate.EXPECTED_RAW["1M17"]}}
    with pytest.raises(gate.AuditError, match="Source PDB"):
        gate.verify_files({"status": "M5_9A_CHAIN_EXTRACTION_COMPLETE_NOT_DOCKING_READY",
                           "potency_labels_parsed": False, "models_or_candidates_modified": False,
                           "safe_to_claim_validated_docking": False,
                           "prior_provenance": {"curated_dataset_sha256": m59a.EXPECTED_DATASET,
                                                "m4_screening_sha256": m59a.EXPECTED_M4_SCREENING,
                                                "shortlist_sha256": m59a.EXPECTED_SHORTLIST},
                           "receptors": [entry, {"target": "her2"}]}, tmp_path, tmp_path)
