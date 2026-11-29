"""Synthetic tests for read-only M5.9b-2 alternate-site audit."""

import pytest

from scripts import prepare_m5_receptors as m59a
from scripts import review_m5_redocking_altlocs as check


def make_atom(serial, alt, occ, x, *, record="ATOM", resname="LEU", atom="CB"):
    line = (f"{record:<6}{serial:5d} {atom:4s}{alt:1s}{resname:3s} A{769:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{10.:6.2f}          C  ")
    return m59a.parse_atom_line(line)


def test_collects_near_alternate_and_selected_counterpart():
    a = make_atom(1, "A", 0.6, 2)
    b = make_atom(2, "B", 0.4, 4)
    ligand = [make_atom(3, "", 1, 0, record="HETATM", resname="AQ4")]
    rows = check.alternate_atom_rows([a, b], [a], ligand, "A")
    assert len(rows) == 1
    assert rows[0]["within_6A"] is True
    assert rows[0]["excluded_min_ligand_A"] == 4
    assert rows[0]["alternate_displacement_A"] == 2
    assert not rows[0]["excluded_more_occupied_than_selected"]


def test_more_occupied_excluded_is_flagged():
    a = make_atom(1, "A", 0.3, 2)
    b = make_atom(2, "B", 0.7, 4)
    ligand = [make_atom(3, "", 1, 0, record="HETATM", resname="AQ4")]
    assert check.alternate_atom_rows([a, b], [a], ligand, "A")[0]["excluded_more_occupied_than_selected"]


def test_distant_alternate_is_recorded_but_not_near():
    a = make_atom(1, "A", 0.5, 20)
    b = make_atom(2, "B", 0.5, 22)
    ligand = [make_atom(3, "", 1, 0, record="HETATM", resname="AQ4")]
    assert check.alternate_atom_rows([a, b], [a], ligand, "A")[0]["within_6A"] is False


def test_missing_selected_counterpart_recorded():
    b = make_atom(2, "B", 0.5, 4)
    ligand = [make_atom(3, "", 1, 0, record="HETATM", resname="AQ4")]
    r = check.alternate_atom_rows([b], [], ligand, "A")[0]
    assert not r["selected_counterpart_found"]
    assert r["alternate_displacement_A"] is None


def test_no_ligand_heavy_atoms_rejected():
    a = make_atom(1, "B", 0.5, 1)
    with pytest.raises(ValueError, match="heavy"):
        check.nearest_heavy(a, [])


def test_unexpected_counts_rejected(tmp_path):
    protein = tmp_path / "protein.pdb"
    lig = tmp_path / "lig.pdb"
    raw = tmp_path / "raw.pdb"
    a = make_atom(1, "", 1.0, 8)
    ligand = make_atom(2, "", 1.0, 0, record="HETATM", resname="AQ4")
    protein.write_text(a.line + "\n")
    lig.write_text(ligand.line + "\n")
    raw.write_text(a.line + "\n" + ligand.line + "\n")
    with pytest.raises(ValueError, match="counts"):
        check.inspect_target(target="egfr", raw_path=raw, protein_path=protein,
                             ligand_path=lig, prior={"alternate_location_atoms_excluded": 14,
                                                    "excluded_alternate_atoms_within_6A": 7})
