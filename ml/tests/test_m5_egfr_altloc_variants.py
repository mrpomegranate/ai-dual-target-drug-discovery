"""Synthetic tests; no external PDB, docking engine or model needed."""
from dataclasses import replace

import pytest

from scripts import prepare_m5_egfr_altloc_variants as m
from scripts import prepare_m5_receptors as pdb
from scripts.audit_m5_redocking_readiness import AuditError


def line(serial, name, alt, resname="CYS", resseq=751, x=0.0, occ=0.5):
    return (f"ATOM  {serial:5d} {name:4s}{alt}{resname:3s} A{resseq:4d}    "
            f"{x:8.3f}{0.:8.3f}{0.:8.3f}{occ:6.2f}{20.:6.2f}          "
            f"{name.strip()[0]:>2s}")


def fixture():
    a = pdb.parse_atom_line(line(1, "SG", "A", x=1))
    b = pdb.parse_atom_line(line(2, "SG", "B", x=3))
    asp_a = pdb.parse_atom_line(line(3, "OD1", "A", "ASP", 831, x=2))
    asp_b = pdb.parse_atom_line(line(4, "OD1", "B", "ASP", 831, x=4))
    common = pdb.parse_atom_line(line(5, "N", " ", "CYS", 751, x=10, occ=1.0))
    return [a, asp_a, common], [a, b, asp_a, asp_b, common]


def test_complete_swap_keeps_ids_and_other_atoms():
    original, raw = fixture()
    out, changes = m.make_variant_b(original, raw, m.EXPECTED_ALTLOC_RESIDUES)
    parsed = [pdb.parse_atom_line(x) for x in out]
    assert [x.coord[0] for x in parsed] == [3, 4, 10]
    assert [x.serial for x in parsed] == [1, 3, 5]
    assert len(changes) == 2
    assert parsed[0].altloc == " "
    assert parsed[0].occupancy == 0.5
    assert out[-1] == original[-1].line


def test_missing_alt_b_rejected():
    original, raw = fixture()
    raw = [a for a in raw if not (a.resseq == 831 and a.altloc == "B")]
    with pytest.raises(AuditError, match="Incomplete A/B"):
        m.make_variant_b(original, raw, m.EXPECTED_ALTLOC_RESIDUES)


def test_mismatched_occupancy_rejected():
    original, raw = fixture()
    raw = [replace(a, occupancy=0.7) if a.resseq == 751 and a.altloc == "B" else a for a in raw]
    with pytest.raises(AuditError, match="occupancy mismatch"):
        m.make_variant_b(original, raw, m.EXPECTED_ALTLOC_RESIDUES)


def test_missing_selected_counterpart_rejected():
    original, raw = fixture()
    with pytest.raises(AuditError, match="absent from frozen A extract"):
        m.make_variant_b([a for a in original if a.resseq != 831], raw, m.EXPECTED_ALTLOC_RESIDUES)


def test_does_not_silently_add_unlisted_residue():
    original, raw = fixture()
    with pytest.raises(AuditError, match="Missing or unexpected"):
        m.make_variant_b(original, raw, {("CYS", 751, " ")})


def test_duplicate_selected_id_rejected():
    original, raw = fixture()
    with pytest.raises(AuditError, match="Duplicate atom"):
        m.make_variant_b(original + [original[0]], raw, m.EXPECTED_ALTLOC_RESIDUES)
