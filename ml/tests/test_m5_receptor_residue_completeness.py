from scripts.audit_m5_receptor_residue_completeness import audit, expected


def test_expected_cysteine():
    assert expected('CYS') == {'N', 'CA', 'C', 'O', 'CB', 'SG'}


def test_glycine():
    assert expected('GLY') == {'N', 'CA', 'C', 'O'}


def test_unknown():
    assert expected('UNK') is None


def test_occupancy_and_missing(tmp_path):
    p = tmp_path / 'protein.pdb'
    q = tmp_path / 'ligand.pdb'
    p.write_text('ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00 20.00           N  \nATOM      2  SG  CYS A   1       2.000   0.000   0.000  0.00 20.00           S  \nEND\n')
    q.write_text('HETATM    1  C1  LIG A   2       3.000   0.000   0.000  1.00 20.00           C  \nEND\n')
    rows, occ, breaks = audit(p, q, 'test')
    assert 'SG' not in rows[0]['missing_atoms'].split(';')
    assert 'SG' in rows[0]['missing_or_zero_occupancy'].split(';')
    assert occ[0]['min_ligand_distance_A'] == 1.0
    assert not breaks
