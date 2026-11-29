"""Read-only receptor audit; no preparation or docking."""
import argparse
import csv
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import gemmi

BASE = Path('data/structures')
EXTRACT = BASE / 'm5_9a/extracted'
INPUTS = {
    'egfr_a': (EXTRACT / '1M17_chainA_protein_only.pdb', EXTRACT / '1M17_chainA_AQ4_reference.pdb'),
    'egfr_b': (BASE / 'm5_9b3/1M17_chainA_altB_coordinate_only.pdb', EXTRACT / '1M17_chainA_AQ4_reference.pdb'),
    'her2': (EXTRACT / '3RCD_chainA_protein_only.pdb', EXTRACT / '3RCD_chainA_03P_reference.pdb'),
}
BACKBONE = {'N', 'CA', 'C', 'O'}
SIDE = dict(line.split(':') for line in '''ALA:CB
ARG:CB CG CD NE CZ NH1 NH2
ASN:CB CG OD1 ND2
ASP:CB CG OD1 OD2
CYS:CB SG
GLN:CB CG CD OE1 NE2
GLU:CB CG CD OE1 OE2
GLY:
HIS:CB CG ND1 CD2 CE1 NE2
ILE:CB CG1 CG2 CD1
LEU:CB CG CD1 CD2
LYS:CB CG CD CE NZ
MET:CB CG SD CE
PHE:CB CG CD1 CD2 CE1 CE2 CZ
PRO:CB CG CD
SER:CB OG
THR:CB OG1 CG2
TRP:CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2
TYR:CB CG CD1 CD2 CE1 CE2 CZ OH
VAL:CB CG1 CG2'''.splitlines())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def heavy(residue):
    return [a for a in residue if not a.element.is_hydrogen]


def distance(atoms, ligand):
    return min((a.pos.dist(b.pos) for a in atoms for b in ligand), default=None)


def expected(name):
    return BACKBONE | set(SIDE[name].split()) if name in SIDE else None


def audit(receptor, reference, label):
    structure = gemmi.read_structure(str(receptor))
    ref = gemmi.read_structure(str(reference))
    if len(structure) != 1 or len(ref) != 1:
        raise ValueError('Expected exactly one model per input')
    if len(structure[0]) != 1 or structure[0][0].name != 'A':
        raise ValueError('Expected exactly chain A in receptor')
    ligand = [a for c in ref[0] for r in c for a in heavy(r)]
    if not ligand:
        raise ValueError('Empty reference ligand')
    residues = list(structure[0][0])
    if not residues:
        raise ValueError('Empty receptor')
    rows, occupancy, breaks = [], [], []
    for r in residues:
        atoms = heavy(r)
        names = {a.name for a in atoms}
        supported = {a.name for a in atoms if a.occ > 0}
        exp = expected(r.name)
        key = {'receptor': label, 'residue': str(r.seqid), 'resname': r.name}
        missing = sorted(exp - names) if exp is not None else []
        unsupported = sorted(exp - supported) if exp is not None else []
        extra = sorted(names - exp - {'OXT'}) if exp is not None else []
        rows.append({**key, 'standard_residue': exp is not None,
                     'missing_atoms': ';'.join(missing),
                     'missing_or_zero_occupancy': ';'.join(unsupported),
                     'extra_atoms': ';'.join(extra),
                     'duplicate_atom_names': len(names) != len(atoms),
                     'min_ligand_distance_A': distance(atoms, ligand)})
        for a in atoms:
            if a.occ != 1.0:
                occupancy.append({**key, 'atom': a.name, 'occupancy': a.occ,
                                  'min_ligand_distance_A': distance([a], ligand)})
    for left, right in pairwise(residues):
        c = [a for a in heavy(left) if a.name == 'C' and a.occ > 0]
        n = [a for a in heavy(right) if a.name == 'N' and a.occ > 0]
        bond = c[0].pos.dist(n[0].pos) if len(c) == len(n) == 1 else None
        gap = right.seqid.num - left.seqid.num > 1
        geometric = bond is None or not 1.1 <= bond <= 1.8
        if gap or geometric:
            breaks.append({'receptor': label, 'left': str(left.seqid),
                           'right': str(right.seqid), 'numbering_gap': gap,
                           'C_N_distance_A': bond, 'geometry_flag': geometric,
                           'min_flank_ligand_distance_A': distance(heavy(left)+heavy(right), ligand)})
    return rows, occupancy, breaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['preflight', 'build'], required=True)
    args = parser.parse_args()
    sources = {str(p): digest(p) for pair in INPUTS.values() for p in pair}
    # Verify frozen evidence before inspecting the receptors.
    prior = json.loads(Path('reports/milestones/M5_9b3_egfr_altloc_variant_audit.json').read_text())
    for key, path in [('original_A_extract_sha256', INPUTS['egfr_a'][0])]:
        if digest(path) != prior['source'][key]:
            raise ValueError(f'Frozen input changed: {path}')
    if digest(INPUTS['egfr_b'][0]) != prior['output_pdb_sha256']:
        raise ValueError('Frozen alternate B changed')
    all_rows, all_occ, all_breaks = [], [], []
    summaries = {}
    for name, (p, q) in INPUTS.items():
        rows, occ, breaks = audit(p, q, name)
        all_rows.extend(rows)
        all_occ.extend(occ)
        all_breaks.extend(breaks)
        summaries[name] = {'residues': len(rows),
                           'incomplete_residues': sum(bool(r['missing_atoms']) for r in rows),
                           'unsupported_residues': sum(bool(r['missing_or_zero_occupancy']) for r in rows),
                           'nonstandard_residues': sum(not r['standard_residue'] for r in rows),
                           'zero_occupancy_atoms': sum(a['occupancy'] == 0 for a in occ),
                           'nonunit_occupancy_atoms': len(occ), 'chain_flags': len(breaks)}
    if any(digest(Path(p)) != h for p, h in sources.items()):
        raise RuntimeError('Input changed during audit')
    report = {'status': 'M5_9B4C1_AUDITED_NOT_DOCKING_READY', 'gemmi': gemmi.__version__,
              'source_sha256': sources, 'receptors': summaries, 'coordinates_modified': False,
              'protonation_performed': False, 'docking_performed': False,
              'manual_review_required': True, 'peptide_distance_flag_range_A': [1.1, 1.8]}
    if args.mode == 'build':
        out = Path('reports/milestones')
        out.mkdir(parents=True, exist_ok=True)
        for filename, records, fields in [
            ('residue_completeness', all_rows, ['receptor','residue','resname','standard_residue','missing_atoms','missing_or_zero_occupancy','extra_atoms','duplicate_atom_names','min_ligand_distance_A']),
            ('occupancy_atoms', all_occ, ['receptor','residue','resname','atom','occupancy','min_ligand_distance_A']),
            ('zero_occupancy_atoms', [a for a in all_occ if a['occupancy']==0], ['receptor','residue','resname','atom','occupancy','min_ligand_distance_A']),
            ('chain_breaks', all_breaks, ['receptor','left','right','numbering_gap','C_N_distance_A','geometry_flag','min_flank_ligand_distance_A']),
        ]:
            with (out / f'M5_9b4c1_{filename}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        (out / 'M5_9b4c1_receptor_residue_completeness.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
