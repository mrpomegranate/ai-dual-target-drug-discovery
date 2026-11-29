"""Convert frozen M5.10 conformers to Meeko PDBQT; audit before publishing."""
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from prepare_m5_candidate_conformers import state_identity, validate

ROOT = Path('reports/milestones')
SOURCE = ROOT / 'M5_10a3_conformers'
MANIFEST = SOURCE / 'conformer_manifest.json'
OUT = ROOT / 'M5_10a4_pdbqt'
EXPECTED_HASH = '66b398764c8854c4144e537cda18d6e621df65846d45bc04aea504ffcf8aa6c6'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_mapping(lines, prefix):
    mapping = {}
    for line in lines:
        if line.startswith(prefix):
            vals = list(map(int, line[len(prefix):].split()))
            require(len(vals) % 2 == 0, f'Odd mapping: {prefix}')
            for a, b in zip(vals[::2], vals[1::2]):
                require(a > 0 and b > 0 and a not in mapping, 'Invalid mapping index')
                mapping[a] = b
    require(mapping and len(set(mapping.values())) == len(mapping), f'Invalid {prefix}')
    return mapping


def audit(path, mol, expected):
    lines = path.read_text(encoding='utf-8').splitlines()
    atoms = {}
    root_count = endroot_count = 0
    root_open = False
    stack, branches = [], []
    torsions = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            serial = int(line[6:11])
            require(serial > 0 and serial not in atoms, 'Duplicate or invalid atom serial')
            xyz = np.array([float(line[i:i+8]) for i in (30, 38, 46)])
            q = float(line[70:76])
            typ = line[77:].strip()
            require(np.isfinite(xyz).all() and math.isfinite(q) and typ, 'Invalid atom data')
            require(root_open or stack, 'Atom outside torsion tree')
            atoms[serial] = (xyz, q, typ)
        elif line.strip() == 'ROOT':
            require(root_count == 0 and not stack, 'Unexpected ROOT')
            root_count += 1
            root_open = True
        elif line.strip() == 'ENDROOT':
            require(root_open, 'Unexpected ENDROOT')
            root_open = False
            endroot_count += 1
        elif line.startswith('BRANCH '):
            pair = tuple(map(int, line.split()[1:]))
            require(len(pair) == 2 and not root_open and endroot_count == 1, 'Invalid BRANCH')
            require(pair[0] in atoms and pair[1] not in atoms, 'Invalid branch connection')
            stack.append(pair)
            branches.append(pair)
        elif line.startswith('ENDBRANCH '):
            pair = tuple(map(int, line.split()[1:]))
            require(stack and stack[-1] == pair and pair[1] in atoms, 'Unbalanced branch')
            stack.pop()
        elif line.startswith('TORSDOF '):
            torsions.append(int(line.split()[1]))
    require(root_count == endroot_count == 1 and not stack and not root_open, 'Incomplete tree')
    require(len(torsions) == 1 and torsions[0] == len(branches), 'TORSDOF mismatch')
    require(atoms, 'Empty PDBQT')
    mapping = read_mapping(lines, 'REMARK INDEX MAP ')
    smap = read_mapping(lines, 'REMARK SMILES IDX ')
    require(set(mapping.values()) == set(atoms), 'Incomplete input mapping')
    require(max(mapping) <= mol.GetNumAtoms(), 'Input mapping out of range')
    heavy = {a.GetIdx()+1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    require(heavy <= mapping.keys(), 'Lost heavy atoms')
    heavy_serials = {serial for serial, (_, _, typ) in atoms.items() if typ not in ('H', 'HD', 'HS')}
    require({mapping[i] for i in heavy} == heavy_serials, 'Heavy atom mapping mismatch')
    require(set(smap.values()) == heavy_serials, 'SMILES heavy mapping mismatch')
    smiles = [line.split(maxsplit=2)[2] for line in lines if line.startswith('REMARK SMILES ') and not line.startswith('REMARK SMILES IDX ')]
    require(len(smiles) == 1, 'Missing/duplicate SMILES')
    graph = Chem.MolFromSmiles(smiles[0])
    require(graph is not None and state_identity(graph) == state_identity(expected), 'Chemical state changed')
    require(set(smap) == set(range(1, graph.GetNumAtoms()+1)), 'SMILES map incomplete')
    reverse = {serial: i-1 for i, serial in mapping.items()}
    graph_to_input = {i-1: reverse[serial] for i, serial in smap.items()}
    types = {'A': 6, 'C': 6, 'N': 7, 'NA': 7, 'OA': 8, 'O': 8,
             'S': 16, 'SA': 16, 'F': 9, 'Cl': 17, 'Br': 35, 'I': 53,
             'P': 15, 'H': 1, 'HD': 1, 'HS': 1}
    for i, serial in mapping.items():
        require(types.get(atoms[serial][2]) == mol.GetAtomWithIdx(i-1).GetAtomicNum(), 'Docking atom type/element mismatch')
    for atom in graph.GetAtoms():
        original = mol.GetAtomWithIdx(graph_to_input[atom.GetIdx()])
        require(atom.GetAtomicNum() == original.GetAtomicNum() and atom.GetFormalCharge() == original.GetFormalCharge(), 'Mapped graph atom mismatch')
    graph_bonds = {tuple(sorted((graph_to_input[b.GetBeginAtomIdx()], graph_to_input[b.GetEndAtomIdx()]))): b.GetBondType() for b in graph.GetBonds()}
    input_bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b.GetBondType() for b in mol.GetBonds() if b.GetBeginAtom().GetAtomicNum()>1 and b.GetEndAtom().GetAtomicNum()>1}
    require(graph_bonds == input_bonds, 'Mapped heavy bond graph mismatch')
    coords = mol.GetConformer().GetPositions()
    max_delta = max(float(np.linalg.norm(coords[i-1] - atoms[j][0])) for i, j in mapping.items())
    charge = sum(a[1] for a in atoms.values())
    formal = Chem.GetFormalCharge(expected)
    require(max_delta < 0.001, f'Coordinate displacement {max_delta}')
    require(abs(charge-formal) < 0.05, f'Charge sum {charge} vs formal {formal}')
    return dict(heavy_atoms=len(heavy), docking_atoms=len(atoms), mapped_atoms=len(mapping),
                retained_hydrogens=len(atoms)-len(heavy), max_displacement_angstrom=max_delta,
                partial_charge_sum=charge, torsdof=torsions[0], atom_types=dict(Counter(a[2] for a in atoms.values())))


def main():
    require(not OUT.exists(), f'Refusing to overwrite {OUT}')
    require(sha(MANIFEST) == EXPECTED_HASH, 'Conformer manifest hash mismatch')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    require(manifest['status'] == 'CONFORMERS_PREPARED_PDBQT_PENDING', 'Unexpected manifest status')
    rows = manifest['records']
    require(len(rows) == len({r['state_id'] for r in rows}) == 43, 'Unexpected states')
    require(Counter(r['formal_charge'] for r in rows) == {0:19, 1:20, 2:4}, 'Unexpected charges')
    require(sum(r['baseline'] for r in rows) == 20, 'Unexpected baseline count')
    require(sha(SOURCE / manifest['combined_sdf']) == manifest['combined_sha256'], 'Combined SDF changed')
    for p, digest in manifest['inputs'].items():
        require(sha(Path(p)) == digest, f'Prior input changed: {p}')
    require(version('meeko') == '0.8.0', 'Unexpected Meeko version')
    require(rdBase.rdkitVersion == manifest['rdkit_version'], 'RDKit version changed')
    records = []
    with tempfile.TemporaryDirectory(prefix='m5_10a4_', dir=ROOT) as tmp:
        staging = Path(tmp) / 'pdbqt'
        (staging / 'states').mkdir(parents=True)
        (staging / 'logs').mkdir()
        for row in rows:
            sid = row['state_id']
            require(all(c.isalnum() or c in '-_' for c in sid), 'Unsafe state ID')
            source = SOURCE / row['sdf']
            require(sha(source) == row['sha256'], f'SDF hash mismatch: {sid}')
            mols = list(Chem.SDMolSupplier(str(source), removeHs=False, sanitize=True))
            require(len(mols) == 1 and mols[0] is not None, 'Invalid source SDF')
            mol = mols[0]
            expected = Chem.MolFromSmiles(row['state_smiles'])
            validate(mol, expected)
            require(mol.GetProp('_Name') == sid, 'State ID mismatch')
            rel = Path('states') / f'{sid}.pdbqt'
            logrel = Path('logs') / f'{sid}.log'
            path = staging / rel
            cmd = [sys.executable, '-m', 'meeko.cli.mk_prepare_ligand', '-i', str(source), '-o', str(path), '--add_index_map']
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            (staging / logrel).write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
            require(result.returncode == 0 and path.is_file(), f'Meeko failed for {sid}: {result.stdout}\n{result.stderr}')
            try:
                metrics = audit(path, mol, expected)
            except Exception as exc:
                raise RuntimeError(f'Integrity audit failed for {sid}: {exc}') from exc
            records.append({**row, **metrics, 'source_sdf_sha256': row['sha256'],
                            'pdbqt': rel.as_posix(), 'pdbqt_sha256': sha(path),
                            'log': logrel.as_posix(), 'log_sha256': sha(staging / logrel)})
            print(f"Candidate {row['shortlist_index']:02d} | {sid[-16:]} | charge {row['formal_charge']:+d} | atoms {metrics['docking_atoms']} | torsions {metrics['torsdof']} | PASS", flush=True)
        require(sha(MANIFEST) == EXPECTED_HASH, 'Manifest changed during run')
        for row in rows:
            require(sha(SOURCE / row['sdf']) == row['sha256'], 'Source changed during run')
        report = dict(status='PDBQT_PREPARED_AND_AUDITED_DOCKING_PENDING',
                      conformer_manifest_sha256=EXPECTED_HASH, meeko_version=version('meeko'),
                      rdkit_version=rdBase.rdkitVersion, state_count=len(records),
                      charge_counts=dict(Counter(r['formal_charge'] for r in records)),
                      parameters={'add_index_map': True, 'meeko_other_settings': 'default', 'coordinate_tolerance_angstrom':0.001, 'charge_tolerance_e':0.05},
                      records=records, limitations=['Structural and format checks only; not experimental validation.', 'Default Meeko typing and charge model.', 'Enumerated protonation states are exploratory.'])
        (staging / 'pdbqt_manifest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        require(not OUT.exists(), 'Output appeared during preparation')
        staging.rename(OUT)
    print('Validated PDBQT states:', len(records))
    print('Charge counts:', dict(Counter(r['formal_charge'] for r in records)))
    print('Manifest:', OUT / 'pdbqt_manifest.json')
    print('SHA256:', sha(OUT / 'pdbqt_manifest.json'))
    print('PDBQT PREPARATION AND INTEGRITY AUDIT COMPLETE; DOCKING PENDING')


if __name__ == '__main__':
    main()
