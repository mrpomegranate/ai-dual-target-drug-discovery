"""Evaluate frozen M5.9c redocking poses in the original receptor frame."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Geometry import Point3D

RUN = Path('reports/milestones/M5_9c3_redocking')
OUT = Path('reports/milestones/M5_9c4_rmsd')
MAX_MATCHES = 100000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def parse_atoms(lines):
    atoms = {}
    for line in lines:
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        serial = int(line[6:11])
        require(serial not in atoms, f'Duplicate atom serial {serial}')
        xyz = np.array([float(line[i:i+8]) for i in (30, 38, 46)])
        require(np.isfinite(xyz).all(), 'Nonfinite coordinates')
        atoms[serial] = (line[12:16].strip(), line[77:].strip(), xyz)
    require(bool(atoms), 'No atoms parsed')
    return atoms


def ligand_mapping(lines):
    smiles = [s.split(maxsplit=2)[2] for s in lines
              if s.startswith('REMARK SMILES ') and not s.startswith('REMARK SMILES IDX ')]
    require(len(smiles) == 1, 'Expected one ligand SMILES record')
    mol = Chem.MolFromSmiles(smiles[0])
    require(mol is not None, 'Invalid Meeko SMILES')
    mapping = {}
    for line in lines:
        if line.startswith('REMARK SMILES IDX '):
            values = list(map(int, line.split()[3:]))
            require(len(values) % 2 == 0, 'Odd SMILES IDX record')
            for i, j in zip(values[::2], values[1::2]):
                require(i not in mapping, 'Duplicate SMILES atom index')
                mapping[i] = j
    require(set(mapping) == set(range(1, mol.GetNumAtoms()+1)), 'Incomplete heavy atom map')
    require(len(set(mapping.values())) == len(mapping), 'Nonunique serial mapping')
    require(all(a.GetAtomicNum() > 1 for a in mol.GetAtoms()), 'Unexpected explicit hydrogen in SMILES')
    return mol, mapping


def parse_models(lines):
    models = []
    current = None
    for line in lines:
        if line.startswith('MODEL'):
            require(current is None, 'Nested MODEL')
            rank = int(line.split()[1])
            current = []
        elif line.startswith('ENDMDL'):
            require(current is not None, 'Unexpected ENDMDL')
            require(rank == len(models)+1, 'Nonconsecutive model ranks')
            models.append((rank, current))
            current = None
        elif current is not None:
            current.append(line)
        elif line.startswith(('ATOM  ', 'HETATM', 'REMARK VINA RESULT:')):
            raise RuntimeError('Pose data outside MODEL')
    require(current is None and bool(models), 'Incomplete or missing MODEL records')
    return models


def symmetry_maps(ref, probe):
    require(ref.GetNumAtoms() == probe.GetNumAtoms(), 'Heavy atom counts differ')
    require(ref.GetNumBonds() == probe.GetNumBonds(), 'Bond counts differ')
    require(Chem.MolToSmiles(ref) == Chem.MolToSmiles(probe), 'Chemical graphs differ')
    matches = ref.GetSubstructMatches(probe, uniquify=False, useChirality=True,
                                      maxMatches=MAX_MATCHES)
    require(0 < len(matches) < MAX_MATCHES, 'No mapping or symmetry enumeration reached cap')
    return np.asarray(matches, dtype=int)


def frame_rmsd(xyz, ref_xyz, maps):
    # Each map lists reference atom indices in probe atom order. No fitting.
    delta = xyz[None, :, :] - ref_xyz[maps]
    values = np.sqrt(np.mean(np.sum(delta**2, axis=2), axis=1))
    return float(np.min(values))


def pose_mol(probe, xyz, name, row):
    mol = Chem.Mol(probe)
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, point)))
    mol.RemoveAllConformers()
    mol.AddConformer(conf)
    mol.SetProp('_Name', name)
    for key, value in row.items():
        mol.SetProp(key, str(value))
    return mol


def evaluate_job(job, execution, threshold):
    name = job['name']
    ligand_path = Path(job['ligand_path'])
    poses_path = Path(job['poses_path'])
    require(execution['return_code'] == 0, f'{name}: unsuccessful execution')
    require(sha(poses_path) == execution['poses_sha256'], f'{name}: pose hash mismatch')
    require(sha(Path(job['log_path'])) == execution['log_sha256'], f'{name}: log hash mismatch')
    lines = ligand_path.read_text().splitlines()
    probe, mapping = ligand_mapping(lines)
    input_atoms = parse_atoms(lines)
    require(set(mapping.values()) <= set(input_atoms), 'Missing mapped atom serial')
    heavy_serials = {i for i, (_, typ, _) in input_atoms.items() if typ not in ('H', 'HD', 'HS')}
    require(set(mapping.values()) == heavy_serials, 'Heavy atom mapping mismatch')
    ref = Chem.SDMolSupplier(str(job['reference_path']), removeHs=True)[0]
    require(ref is not None and ref.GetNumConformers() == 1, 'Invalid reference SDF')
    require(ref.GetConformer().Is3D(), 'Reference is not 3D')
    maps = symmetry_maps(ref, probe)
    ref_xyz = ref.GetConformer().GetPositions()
    require(np.isfinite(ref_xyz).all(), 'Nonfinite reference coordinates')
    models = parse_models(poses_path.read_text().splitlines())
    require(len(models) == execution['pose_count'], 'Pose count mismatch')
    scores = execution['scores_kcal_mol']
    require(len(scores) == len(models), 'Score count mismatch')
    rows, mols = [], []
    for rank, block in models:
        atoms = parse_atoms(block)
        require(set(atoms) == set(input_atoms), 'Pose serial set changed')
        for serial, (atom_name, typ, _) in atoms.items():
            require((atom_name, typ) == input_atoms[serial][:2], 'Pose atom identity changed')
        # Vina may copy Meeko mapping remarks into each model. Check if present.
        if any(s.startswith('REMARK SMILES IDX ') for s in block):
            other, other_map = ligand_mapping(block)
            require(Chem.MolToSmiles(other) == Chem.MolToSmiles(probe)
                    and other_map == mapping, 'Pose mapping changed')
        score_lines = [s for s in block if s.startswith('REMARK VINA RESULT:')]
        require(len(score_lines) == 1, 'Missing or duplicate Vina score')
        score = float(score_lines[0].split()[3])
        require(math.isfinite(score) and score == scores[rank-1], 'Score mismatch')
        xyz = np.array([atoms[mapping[i+1]][2] for i in range(probe.GetNumAtoms())])
        rmsd = frame_rmsd(xyz, ref_xyz, maps)
        row = {'job': name, 'rank': rank, 'vina_score_kcal_mol': score,
               'experimental_rmsd_angstrom': rmsd, 'within_threshold': rmsd <= threshold}
        rows.append(row)
        mols.append(pose_mol(probe, xyz, f'{name}_pose_{rank}', row))
    top = rows[0]
    best = min(rows, key=lambda r: (r['experimental_rmsd_angstrom'], r['rank']))
    status = ('TOP1_RECOVERED' if top['within_threshold'] else
              'NATIVE_LIKE_RETURNED_NOT_TOP1' if best['within_threshold'] else
              'NO_NATIVE_LIKE_RETURNED')
    summary = {'job': name, 'heavy_atoms': probe.GetNumAtoms(), 'symmetry_mappings': len(maps),
               'pose_count': len(rows), 'top_ranked': top, 'best_rmsd': best,
               'poses_within_threshold': sum(r['within_threshold'] for r in rows), 'status': status}
    return summary, rows, mols


def main():
    manifest = RUN / 'frozen_protocol.json'
    execution_path = RUN / 'execution_summary.json'
    protocol, execution = load_json(manifest), load_json(execution_path)
    require(execution['protocol_sha256'] == sha(manifest), 'Protocol hash mismatch')
    require(execution['status'] == 'EXECUTED_NOT_RMSD_VALIDATED', 'Unexpected execution status')
    for path, digest in protocol['inputs_sha256'].items():
        require(sha(Path(path)) == digest, f'Frozen input changed: {path}')
    settings = protocol['evaluation']
    require(settings['alignment'] is False and settings['symmetry_aware'] is True,
            'Unexpected evaluation configuration')
    threshold = float(settings['threshold_angstrom'])
    require(threshold == 2.0, 'Unexpected RMSD threshold')
    results = {r['name']: r for r in execution['results']}
    require(set(results) == {'egfr_a', 'egfr_b', 'her2'}, 'Unexpected execution jobs')
    require(len(protocol['jobs']) == 3 and {j['name'] for j in protocol['jobs']} == set(results),
            'Unexpected frozen jobs')
    evaluated = [evaluate_job(j, results[j['name']], threshold) for j in protocol['jobs']]
    require(not OUT.exists(), f'Refusing to overwrite {OUT}')
    OUT.mkdir(parents=True)
    all_rows = [row for _, rows, _ in evaluated for row in rows]
    with (OUT / 'pose_metrics.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    for summary, _, mols in evaluated:
        name = summary['job']
        with Chem.SDWriter(str(OUT / f'{name}_all_poses.sdf')) as writer:
            for mol in mols:
                writer.write(mol)
        for label, row in [('top1', summary['top_ranked']), ('best_rmsd', summary['best_rmsd'])]:
            with Chem.SDWriter(str(OUT / f'{name}_{label}.sdf')) as writer:
                writer.write(mols[row['rank']-1])
        top, best = summary['top_ranked'], summary['best_rmsd']
        print(f"{name}: top1 RMSD={top['experimental_rmsd_angstrom']:.4f} A; "
              f"best RMSD={best['experimental_rmsd_angstrom']:.4f} A (rank {best['rank']}); "
              f"within 2 A={summary['poses_within_threshold']}/{summary['pose_count']}; {summary['status']}")
    report = {'status': 'REFERENCE_RMSD_EVALUATED_MANUAL_REVIEW_REQUIRED',
              'protocol_sha256': sha(manifest), 'execution_summary_sha256': sha(execution_path),
              'rdkit_version': rdBase.rdkitVersion, 'threshold_angstrom': threshold,
              'alignment': False, 'symmetry_aware': True, 'candidate_docking_authorized': False,
              'results': [s for s, _, _ in evaluated],
              'artifacts_sha256': {p.name: sha(p) for p in sorted(OUT.iterdir())}}
    with (OUT / 'rmsd_summary.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print('REFERENCE RMSD EVALUATION COMPLETE; MANUAL REVIEW REQUIRED')


if __name__ == '__main__':
    main()
