"""Freeze and run M5.9c.3 cognate-ligand redocking from the repository root."""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

REPORT = Path('reports/milestones/M5_9a_receptor_chain_and_pocket_audit.json')
OUT = Path('reports/milestones/M5_9c3_redocking')
MANIFEST = OUT / 'frozen_protocol.json'
VINA = Path('tools/autodock-vina/vina.exe')
REPORT_HASH = 'b4e17841b2b3c9c8d455bb1867fa1cb2e81dcfbd638c94714d2fd946edfb18e2'
BOXES = {
    'egfr': dict(zip(('center_x', 'center_y', 'center_z', 'size_x', 'size_y', 'size_z'),
                     (22.0137, 0.2528, 52.794, 27.709, 24.0, 24.0))),
    'her2': dict(zip(('center_x', 'center_y', 'center_z', 'size_x', 'size_y', 'size_z'),
                     (13.0477, 1.8101, 28.1689, 24.0, 24.163, 24.0))),
}
RECEPTOR_HASHES = {
    'egfr_a': '4eb04ed2342562933abd95121b59a83944f6e3a7140d4d0fa83466596a126af9',
    'egfr_b': 'e96f80b8f130fbd575e65cc0fe25a1f1d85779756706dcba860cd11925a0cd91',
    'her2': 'b79e9d3c2b71262184430307babe1e9880a78ed4b77641dde0f1e60dae8559c1',
}
SETTINGS = {'scoring': 'vina', 'seed': 714, 'cpu': 8, 'exhaustiveness': 32,
            'num_modes': 20, 'energy_range': 5}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def freeze_data():
    require(sha(REPORT) == REPORT_HASH, 'M5.9a report hash mismatch; investigate before docking')
    report = json.loads(REPORT.read_text(encoding='utf-8-sig'))
    by_target = {r['target']: r for r in report['receptors']}
    inputs = {str(REPORT): sha(REPORT), str(VINA): sha(VINA)}
    version = subprocess.run([str(VINA.resolve()), '--version'], check=True,
                             capture_output=True, text=True).stdout.strip()
    require('AutoDock Vina v1.2.7' in version, f'Unexpected Vina version: {version}')
    for target, box in BOXES.items():
        row = by_target[target]
        require(row['proposed_vina_box_angstrom'] == box, f'{target}: box mismatch')
        for kind in ('box', 'ligand'):
            entry = row['output_files'][kind]
            path = Path(entry['path'].replace('\\', '/'))
            digest = sha(path)
            require(digest == entry['sha256'], f'{path}: hash mismatch')
            inputs[str(path)] = digest
    jobs = []
    for name, target, ligand in [('egfr_a', 'egfr', 'AQ4'), ('egfr_b', 'egfr', 'AQ4'),
                                 ('her2', 'her2', '03P')]:
        receptor = Path(f'data/structures/m5_9b4e/{name}_receptor.pdbqt')
        lig = Path(f'data/structures/m5_9c2d/{ligand}_ligand.pdbqt')
        ref = Path(f'data/structures/m5_9c2b/{ligand}_experimental.sdf')
        starting = Path(f'data/structures/m5_9c2c/{ligand}_independent.sdf')
        require(sha(receptor) == RECEPTOR_HASHES[name], f'{name}: receptor hash mismatch')
        for path in (receptor, lig, ref, starting):
            require(path.stat().st_size > 0, f'Empty input: {path}')
            inputs[str(path)] = sha(path)
        jobs.append({'name': name, 'target': target, 'ligand': ligand,
                     'receptor_path': str(receptor), 'ligand_path': str(lig),
                     'reference_path': str(ref), 'box': BOXES[target],
                     'poses_path': str(OUT / f'{name}_poses.pdbqt'),
                     'log_path': str(OUT / f'{name}_vina.log')})
    return {'status': 'FROZEN_REFERENCE_REDOCKING_PROTOCOL', 'vina_version': version,
            'settings': SETTINGS, 'inputs_sha256': inputs, 'jobs': jobs,
            'evaluation': {'threshold_angstrom': 2.0, 'alignment': False,
                           'symmetry_aware': True, 'primary': 'top_ranked_pose_rmsd',
                           'secondary': 'minimum_rmsd_among_returned_poses'},
            'assumptions': ['Dry rigid receptors; neutral ligands; TAK-285 protonation provisional',
                            'Original cognate-ligand-centered boxes; independent ligand conformers',
                            'Single seed baseline; no candidate docking authorization',
                            'Prepared receptor boundary and histidine assumptions remain limitations']}


def read_scores(path):
    scores = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('REMARK VINA RESULT:'):
            score = float(line.split()[3])
            require(math.isfinite(score), f'Nonfinite score in {path}')
            scores.append(score)
    require(0 < len(scores) <= SETTINGS['num_modes'], f'Unexpected pose count in {path}')
    return scores


def run():
    current = freeze_data()
    require(MANIFEST.is_file(), 'Run freeze first')
    frozen = json.loads(MANIFEST.read_text(encoding='utf-8'))
    require(current == frozen, 'Inputs or settings changed since freeze')
    summary_path = OUT / 'execution_summary.json'
    for path in [summary_path] + [Path(j[k]) for j in frozen['jobs'] for k in ('poses_path', 'log_path')]:
        require(not path.exists(), f'Refusing to overwrite {path}; preserve existing run first')
    results = []
    for job in frozen['jobs']:
        cmd = [str(VINA.resolve()), '--receptor', job['receptor_path'],
               '--ligand', job['ligand_path'], '--out', job['poses_path']]
        for key, value in (SETTINGS | job['box']).items():
            cmd.extend([f'--{key}', str(value)])
        print(f"Docking {job['name']} ...", flush=True)
        with Path(job['log_path']).open('x', encoding='utf-8') as log:
            log.write(json.dumps(cmd) + '\n')
            log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        require(result.returncode == 0, f"Vina failed: {job['log_path']}")
        path = Path(job['poses_path'])
        scores = read_scores(path)
        results.append({'name': job['name'], 'return_code': result.returncode,
                        'pose_count': len(scores), 'scores_kcal_mol': scores,
                        'poses_sha256': sha(path), 'log_sha256': sha(Path(job['log_path']))})
        print(f"{job['name']}: {len(scores)} poses; top score {scores[0]:.3f} kcal/mol", flush=True)
    write_json(summary_path, {'status': 'EXECUTED_NOT_RMSD_VALIDATED',
                              'protocol_sha256': sha(MANIFEST), 'results': results,
                              'candidate_docking_authorized': False})
    print('REFERENCE REDOCKING EXECUTION COMPLETE; RMSD VALIDATION PENDING')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'run'))
    args = parser.parse_args()
    if args.action == 'freeze':
        data = freeze_data()
        OUT.mkdir(parents=True, exist_ok=True)
        if MANIFEST.exists():
            require(json.loads(MANIFEST.read_text(encoding='utf-8')) == data,
                    'Existing frozen manifest differs; refusing to overwrite')
        else:
            write_json(MANIFEST, data)
        print('M5.9a report and receptor SHA-256 checks PASSED')
        print(f'Frozen protocol: {MANIFEST}')
        print(f'Protocol SHA-256: {sha(MANIFEST)}')
        for job in data['jobs']:
            print(job['name'], job['box'])
        print('REFERENCE REDOCKING PROTOCOL FROZEN')
    else:
        run()


if __name__ == '__main__':
    main()
