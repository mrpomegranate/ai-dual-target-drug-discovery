"""M5.9c.6: extend frozen reference redocking with seeds 42 and 2026."""
import argparse
import copy
import csv
import statistics
import subprocess
from pathlib import Path

import evaluate_m5_reference_redocking as evaluator
import run_m5_reference_redocking as docking
from rdkit import Chem, rdBase

OUT = Path('reports/milestones/M5_9c6_seed_sensitivity')
MANIFEST = OUT / 'frozen_extension.json'
BASE_MANIFEST = docking.MANIFEST
BASE_EXEC = docking.OUT / 'execution_summary.json'
BASE_RMSD = evaluator.OUT / 'rmsd_summary.json'
SEEDS = (42, 2026)
NAMES = ('egfr_a', 'egfr_b', 'her2')
require, sha = docking.require, docking.sha
load_json, write_json = evaluator.load_json, docking.write_json


def freeze_data():
    base = load_json(BASE_MANIFEST)
    require(docking.freeze_data() == base, 'Original frozen inputs/settings changed')
    require(base['settings']['seed'] == 714, 'Unexpected original seed')
    require(base['evaluation']['threshold_angstrom'] == 2.0
            and base['evaluation']['alignment'] is False
            and base['evaluation']['symmetry_aware'] is True, 'Unexpected RMSD policy')
    execution, rmsd = load_json(BASE_EXEC), load_json(BASE_RMSD)
    require(execution['protocol_sha256'] == sha(BASE_MANIFEST), 'Baseline execution provenance mismatch')
    require(rmsd['protocol_sha256'] == sha(BASE_MANIFEST)
            and rmsd['execution_summary_sha256'] == sha(BASE_EXEC), 'Baseline RMSD provenance mismatch')
    require(rmsd['rdkit_version'] == rdBase.rdkitVersion, 'RDKit version changed since baseline')
    require(rmsd['status'] == 'REFERENCE_RMSD_EVALUATED_MANUAL_REVIEW_REQUIRED', 'Unexpected baseline RMSD status')
    require(execution['status'] == 'EXECUTED_NOT_RMSD_VALIDATED', 'Unexpected baseline execution status')
    require(tuple(j['name'] for j in base['jobs']) == NAMES, 'Unexpected baseline jobs')
    for result in execution['results']:
        job = next(j for j in base['jobs'] if j['name'] == result['name'])
        require(result['return_code'] == 0, 'Unsuccessful baseline job')
        require(sha(Path(job['poses_path'])) == result['poses_sha256'], 'Baseline pose file changed')
        require(sha(Path(job['log_path'])) == result['log_sha256'], 'Baseline log changed')
    for name, digest in rmsd['artifacts_sha256'].items():
        require(sha(evaluator.OUT / name) == digest, f'Baseline evaluation artifact changed: {name}')
    require({r['job'] for r in rmsd['results']} == set(NAMES), 'Unexpected baseline RMSD jobs')
    require(len(rmsd['results']) == 3 and len(execution['results']) == 3, 'Unexpected baseline result count')
    protocols = []
    for seed in SEEDS:
        settings = dict(base['settings'], seed=seed)
        jobs = []
        for original in base['jobs']:
            job = copy.deepcopy(original)
            folder = OUT / f'seed_{seed}'
            job['poses_path'] = str(folder / f"{job['name']}_poses.pdbqt")
            job['log_path'] = str(folder / f"{job['name']}_vina.log")
            jobs.append(job)
        protocols.append({'seed': seed, 'settings': settings, 'jobs': jobs})
    sources = [BASE_MANIFEST, BASE_EXEC, BASE_RMSD, Path(docking.__file__),
               Path(evaluator.__file__), Path(__file__)]
    return {'status': 'FROZEN_SEED_EXTENSION', 'original_seed': 714,
            'original_settings': base['settings'], 'evaluation': base['evaluation'],
            'inputs_sha256': base['inputs_sha256'],
            'source_sha256': {str(p.resolve()): sha(p) for p in sources},
            'rdkit_version': rdBase.rdkitVersion, 'protocols': protocols,
            'candidate_docking_authorized': False}


def verify_frozen():
    frozen = load_json(MANIFEST)
    require(frozen == freeze_data(), 'Inputs or extension settings changed after freeze')
    return frozen


def row_from_summary(seed, summary):
    top, best = summary['top_ranked'], summary['best_rmsd']
    return {'seed': seed, 'receptor': summary['job'], 'pose_count': summary['pose_count'],
            'top_score_kcal_mol': top['vina_score_kcal_mol'],
            'top1_rmsd_angstrom': top['experimental_rmsd_angstrom'],
            'best_rmsd_angstrom': best['experimental_rmsd_angstrom'],
            'best_rank': best['rank'], 'poses_within_2A': summary['poses_within_threshold'],
            'top1_recovered': bool(top['within_threshold']),
            'native_like_returned': bool(best['within_threshold']), 'status': summary['status']}


def aggregate(rows):
    result = []
    for name in NAMES:
        group = [r for r in rows if r['receptor'] == name]
        require(len(group) == 3 and {r['seed'] for r in group} == {714, *SEEDS}, 'Incomplete seed results')
        top = [r['top1_rmsd_angstrom'] for r in group]
        best = [r['best_rmsd_angstrom'] for r in group]
        scores = [r['top_score_kcal_mol'] for r in group]
        result.append({'receptor': name, 'n_seeds': len(group),
                       'top1_successes': sum(r['top1_recovered'] for r in group),
                       'native_like_successes': sum(r['native_like_returned'] for r in group),
                       'top1_rmsd_mean': statistics.mean(top), 'top1_rmsd_sample_sd': statistics.stdev(top),
                       'best_rmsd_mean': statistics.mean(best), 'best_rmsd_sample_sd': statistics.stdev(best),
                       'top_score_mean': statistics.mean(scores), 'top_score_sample_sd': statistics.stdev(scores)})
    return result


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def execute_job(job, settings, threshold):
    cmd = [str(docking.VINA.resolve()), '--receptor', job['receptor_path'],
           '--ligand', job['ligand_path'], '--out', job['poses_path']]
    for key, value in (settings | job['box']).items():
        cmd.extend([f'--{key}', str(value)])
    log_path, pose_path = Path(job['log_path']), Path(job['poses_path'])
    require(not pose_path.exists(), f'Refusing to overwrite {pose_path}')
    print(f"Docking {job['name']} seed {settings['seed']} ...", flush=True)
    import json
    with log_path.open('x', encoding='utf-8') as log:
        log.write(json.dumps(cmd) + '\n')
        log.flush()
        run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    require(run.returncode == 0, f'Vina failed; see {log_path}')
    scores = docking.read_scores(pose_path)
    result = {'name': job['name'], 'return_code': run.returncode, 'pose_count': len(scores),
              'scores_kcal_mol': scores, 'poses_sha256': sha(pose_path), 'log_sha256': sha(log_path)}
    summary, poses, mols = evaluator.evaluate_job(job, result, threshold)
    for label, row in [('top1', summary['top_ranked']), ('best_rmsd', summary['best_rmsd'])]:
        with Chem.SDWriter(str(pose_path.parent / f"{job['name']}_{label}.sdf")) as writer:
            writer.write(mols[row['rank'] - 1])
    print(f"  top1 RMSD={summary['top_ranked']['experimental_rmsd_angstrom']:.4f} A; "
          f"best RMSD={summary['best_rmsd']['experimental_rmsd_angstrom']:.4f} A "
          f"(rank {summary['best_rmsd']['rank']}); {summary['status']}", flush=True)
    return result, summary, poses


def run_extension():
    frozen = verify_frozen()
    require(set(OUT.iterdir()) == {MANIFEST}, 'Extension outputs already exist; preserve them before any rerun')
    rows = [row_from_summary(714, s) for s in load_json(BASE_RMSD)['results']]
    pose_rows = []
    all_runs = []
    for protocol in frozen['protocols']:
        seed = protocol['seed']
        folder = OUT / f'seed_{seed}'
        folder.mkdir(exist_ok=False)
        runs = []
        for job in protocol['jobs']:
            result, summary, poses = execute_job(job, protocol['settings'], 2.0)
            runs.append({'execution': result, 'evaluation': summary})
            rows.append(row_from_summary(seed, summary))
            pose_rows.extend({'seed': seed, **p} for p in poses)
        write_json(folder / 'run_summary.json', {'seed': seed, 'jobs': runs})
        all_runs.append({'seed': seed, 'jobs': runs})
    verify_frozen()
    summaries = aggregate(rows)
    write_csv(OUT / 'seed_metrics.csv', rows)
    write_csv(OUT / 'additional_pose_metrics.csv', pose_rows)
    write_csv(OUT / 'receptor_summary.csv', summaries)
    report = {'status': 'SEED_SENSITIVITY_COMPLETE_MANUAL_REVIEW_REQUIRED',
              'extension_sha256': sha(MANIFEST), 'seed_results': rows, 'aggregate': summaries,
              'additional_runs': all_runs, 'candidate_docking_authorized': False,
              'artifacts_sha256': {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*'))
                                   if p.is_file()}}
    write_json(OUT / 'sensitivity_summary.json', report)
    print('\n=== THREE-SEED SUMMARY ===')
    for s in summaries:
        print(f"{s['receptor']}: top1 success={s['top1_successes']}/3; "
              f"native-like returned={s['native_like_successes']}/3; "
              f"top1 RMSD mean={s['top1_rmsd_mean']:.4f} A; "
              f"sample SD={s['top1_rmsd_sample_sd']:.4f} A; "
              f"top score mean={s['top_score_mean']:.3f} kcal/mol")
    print('SEED SENSITIVITY COMPLETE; MANUAL REVIEW REQUIRED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'run'))
    args = parser.parse_args()
    if args.action == 'freeze':
        data = freeze_data()
        OUT.mkdir(parents=True, exist_ok=True)
        if MANIFEST.exists():
            require(load_json(MANIFEST) == data, 'Existing extension manifest differs')
        else:
            require(not any(OUT.iterdir()), 'Extension output directory not empty')
            write_json(MANIFEST, data)
        print('Original protocol, results, input hashes and evaluator verified')
        print(f'Extension SHA-256: {sha(MANIFEST)}')
        print('SEED SENSITIVITY PROTOCOL FROZEN: seeds 42, 2026; six additional jobs')
    else:
        run_extension()


if __name__ == '__main__':
    main()
