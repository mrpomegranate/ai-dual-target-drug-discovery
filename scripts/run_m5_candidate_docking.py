"""Freeze M5.10 candidate docking and execute a two-target smoke test or batch.
Run from repository root. Each completed job is published atomically and reusable.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import tempfile

from rdkit import Chem, rdBase
import evaluate_m5_reference_redocking as ev
import run_m5_reference_redocking as ref
from prepare_m5_candidate_conformers import state_identity

ROOT = Path('reports/milestones')
SOURCE = ROOT / 'M5_10a4_pdbqt'
LIGANDS = SOURCE / 'pdbqt_manifest.json'
CONFORMERS = ROOT / 'M5_10a3_conformers/conformer_manifest.json'
PROTONATION = ROOT / 'M5_10a2_protonation_manifest.json'
SELECTION = ROOT / 'M5_9c7_receptor_selection.json'
OUT = ROOT / 'M5_10b_docking'
MANIFEST = OUT / 'frozen_protocol.json'
SEEDS = (714, 42, 2026)
SMOKE_ID = 'VAE1-6f07f7ad57872dd566e3e9fb'
SETTINGS = {k: v for k, v in ref.SETTINGS.items() if k != 'seed'}
HASHES = {
    LIGANDS: '7bf3b6cbde2804f2c61af67f5a94c39c55fe4699ae189790914d0f5b4d276e78',
    CONFORMERS: '66b398764c8854c4144e537cda18d6e621df65846d45bc04aea504ffcf8aa6c6',
    PROTONATION: '229d17f6b3e02b6ab8a4d2b7797758503a6d30d125e3ef3ca882e4ad340bc88e',
}
require, sha, load_json, write_json = ref.require, ref.sha, ev.load_json, ref.write_json


def build_jobs(rows, receptors):
    jobs = []
    counts = Counter()
    for row in sorted(rows, key=lambda r: (r['shortlist_index'], not r['baseline'], r['state_id'])):
        idx = row['shortlist_index']
        counts[idx] += 1
        for target in ('egfr', 'her2'):
            receptor = receptors[target]
            for seed in SEEDS:
                key = f'c{idx:02d}s{counts[idx]:02d}_{target}_{seed}'
                jobs.append(dict(job_id=key, candidate_id=row['candidate_id'],
                                 state_id=row['state_id'], library=row['library'],
                                 shortlist_index=idx, state_smiles=row['state_smiles'],
                                 formal_charge=row['formal_charge'], baseline=row['baseline'],
                                 target=target, receptor=receptor['receptor'], seed=seed,
                                 receptor_path=receptor['path'], box=receptor['box'],
                                 ligand_path=str(SOURCE / row['pdbqt'])))
    require(len(jobs) == len({j['job_id'] for j in jobs}) == 258, 'Unexpected job count')
    require(sum(j['baseline'] for j in jobs) == 120, 'Unexpected baseline job count')
    return jobs


def freeze_data():
    for path, digest in HASHES.items():
        require(sha(path) == digest, f'Frozen input mismatch: {path}')
    selection = load_json(SELECTION)
    base = load_json(ref.MANIFEST)
    require(selection['status'] == 'RECEPTORS_SELECTED_CANDIDATE_PREFLIGHT_PENDING', 'Unexpected selection status')
    require(selection['reference_evidence']['baseline_protocol_sha256'] == sha(ref.MANIFEST), 'Reference protocol changed')
    require(base['settings'] == ref.SETTINGS, 'Reference settings changed')
    policy = selection['candidate_policy_proposed']
    require(policy['seeds'] == list(SEEDS) and policy['other_settings'] == SETTINGS, 'Selection policy mismatch')
    receptors = selection['selected_receptors']
    require(set(receptors) == {'egfr', 'her2'}, 'Unexpected receptor targets')
    inputs = {str(p): h for p, h in HASHES.items()}
    for target, name in [('egfr', 'egfr_a'), ('her2', 'her2')]:
        r = receptors[target]
        require(r['receptor'] == name and r['box'] == ref.BOXES[target], 'Receptor/box mismatch')
        require(sha(Path(r['path'])) == r['sha256'] == ref.RECEPTOR_HASHES[name], 'Receptor changed')
        inputs[r['path']] = r['sha256']
    require(sha(ref.VINA) == base['inputs_sha256'][str(ref.VINA)], 'Vina executable changed')
    inputs[str(ref.VINA)] = sha(ref.VINA)
    version = subprocess.run([str(ref.VINA.resolve()), '--version'], check=True,
                             capture_output=True, text=True).stdout.strip()
    require(version == base['vina_version'] and 'v1.2.7' in version, 'Unexpected Vina version')
    manifest = load_json(LIGANDS)
    require(manifest['status'] == 'PDBQT_PREPARED_AND_AUDITED_DOCKING_PENDING', 'Unexpected ligand status')
    require(manifest['conformer_manifest_sha256'] == HASHES[CONFORMERS], 'Conformer link changed')
    require(manifest['rdkit_version'] == rdBase.rdkitVersion, 'RDKit version changed')
    rows = manifest['records']
    require(len(rows) == len({r['state_id'] for r in rows}) == 43, 'Unexpected states')
    require(Counter(r['formal_charge'] for r in rows) == {0:19, 1:20, 2:4}, 'Charge distribution changed')
    require(Counter(r['candidate_id'] for r in rows if r['baseline']) ==
            Counter({r['candidate_id']: 1 for r in rows}), 'Baseline states not one per parent')
    require(len({r['candidate_id'] for r in rows}) == 20, 'Parent count changed')
    require({r['shortlist_index'] for r in rows} == set(range(1, 21)), 'Shortlist index changed')
    for r in rows:
        p = SOURCE / r['pdbqt']
        require(sha(p) == r['pdbqt_sha256'], f'Ligand changed: {p}')
        inputs[str(p)] = r['pdbqt_sha256']
        mol, mapping = ev.ligand_mapping(p.read_text().splitlines())
        expected = Chem.MolFromSmiles(r['state_smiles'])
        require(expected is not None and state_identity(mol) == state_identity(expected), 'Ligand state changed')
        require(Chem.GetFormalCharge(mol) == r['formal_charge'], 'Ligand charge changed')
        require(len(mapping) == r['heavy_atoms'], 'Ligand heavy count changed')
    for p in (SELECTION, ref.MANIFEST, Path(__file__).resolve(), Path(ref.__file__).resolve(),
              Path(ev.__file__).resolve()):
        inputs[str(p)] = sha(p)
    jobs = build_jobs(rows, receptors)
    smoke = [j['job_id'] for j in jobs if j['candidate_id'] == SMOKE_ID and j['baseline'] and j['seed'] == 714]
    require(len(smoke) == 2 and all(j['formal_charge'] == 1 for j in jobs if j['job_id'] in smoke), 'Smoke state mismatch')
    return dict(status='FROZEN_EXPLORATORY_CANDIDATE_DOCKING', vina_version=version,
                rdkit_version=rdBase.rdkitVersion, settings=SETTINGS, seeds=list(SEEDS),
                inputs_sha256=inputs, jobs=jobs, smoke_job_ids=smoke,
                aggregation='Median top score across three seeds per target and chemical state; baseline and alternatives separate',
                limitations=['No experimental pose RMSD for candidates.', 'Reference recovery is conditional; EGFR ranking uncertain.',
                             'Rigid dry receptors and noncovalent docking only.', 'Enumerated states not measured populations; no best-state cherry-picking.',
                             'Docking scores are not measured affinities.'])


def verify_frozen():
    frozen = load_json(MANIFEST)
    require(frozen == freeze_data(), 'Frozen inputs or protocol changed')
    return frozen


def inspect_poses(ligand_path, poses_path, job):
    lines = ligand_path.read_text().splitlines()
    mol, mapping = ev.ligand_mapping(lines)
    inputs = ev.parse_atoms(lines)
    require(set(mapping.values()) == {i for i, (_, typ, _) in inputs.items() if typ not in ('H','HD','HS')}, 'Heavy map mismatch')
    models = ev.parse_models(poses_path.read_text().splitlines())
    require(0 < len(models) <= SETTINGS['num_modes'], 'Invalid pose count')
    scores, output = [], []
    for rank, block in models:
        atoms = ev.parse_atoms(block)
        require(set(atoms) == set(inputs), 'Pose atom serials changed')
        require(all(atoms[i][:2] == inputs[i][:2] for i in inputs), 'Pose atom identity changed')
        if any(s.startswith('REMARK SMILES IDX ') for s in block):
            other, other_map = ev.ligand_mapping(block)
            require(state_identity(other) == state_identity(mol) and other_map == mapping, 'Pose mapping changed')
        score_lines = [s for s in block if s.startswith('REMARK VINA RESULT:')]
        require(len(score_lines) == 1, 'Missing/duplicate score')
        score = float(score_lines[0].split()[3])
        require(math.isfinite(score), 'Nonfinite score')
        scores.append(score)
        xyz = [atoms[mapping[i+1]][2] for i in range(mol.GetNumAtoms())]
        props = dict(job_id=job['job_id'], state_id=job['state_id'], target=job['target'],
                     seed=job['seed'], rank=rank, vina_score_kcal_mol=score)
        output.append(ev.pose_mol(mol, xyz, f"{job['job_id']}_pose_{rank}", props))
    require(all(a <= b + 0.001 for a,b in zip(scores,scores[1:])), 'Scores not ranked')
    return scores, output


def execute(job, frozen):
    folder = OUT / 'jobs' / job['job_id']
    if folder.exists():
        record = load_json(folder / 'result.json')
        require(record['job'] == job and record['protocol_sha256'] == sha(MANIFEST), 'Existing job mismatch')
        require(set(record['artifacts_sha256']) == {'poses.pdbqt','vina.log','top1.sdf'}, 'Incomplete job artifacts')
        for name, digest in record['artifacts_sha256'].items():
            require(sha(folder / name) == digest, f'Existing artifact changed: {folder/name}')
        print(f"Reuse {job['job_id']}", flush=True)
        return record
    for path in (job['ligand_path'], job['receptor_path'], str(ref.VINA)):
        require(sha(Path(path)) == frozen['inputs_sha256'][path], f'Changed job input: {path}')
    # Keep temporary output separate; preserve failure logs outside completed jobs.
    staging = Path(tempfile.mkdtemp(prefix='tmp_', dir=OUT))
    pose = staging / 'poses.pdbqt'
    cmd = [str(ref.VINA.resolve()), '--receptor', job['receptor_path'], '--ligand', job['ligand_path'], '--out', str(pose)]
    for key, val in (SETTINGS | {'seed':job['seed']} | job['box']).items():
        cmd.extend([f'--{key}', str(val)])
    print(f"Docking {job['job_id']} ...", flush=True)
    try:
        with (staging / 'vina.log').open('x', encoding='utf-8') as log:
            log.write(json.dumps(cmd) + '\n')
            log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        require(result.returncode == 0, 'Vina returned nonzero status')
        scores, mols = inspect_poses(Path(job['ligand_path']), pose, job)
        with Chem.SDWriter(str(staging / 'top1.sdf')) as writer:
            writer.write(mols[0])
        for path in (job['ligand_path'], job['receptor_path'], str(ref.VINA)):
            require(sha(Path(path)) == frozen['inputs_sha256'][path], f'Changed job input: {path}')
        record = dict(job=job, protocol_sha256=sha(MANIFEST), pose_count=len(scores),
                      top_score_kcal_mol=scores[0], scores_kcal_mol=scores,
                      artifacts_sha256={p:sha(staging/p) for p in ('poses.pdbqt','vina.log','top1.sdf')})
        write_json(staging / 'result.json', record)
        require(not folder.exists(), 'Job output already exists')
        staging.rename(folder)
    except Exception as exc:
        raise RuntimeError(f"Job {job['job_id']} failed; partial files retained at {staging}: {exc}") from exc
    print(f"  {len(scores)} poses; top score {scores[0]:.3f} kcal/mol", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze','smoke','run'))
    args = parser.parse_args()
    if args.action == 'freeze':
        data = freeze_data()
        OUT.mkdir(parents=True, exist_ok=True)
        if MANIFEST.exists():
            require(load_json(MANIFEST) == data, 'Existing protocol differs; refusing overwrite')
        else:
            write_json(MANIFEST, data)
        print(f'Protocol SHA256: {sha(MANIFEST)}')
        print('Frozen jobs: 258; baseline 120; sensitivity 138')
        print('Smoke jobs:', ', '.join(data['smoke_job_ids']))
        print('CANDIDATE DOCKING PROTOCOL FROZEN; SMOKE TEST PENDING')
        return
    frozen = verify_frozen()
    (OUT / 'jobs').mkdir(exist_ok=True)
    smoke_ids = set(frozen['smoke_job_ids'])
    smoke = [j for j in frozen['jobs'] if j['job_id'] in smoke_ids]
    if args.action == 'run':
        require(all((OUT/'jobs'/j['job_id']/'result.json').is_file() for j in smoke), 'Run smoke first')
    jobs = smoke if args.action == 'smoke' else smoke + [j for j in frozen['jobs'] if j['job_id'] not in smoke_ids]
    results = [execute(j, frozen) for j in jobs]
    verify_frozen()
    name = 'smoke_summary.json' if args.action == 'smoke' else 'execution_summary.json'
    summary = dict(status='SMOKE_COMPLETE_MANUAL_REVIEW' if args.action=='smoke' else 'BATCH_COMPLETE_ANALYSIS_PENDING',
                   protocol_sha256=sha(MANIFEST), completed_jobs=len(results), results=results)
    if (OUT/name).exists():
        require(load_json(OUT/name)==summary, 'Existing summary differs')
    else:
        write_json(OUT/name, summary)
    print(f"{len(results)} jobs complete; summary: {OUT/name}")
    print(summary['status'])


if __name__ == '__main__':
    main()
