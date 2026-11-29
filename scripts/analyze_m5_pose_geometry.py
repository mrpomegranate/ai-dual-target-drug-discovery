"""M5.11a: audit candidate pose geometry, without docking or reranking.
Run from repository root, alongside the existing M5 docking scripts.
"""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial import cKDTree

import analyze_m5_candidate_docking as scores
import evaluate_m5_reference_redocking as ev
import run_m5_candidate_docking as dock
import run_m5_reference_redocking as ref

OUT = dock.ROOT / 'M5_11a_pose_geometry'
HINGE = {'egfr': 769, 'her2': 801}
ACCEPTORS = {'NA', 'OA', 'SA'}
HYDROGEN = {'H', 'HD', 'HS'}
CONTACT = 4.0
SHORT = 2.0
POLAR = 3.5
ANGLE = 120.0
require, sha, load_json = dock.require, dock.sha, dock.load_json


def receptor_geometry(path, target):
    lines = path.read_text().splitlines()
    atoms = ev.parse_atoms(lines)
    labels = {}
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            labels[int(line[6:11])] = (line[21:22], line[22:26].strip(), line[26:27].strip(), line[17:20].strip())
    heavy = [i for i, (_, typ, _) in atoms.items() if typ not in HYDROGEN]
    xyz = np.asarray([atoms[i][2] for i in heavy])
    keys = [labels[i] for i in heavy]
    ids = [i for i in atoms if labels[i] == ('A', str(HINGE[target]), '', 'MET')]
    require(bool(ids), f'{target}: hinge missing')
    named = {atoms[i][0]: i for i in ids}
    require({'N', 'O', 'H'} <= set(named), 'Hinge backbone atoms missing')
    n, h, o = [atoms[named[k]][2] for k in ('N', 'H', 'O')]
    require(0.7 < np.linalg.norm(n-h) < 1.3, 'Hinge N-H bond unexpected')
    hinge_xyz = np.asarray([atoms[i][2] for i in ids if i in heavy])
    return dict(tree=cKDTree(xyz), keys=keys, hinge=hinge_xyz, n=n, h=h, o=o)


def angle_deg(a, b, c):
    u, v = a-b, c-b
    norm = np.linalg.norm(u)*np.linalg.norm(v)
    if norm == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/norm, -1, 1))))


def geometry(rec, atoms, mapping):
    serials = [mapping[i] for i in range(1, len(mapping)+1)]
    xyz = np.asarray([atoms[i][2] for i in serials])
    distances, _ = rec['tree'].query(xyz)
    nearby = rec['tree'].query_ball_point(xyz, CONTACT)
    contacts = sorted({rec['keys'][j] for ids in nearby for j in ids})
    contact_string = ';'.join(f'{chain}:{res}{icode}:{name}' for chain,res,icode,name in contacts)
    hinge_min = float(np.linalg.norm(xyz[:,None,:]-rec['hinge'][None,:,:],axis=2).min())
    # Canonical hinge backbone N-H donor to ligand acceptor. Not an exhaustive H-bond audit.
    acceptors = [(i, atoms[i][2]) for i in serials if atoms[i][1] in ACCEPTORS]
    pairs = [(float(np.linalg.norm(rec['n']-p)), angle_deg(rec['n'],rec['h'],p), i) for i,p in acceptors]
    close = [p for p in pairs if p[0] <= POLAR and p[1] >= ANGLE]
    closest = min(pairs, default=None)
    return xyz, dict(min_protein_heavy_distance=float(distances.min()),
                     ligand_heavy_atoms_with_contact=sum(bool(x) for x in nearby),
                     pocket_residue_count=len(contacts), pocket_residues=contact_string,
                     short_heavy_contact=bool((distances < SHORT).any()),
                     hinge_min_heavy_distance=hinge_min,
                     hinge_N_acceptor_min_distance=closest[0] if closest else None,
                     hinge_N_acceptor_angle_at_H=closest[1] if closest else None,
                     hinge_N_acceptor_serial=closest[2] if closest else None,
                     hinge_NH_acceptor_geometry=bool(close),
                     hinge_NH_qualifying_pairs=len(close))


def main():
    require(not OUT.exists(), f'Output exists: {OUT}')
    frozen = dock.verify_frozen()
    rows = scores.audit(frozen)
    summary_path = scores.OUT / 'analysis_summary.json'
    summary = load_json(summary_path)
    require(summary['status']=='SCORE_AGGREGATION_COMPLETE_STRUCTURAL_ANALYSIS_PENDING', 'Unexpected score summary')
    for p,h in summary['source_sha256'].items():
        require(sha(Path(p))==h, f'Score source changed: {p}')
    for p,h in summary['output_hashes'].items():
        require(sha(scores.OUT/p)==h, f'Score table changed: {p}')
    jobs = {j['job_id']:j for j in frozen['jobs']}
    receptors, ligand_cache, top_xyz, grouped = {}, {}, {}, defaultdict(list)
    pose_rows, run_rows, pairs, state_rows = [], [], [], []
    for row in rows:
        job = jobs[row['job_id']]
        key, target, sid = row['job_id'], row['target'], row['state_id']
        rec_path, lig_path = Path(job['receptor_path']), Path(job['ligand_path'])
        if target not in receptors:
            receptors[target] = receptor_geometry(rec_path,target)
        if sid not in ligand_cache:
            lines=lig_path.read_text().splitlines()
            mol,mapping=ev.ligand_mapping(lines)
            ligand_cache[sid]=(mapping,ev.symmetry_maps(mol,mol),ev.parse_atoms(lines))
        mapping,maps,input_atoms=ligand_cache[sid]
        folder=dock.OUT/'jobs'/key
        result=load_json(folder/'result.json')
        models=ev.parse_models((folder/'poses.pdbqt').read_text().splitlines())
        require(len(models)==row['pose_count'],'Pose count mismatch')
        metadata={k:row[k] for k in ('job_id','candidate_id','state_id','library','shortlist_index','formal_charge','baseline','target','seed')}
        current=[]
        for rank,block in models:
            atoms=ev.parse_atoms(block)
            require(set(atoms)==set(input_atoms) and all(atoms[i][:2]==input_atoms[i][:2] for i in atoms), 'Atom identity changed')
            xyz,metrics=geometry(receptors[target],atoms,mapping)
            entry=dict(metadata,rank=rank,score=result['scores_kcal_mol'][rank-1],**metrics)
            current.append(entry)
            if rank==1:
                top_xyz[key]=xyz
        pose_rows.extend(current)
        hit=[r['rank'] for r in current if r['hinge_NH_acceptor_geometry']]
        run=dict(current[0],returned_poses=len(current),poses_with_hinge_NH_geometry=len(hit),
                 first_hinge_geometry_rank=min(hit) if hit else None)
        run_rows.append(run)
        grouped[(sid,target)].append(run)
        print(f"{key}: top1 hinge={run['hinge_NH_acceptor_geometry']}; hinge-like poses={len(hit)}/{len(current)}",flush=True)
    for (sid,target), group in grouped.items():
        require(len(group)==3 and {r['seed'] for r in group}==set(dock.SEEDS),'Incomplete seed group')
        rmsds=[]
        maps=ligand_cache[sid][1]
        meta={k:group[0][k] for k in ('candidate_id','state_id','library','shortlist_index','formal_charge','baseline','target')}
        for a,b in combinations(sorted(group,key=lambda r:r['seed']),2):
            rmsd=ev.frame_rmsd(top_xyz[a['job_id']],top_xyz[b['job_id']],maps)
            rmsds.append(rmsd)
            pairs.append(dict(meta,seed_a=a['seed'],seed_b=b['seed'],top1_pairwise_rmsd=rmsd))
        state_rows.append(dict(meta,top1_hinge_geometry_seeds=sum(r['hinge_NH_acceptor_geometry'] for r in group),
                               any_pose_hinge_geometry_seeds=sum(r['poses_with_hinge_NH_geometry']>0 for r in group),
                               top1_short_contact_seeds=sum(r['short_heavy_contact'] for r in group),
                               top1_pairwise_rmsd_max=max(rmsds),top1_pairwise_rmsd_median=float(np.median(rmsds)),
                               top1_pairwise_all_within_2A=bool(max(rmsds)<=2.0)))
    require(len(pose_rows)==summary['total_poses'] and len(run_rows)==258 and len(state_rows)==86 and len(pairs)==258,'Output counts mismatch')
    with tempfile.TemporaryDirectory(prefix='m5_11a_',dir=dock.ROOT) as tmp:
        staging=Path(tmp)/'geometry'; staging.mkdir()
        for name,table in [('pose_geometry.csv',pose_rows),('top1_geometry.csv',run_rows),('state_target_geometry.csv',state_rows),('seed_pose_rmsd.csv',pairs)]:
            scores.write_csv(staging/name,table)
        report=dict(status='GEOMETRY_AUDIT_COMPLETE_MANUAL_REVIEW',source_analysis_sha256=sha(summary_path),
                    pose_count=len(pose_rows),job_count=len(run_rows),state_target_count=len(state_rows),pair_count=len(pairs),
                    parameters=dict(contact_A=CONTACT,short_contact_A=SHORT,hinge_donor_acceptor_A=POLAR,hinge_DHA_angle_deg=ANGLE,hinge_residues=HINGE),
                    limitations=['Geometry only; no experimental pose ground truth.', 'Hinge metric tests MET backbone N-H to PDBQT acceptors, not all possible hinge interactions.', 'Short heavy contacts are flags, not definitive steric clashes.', 'Pairwise RMSD compares top1 poses of identical chemical state and target in fixed receptor frame without alignment.', 'No reranking or molecular modifications.'],
                    output_hashes={p.name:sha(p) for p in staging.iterdir()})
        ref.write_json(staging/'geometry_summary.json',report)
        require(not OUT.exists(),'Output exists')
        staging.rename(OUT)
    print('\nBaseline geometry (seeds with hinge-like top1 / any pose; max pairwise RMSD):')
    for r in state_rows:
        if r['baseline']:
            print(f"{r['shortlist_index']:02d} {r['target']:4s} {r['top1_hinge_geometry_seeds']}/3 {r['any_pose_hinge_geometry_seeds']}/3 {r['top1_pairwise_rmsd_max']:.3f} A")
    print(f'{len(pose_rows)} poses; {len(state_rows)} state-target summaries; {len(pairs)} seed pairs')
    print('GEOMETRY AUDIT COMPLETE; MANUAL REVIEW REQUIRED')


if __name__=='__main__':
    main()
