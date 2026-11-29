"""Audit completed M5.10 docking jobs and summarize scores without redocking/reranking."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, stdev
import tempfile

import run_m5_candidate_docking as dock
import run_m5_reference_redocking as ref

ROOT = dock.ROOT
SOURCE = ROOT / 'M5_8_similarity_080_shortlist_characterization_candidate_characterization.csv'
SOURCE_SHA = 'df4f920343883699650d51a42d17348d2153a5ec5270844def1091a15b150a29'
EXECUTION = dock.OUT / 'execution_summary.json'
OUT = ROOT / 'M5_10c_docking_analysis'
TARGETS = ('egfr', 'her2')
META = ('candidate_id', 'state_id', 'library', 'shortlist_index', 'state_smiles', 'formal_charge', 'baseline')
require, sha, load_json = dock.require, dock.sha, dock.load_json


def audit(frozen):
    summary = load_json(EXECUTION)
    digest = sha(dock.MANIFEST)
    require(summary['status'] == 'BATCH_COMPLETE_ANALYSIS_PENDING', 'Batch not complete')
    require(summary['completed_jobs'] == 258 and summary['protocol_sha256'] == digest, 'Batch provenance mismatch')
    jobs = {j['job_id']: j for j in frozen['jobs']}
    records = summary['results']
    require(len(records) == len(jobs) == 258, 'Unexpected job count')
    require({r['job']['job_id'] for r in records} == set(jobs), 'Missing or duplicate job IDs')
    actual = {p.name for p in (dock.OUT / 'jobs').iterdir() if p.is_dir()}
    require(actual == set(jobs), 'Unexpected/missing job directories')
    rows = []
    for record in records:
        job = record['job']
        key = job['job_id']
        folder = dock.OUT / 'jobs' / key
        require(job == jobs[key] and record['protocol_sha256'] == digest, f'{key}: job changed')
        require(load_json(folder / 'result.json') == record, f'{key}: result mismatch')
        artifacts = record['artifacts_sha256']
        require(set(artifacts) == {'poses.pdbqt', 'vina.log', 'top1.sdf'}, f'{key}: missing artifact')
        for name, expected in artifacts.items():
            require(sha(folder / name) == expected, f'{key}: {name} changed')
        scores = ref.read_scores(folder / 'poses.pdbqt')
        require(scores == record['scores_kcal_mol'] and scores[0] == record['top_score_kcal_mol'], f'{key}: score mismatch')
        require(len(scores) == record['pose_count'] <= frozen['settings']['num_modes'], f'{key}: pose count mismatch')
        require(all(a <= b + 0.001 for a, b in zip(scores, scores[1:])), f'{key}: rank order changed')
        row = {k: job[k] for k in META}
        row.update(job_id=key, target=job['target'], seed=job['seed'],
                   pose_count=len(scores), top_score_kcal_mol=scores[0],
                   top1_sdf=str(folder / 'top1.sdf'))
        rows.append(row)
    require(sum(r['baseline'] for r in rows) == 120, 'Baseline count changed')
    return sorted(rows, key=lambda r: (r['shortlist_index'], not r['baseline'], r['state_id'], r['target'], r['seed']))


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['state_id'], r['target'])].append(r)
    states = []
    for (sid, target), group in groups.items():
        require(len(group) == 3 and {r['seed'] for r in group} == set(dock.SEEDS), f'{sid}: incomplete seeds')
        require(target in TARGETS, 'Unexpected target')
        meta = {k: group[0][k] for k in META}
        require(all(all(r[k] == v for k, v in meta.items()) for r in group), f'{sid}: inconsistent metadata')
        scores = {r['seed']: r['top_score_kcal_mol'] for r in group}
        values = list(scores.values())
        require(all(math.isfinite(v) for v in values), 'Nonfinite score')
        mid = median(values)
        # Representative score-median seed, fixed tie break by frozen seed order.
        chosen = next(s for s in dock.SEEDS if scores[s] == mid)
        state = dict(meta, target=target, **{f'score_seed_{s}': scores[s] for s in dock.SEEDS},
                     median_score=mid, min_score=min(values), max_score=max(values),
                     seed_score_range=max(values)-min(values), seed_score_sample_sd=stdev(values),
                     total_poses=sum(r['pose_count'] for r in group), median_score_seed=chosen,
                     median_score_pose_sdf=next(r['top1_sdf'] for r in group if r['seed'] == chosen))
        states.append(state)
    require(len(states) == 86 and len({r['state_id'] for r in states}) == 43, 'Unexpected state-target count')
    states.sort(key=lambda r: (r['shortlist_index'], not r['baseline'], r['state_id'], r['target']))
    lookup = {(r['state_id'], r['target']): r for r in states}
    by_parent = defaultdict(list)
    for r in states:
        if r['target'] == 'egfr':
            h = lookup[(r['state_id'], 'her2')]
            require(all(r[k] == h[k] for k in META), 'Cross-target metadata mismatch')
            by_parent[r['candidate_id']].append(r)
    require(len(by_parent) == 20, 'Unexpected parent count')
    parents, alternatives = [], []
    for cid, variants in by_parent.items():
        base = [r for r in variants if r['baseline']]
        require(len(base) == 1, f'{cid}: baseline count')
        base = base[0]
        parent = {k: base[k] for k in ('candidate_id', 'library', 'shortlist_index')}
        parent.update(baseline_state_id=base['state_id'], baseline_formal_charge=base['formal_charge'], state_count=len(variants))
        for target in TARGETS:
            b = lookup[(base['state_id'], target)]
            values = [lookup[(r['state_id'], target)]['median_score'] for r in variants]
            parent.update({f'{target}_baseline_median': b['median_score'],
                           f'{target}_baseline_seed_range': b['seed_score_range'],
                           f'{target}_all_state_median_min': min(values),
                           f'{target}_all_state_median_max': max(values),
                           f'{target}_state_median_span': max(values)-min(values) if len(values)>1 else None,
                           f'{target}_baseline_representative_sdf': b['median_score_pose_sdf']})
        for variant in variants:
            if variant['baseline']:
                continue
            for target in TARGETS:
                r = lookup[(variant['state_id'], target)]
                b = lookup[(base['state_id'], target)]
                alternatives.append(dict(**{k: r[k] for k in META}, target=target,
                                         baseline_state_id=base['state_id'], baseline_median=b['median_score'],
                                         alternative_median=r['median_score'],
                                         delta_alternative_minus_baseline=r['median_score']-b['median_score']))
        parents.append(parent)
    require(len(alternatives) == 46, 'Expected 23 alternative states x 2 targets')
    parents.sort(key=lambda r: r['shortlist_index'])
    require([r['shortlist_index'] for r in parents] == list(range(1, 21)), 'Shortlist changed')
    return states, parents, alternatives


def write_csv(path, rows):
    require(bool(rows), 'Empty table')
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    require(not OUT.exists(), f'Analysis already exists: {OUT}; refusing overwrite')
    frozen = dock.verify_frozen()  # Vina --version only, no docking.
    require(sha(SOURCE) == SOURCE_SHA, 'M5.8 CSV changed')
    rows = audit(frozen)
    states, parents, alternatives = aggregate(rows)
    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        original = list(csv.DictReader(f))
    metadata = {r['candidate_id']: r for r in original}
    require(len(original) == len(metadata) == 20 and set(metadata) == {r['candidate_id'] for r in parents}, 'Original candidate IDs changed')
    for r in parents:
        m = metadata[r['candidate_id']]
        require(int(m['shortlist_index']) == r['shortlist_index'] and m['library'] == r['library'], 'Candidate metadata mismatch')
        for k in ('canonical_isomeric_smiles', 'egfr_predicted_pic50', 'her2_predicted_pic50', 'pat_utility', 'max_tanimoto_to_fit', 'sa_score', 'pains_alert_count', 'brenk_alert_count'):
            r[k] = m[k]
    with tempfile.TemporaryDirectory(prefix='m5_10c_', dir=ROOT) as tmp:
        staging = Path(tmp) / 'analysis'
        staging.mkdir()
        for name, table in [('job_metrics.csv', rows), ('state_target_metrics.csv', states), ('candidate_metrics.csv', parents), ('protonation_sensitivity.csv', alternatives)]:
            write_csv(staging / name, table)
        report = dict(status='SCORE_AGGREGATION_COMPLETE_STRUCTURAL_ANALYSIS_PENDING',
                      source_sha256={str(p): sha(p) for p in (dock.MANIFEST, EXECUTION, SOURCE)},
                      completed_jobs=len(rows), total_poses=sum(r['pose_count'] for r in rows),
                      pose_count_distribution=dict(sorted(Counter(r['pose_count'] for r in rows).items())),
                      state_target_count=len(states), parent_count=len(parents), alternative_state_target_count=len(alternatives),
                      policy='Median top-ranked Vina score over three fixed seeds; baseline and alternative states separate; original shortlist order preserved.',
                      limitations=['Scores are not experimental affinities or potency.', 'Score consistency does not establish pose consistency.', 'Protonation contrasts also include starting-conformer effects; populations unknown.', 'Single baseline state per parent, not necessarily dominant in solution.', 'No structural filtering, reranking, or cross-target composite score.'],
                      output_hashes={p.name: sha(p) for p in staging.iterdir()})
        ref.write_json(staging / 'analysis_summary.json', report)
        require(not OUT.exists(), 'Output exists')
        staging.rename(OUT)
    print(f"Verified jobs: {len(rows)}; actual poses: {report['total_poses']}")
    print(f'State-target summaries: {len(states)}; parent candidates: {len(parents)}; alternative-target contrasts: {len(alternatives)}')
    print('\nBaseline median scores and seed ranges (kcal/mol), original shortlist order:')
    print('Idx Library       EGFR  range     HER2  range    PAT utility')
    for r in parents:
        print(f"{r['shortlist_index']:02d}  {r['library']:10s} {r['egfr_baseline_median']:7.3f} {r['egfr_baseline_seed_range']:6.3f}  {r['her2_baseline_median']:7.3f} {r['her2_baseline_seed_range']:6.3f}  {r['pat_utility']}")
    print('\nOutput:', OUT)
    print('SCORE AGGREGATION COMPLETE; STRUCTURAL ANALYSIS PENDING')


if __name__ == '__main__':
    main()
