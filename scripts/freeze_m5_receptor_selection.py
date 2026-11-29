"""M5.9c.7: record the receptor decision without docking or changing inputs."""
from pathlib import Path

import run_m5_seed_sensitivity as sensitivity

OUT = Path('reports/milestones/M5_9c7_receptor_selection.json')
SOURCE = sensitivity.OUT / 'sensitivity_summary.json'


def build_decision():
    require = sensitivity.require
    sha = sensitivity.sha
    frozen = sensitivity.verify_frozen()
    report = sensitivity.load_json(SOURCE)
    require(report['status'] == 'SEED_SENSITIVITY_COMPLETE_MANUAL_REVIEW_REQUIRED',
            'Unexpected sensitivity status')
    require(report['extension_sha256'] == sha(sensitivity.MANIFEST),
            'Sensitivity extension hash mismatch')
    for name, digest in report['artifacts_sha256'].items():
        require(sha(sensitivity.OUT / name) == digest, f'Changed artifact: {name}')
    rows = report['seed_results']
    require(len(rows) == 9, 'Expected nine runs')
    for row in rows:
        require(row['top1_recovered'] == (row['top1_rmsd_angstrom'] <= 2.0),
                'Inconsistent top1 flag')
        require(row['native_like_returned'] == (row['best_rmsd_angstrom'] <= 2.0),
                'Inconsistent best RMSD flag')
        require(row['best_rmsd_angstrom'] <= row['top1_rmsd_angstrom'],
                'Best RMSD exceeds top1 RMSD')
    aggregate = sensitivity.aggregate(rows)
    require(aggregate == report['aggregate'], 'Aggregate statistics mismatch')
    counts = {r['receptor']: (r['top1_successes'], r['native_like_successes'])
              for r in aggregate}
    require(counts == {'egfr_a': (2, 3), 'egfr_b': (0, 3), 'her2': (3, 3)},
            'Results differ from reviewed receptor decision')
    base = sensitivity.load_json(sensitivity.BASE_MANIFEST)
    jobs = {j['name']: j for j in base['jobs']}
    selected = {}
    for name in ('egfr_a', 'her2'):
        job = jobs[name]
        path = job['receptor_path']
        digest = frozen['inputs_sha256'][path]
        require(sha(Path(path)) == digest, f'Receptor hash mismatch: {name}')
        selected[job['target']] = {'receptor': name, 'path': path,
                                  'sha256': digest, 'box': job['box']}
    return {
        'status': 'RECEPTORS_SELECTED_CANDIDATE_PREFLIGHT_PENDING',
        'reference_evidence': {'sensitivity_summary_sha256': sha(SOURCE),
                               'extension_sha256': sha(sensitivity.MANIFEST),
                               'baseline_protocol_sha256': sha(sensitivity.BASE_MANIFEST),
                               'aggregate': aggregate},
        'selected_receptors': selected,
        'excluded_from_primary_screen': {'egfr_b': '0/3 top1 recovery; retain for optional sensitivity'},
        'candidate_policy_proposed': {'seeds': [714, 42, 2026],
                                      'other_settings': {k: v for k, v in base['settings'].items() if k != 'seed'},
                                      'summary': 'Median top-ranked Vina score per molecule and target; report all three scores and range',
                                      'no_experimental_rmsd_for_novel_candidates': True,
                                      'no_cross_target_affinity_claim': True},
        'limitations': ['EGFR A top1 recovery 2/3, HER2 near 2 A threshold in all runs',
                        'Single cognate ligand per target; three seeds only',
                        'Rigid dry receptors; protonation and boundary assumptions',
                        'Selection is conditional exploratory screening, not prospective validation'],
        'candidate_docking_authorized': False,
    }


def main():
    decision = build_decision()
    if OUT.exists():
        sensitivity.require(sensitivity.load_json(OUT) == decision,
                            'Existing selection differs; refusing overwrite')
    else:
        sensitivity.write_json(OUT, decision)
    for target, entry in decision['selected_receptors'].items():
        print(f"{target}: {entry['receptor']} | {entry['sha256']}")
    print(f'Receptor selection: {OUT}')
    print('RECEPTOR SELECTION FROZEN; CANDIDATE PREFLIGHT PENDING')


if __name__ == '__main__':
    main()
