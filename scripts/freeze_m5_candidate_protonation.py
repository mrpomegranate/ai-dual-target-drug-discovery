"""Freeze the enumerated M5.10 candidate states; no conformer changes or docking."""
import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from dimorphite_dl import protonate_smiles
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path('reports/milestones')
SOURCE = ROOT / 'M5_8_similarity_080_shortlist_characterization_candidate_characterization.csv'
OUTPUT = ROOT / 'M5_10a2_protonation_manifest.json'
EXPECTED_SHA = 'df4f920343883699650d51a42d17348d2153a5ec5270844def1091a15b150a29'
EXPECTED_COUNTS = [2,4,4,2,2,1,2,1,1,2,2,1,2,2,4,4,2,2,1,2]
PARAMS = dict(ph_min=7.3, ph_max=7.5, precision=1.0, max_variants=128)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def validate_state(parent, state):
    require(parent.GetNumHeavyAtoms() == state.GetNumHeavyAtoms(), 'Heavy atom count changed')
    charge = Chem.GetFormalCharge(state)
    require(charge in (0, 1, 2), 'Unexpected charge')
    require(Chem.AddHs(state).GetNumAtoms() - Chem.AddHs(parent).GetNumAtoms() == charge,
            'Unexpected proton count change')
    restored = rdMolStandardize.Uncharger().uncharge(Chem.Mol(state))
    require(canonical(restored) == canonical(parent), 'Neutralized state does not match parent graph/stereo')
    return charge


def main():
    versions = {p: version(p) for p in ('dimorphite-dl', 'rdkit')}
    require(versions == {'dimorphite-dl': '2.1.0', 'rdkit': '2026.9.2'}, f'Unexpected versions: {versions}')
    require(hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED_SHA, 'CSV hash mismatch')
    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['shortlist_index']))
    require([int(r['shortlist_index']) for r in rows] == list(range(1, 21)), 'Invalid shortlist indices')
    require(len({r['candidate_id'] for r in rows}) == 20, 'Duplicate candidate IDs')
    records = []
    counts = Counter()
    for row, expected_count in zip(rows, EXPECTED_COUNTS):
        idx = int(row['shortlist_index'])
        parent = Chem.MolFromSmiles(row['canonical_isomeric_smiles'])
        require(parent is not None and Chem.GetFormalCharge(parent) == 0, f'Invalid parent {idx}')
        original = canonical(parent)
        states = {}
        for text in protonate_smiles(original, **PARAMS):
            mol = Chem.MolFromSmiles(text)
            require(mol is not None, f'Invalid state {idx}: {text}')
            state = canonical(mol)
            states[state] = validate_state(parent, mol)
        require(len(states) == expected_count, f'Enumeration count changed for {idx}')
        require((original in states) == (idx != 6), f'Original-state retention changed for {idx}')
        # Same-charge states are distinct; use stable graph-derived IDs.
        for state, charge in sorted(states.items(), key=lambda s: (s[1], s[0])):
            state_id = row['candidate_id'] + '__' + hashlib.sha256(state.encode()).hexdigest()[:16]
            records.append(dict(candidate_id=row['candidate_id'], library=row['library'],
                                shortlist_index=idx, state_id=state_id,
                                parent_smiles=original, state_smiles=state,
                                formal_charge=charge, is_original_state=(state == original),
                                baseline=(state == original or idx == 6),
                                status='enumerated_not_experimentally_validated'))
            counts[charge] += 1
        print(f'Candidate {idx:02d}: {len(states)} states; charges {sorted(set(states.values()))}')
    require(counts == {0: 19, 1: 20, 2: 4}, f'Unexpected charge counts: {counts}')
    require(len({r['state_id'] for r in records}) == 43, 'Duplicate state IDs')
    require(sum(r['baseline'] for r in records) == 20, 'Baseline count mismatch')
    report = dict(status='ENUMERATION_FROZEN_PREPARATION_PENDING', versions=versions,
                  parameters=PARAMS, source_csv=str(SOURCE), source_sha256=EXPECTED_SHA,
                  parent_count=20, state_count=43, charge_counts=dict(counts),
                  baseline_count=20, additional_state_count=23,
                  limitations=['Enumeration is not a measured population or binding-site pKa.',
                               'Baseline preserves original state when enumerated; otherwise sole returned state.',
                               'Additional states are exploratory sensitivity conditions, not independent candidates.',
                               'No selection by docking score; original structures and potency predictions unchanged.'],
                  records=records)
    with OUTPUT.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print('Charge counts:', dict(sorted(counts.items())))
    print('Baseline states: 20; additional states: 23')
    print('Manifest:', OUTPUT)
    print('SHA256:', hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    print('PROTONATION MANIFEST FROZEN; 3D PREPARATION PENDING')


if __name__ == '__main__':
    main()
