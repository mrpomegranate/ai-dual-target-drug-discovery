"""Read-only independent check of exported EGFR torsion optimization."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

REPORTS = Path('reports/milestones')
repair = json.loads((REPORTS / 'M5_9b4c3_egfr_repair.json').read_text())
opt = json.loads((REPORTS / 'M5_9b4d1b_arg962_optimization.json').read_text())


def read(path):
    atoms = {}
    for line in path.read_text().splitlines():
        if not line.startswith('ATOM  ') or line[76:78].strip() in ('H', 'D'):
            continue
        key = (line[21], int(line[22:26]), line[26], line[17:20], line[12:16].strip())
        assert key not in atoms, key
        atoms[key] = np.array([float(line[i:i+8]) for i in (30, 38, 46)])
    return atoms


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for name, entry in opt['receptors'].items():
    source, output = Path(entry['source']), Path(entry['output'])
    assert digest(source) == entry['source_sha256'] == repair['receptors'][name]['sha256']
    assert digest(output) == entry['output_sha256']
    before, after = read(source), read(output)
    assert before.keys() == after.keys()
    modeled = {(x['residue'], x['atom']) for x in repair['receptors'][name]['modeled_atoms']}
    changed = {k for k in before if not np.array_equal(before[k], after[k])}
    assert {(k[1], k[4]) for k in changed} == {(962, x) for x in entry['modified_atoms']}
    assert all((k[1], k[4]) in modeled for k in changed)
    keys = list(after)
    mk = [k for k in keys if (k[1], k[4]) in modeled]
    assert len(mk) == 28
    distances = cdist([after[k] for k in mk], [after[k] for k in keys])
    contacts = set()
    minimum = float('inf')
    for i, a in enumerate(mk):
        for j, b in enumerate(keys):
            if a[:4] == b[:4]:
                continue
            d = float(distances[i, j])
            minimum = min(minimum, d)
            if d < 2.5:
                contacts.add(tuple(sorted((a, b))))
    print(f'{name}: modeled={len(mk)}, changed={len(changed)}, minimum cross-residue distance={minimum:.3f} A, contacts below 2.5 A={len(contacts)}')
    for pair in sorted(contacts):
        print(pair)
    assert not contacts
print('INDEPENDENT OPTIMIZED RECEPTOR CONTACT AUDIT PASSED')
