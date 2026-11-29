"""Geometric ARG962 side-chain optimization; run from repository root."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

SEED = 714
ROOT = Path('data/structures')
OUT = ROOT / 'm5_9b4d1b'
NAMES = ['CA', 'CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2']
AXES = [(0, 1, range(2, 8)), (1, 2, range(3, 8)),
        (2, 3, range(4, 8)), (3, 4, range(5, 8))]
BONDS = [('N','CA'), ('CA','C'), ('C','O'), ('CA','CB'),
         ('CB','CG'), ('CG','CD'), ('CD','NE'), ('NE','CZ'),
         ('CZ','NH1'), ('CZ','NH2')]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def xyz(line):
    return np.array([float(line[i:i+8]) for i in (30,38,46)])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def optimize(name, prior):
    source = ROOT / f'm5_9b4c3/{name}_repaired.pdb'
    require(digest(source) == prior['sha256'], 'Source hash mismatch')
    require({a['atom'] for a in prior['modeled_atoms'] if a['residue']==962}
            == set(NAMES[1:]), 'Unexpected modeled ARG962 inventory')
    lines = source.read_text().splitlines()
    indices, backbone, environment = {}, {}, []
    for i, line in enumerate(lines):
        if not line.startswith('ATOM  ') or line[76:78].strip() in ('H','D'):
            continue
        atom = line[12:16].strip()
        if line[21]=='A' and int(line[22:26])==962:
            require(line[17:20]=='ARG', 'Expected ARG962')
            if atom in NAMES:
                require(atom not in indices, 'Duplicate ARG962 atom')
                indices[atom] = i
            elif atom in ('N','C','O'):
                backbone[atom] = xyz(line)
            else:
                raise ValueError(f'Unexpected ARG962 atom {atom}')
        else:
            environment.append(xyz(line))
    require(set(indices)==set(NAMES) and set(backbone)=={'N','C','O'},
            'Incomplete ARG962')
    original = np.array([xyz(lines[indices[n]]) for n in NAMES])
    environment = np.array(environment)
    local = environment[np.linalg.norm(environment-original[0],axis=1)<15]
    graph = {}
    for a,b in BONDS:
        graph.setdefault(a,set()).add(b)
        graph.setdefault(b,set()).add(a)
    pairs = []
    for i,a in enumerate(NAMES[2:],2):
        excluded = {a} | graph[a]
        for neighbor in graph[a]:
            excluded |= graph[neighbor]
        for b in NAMES + list(backbone):
            if b in excluded or (b in NAMES and NAMES.index(b)>i):
                continue
            pairs.append((i,b))

    def transform(angles):
        coords = original.copy()
        for angle,(a,b,moving) in zip(angles,AXES):
            moving = list(moving)
            origin = coords[a].copy()
            axis = coords[b]-origin
            axis /= np.linalg.norm(axis)
            coords[moving] = Rotation.from_rotvec(axis*angle).apply(
                coords[moving]-origin)+origin
        return coords

    def internal(coords):
        return np.array([np.linalg.norm(coords[i]-(coords[NAMES.index(b)]
                         if b in NAMES else backbone[b])) for i,b in pairs])

    def objective(angles):
        coords = transform(angles)
        ext = np.maximum(0,2.8-cdist(coords[1:],local))
        intr = np.maximum(0,2.5-internal(coords))
        return 100*(np.sum(ext**2)+np.sum(intr**2))+0.1*np.sum(angles**2)

    result = differential_evolution(objective,[(-np.pi,np.pi)]*4,
                                    seed=SEED,maxiter=300,popsize=12,
                                    tol=1e-7,polish=True,workers=1)
    optimized = np.round(transform(result.x),3)
    before = cdist(original[1:],environment)
    after = cdist(optimized[1:],environment)
    errors = [abs(np.linalg.norm(original[NAMES.index(a)]-original[NAMES.index(b)])
                  -np.linalg.norm(optimized[NAMES.index(a)]-optimized[NAMES.index(b)]))
              for a,b in BONDS if a in NAMES and b in NAMES]
    entry = {
        'source': str(source),
        'source_sha256': digest(source),
        'seed': SEED,
        'objective_before': float(objective(np.zeros(4))),
        'objective_after': float(result.fun),
        'optimizer_converged': bool(result.success),
        'torsion_adjustments_degrees': np.degrees(result.x).tolist(),
        'minimum_distance_before_A': float(before.min()),
        'minimum_distance_after_A': float(after.min()),
        'contacts_below_2_5_A_before': int(np.sum(before < 2.5)),
        'contacts_below_2_5_A_after': int(np.sum(after < 2.5)),
        'minimum_internal_distance_before_A': float(internal(original).min()),
        'minimum_internal_distance_after_A': float(internal(optimized).min()),
        'maximum_bond_length_change_A': float(max(errors)),
    }
    print(name, json.dumps(entry,indent=2),flush=True)
    require(after.min()>=2.5,'External contact gate failed')
    require(internal(optimized).min()>=2.5,'Internal contact gate failed')
    require(max(errors)<0.005,'Bond preservation gate failed')
    require(np.array_equal(original[:2],optimized[:2]),'Fixed atoms moved')
    output = lines.copy()
    for atom,coords in zip(NAMES[2:],optimized[2:]):
        i=indices[atom]
        output[i]=lines[i][:30]+''.join(f'{v:8.3f}' for v in coords)+lines[i][54:]
    changed={i for i,(a,b) in enumerate(zip(lines,output)) if a!=b}
    require(changed<={indices[n] for n in NAMES[2:]},'Unexpected change')
    entry['modified_atoms']=[n for n in NAMES[2:] if indices[n] in changed]
    return output,entry


def main():
    prior=json.loads(Path('reports/milestones/M5_9b4c3_egfr_repair.json').read_text())
    results={n:optimize(n,prior['receptors'][n]) for n in ('egfr_a','egfr_b')}
    OUT.mkdir(parents=True,exist_ok=True)
    report = {
        'status': 'TORSION_OPTIMIZED_NOT_DOCKING_READY',
        'method': 'Geometric side-chain torsion optimization',
        'residue': 962,
        'receptors': {},
        'protonation_performed': False,
        'docking_performed': False,
        'manual_review_required': True,
    }
    for name,(lines,entry) in results.items():
        path=OUT/f'{name}_optimized.pdb'
        path.write_text('\n'.join(lines)+'\n',encoding='ascii')
        entry.update(output=str(path),output_sha256=digest(path))
        report['receptors'][name]=entry
    path=Path('reports/milestones/M5_9b4d1b_arg962_optimization.json')
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('ARG962 TORSION OPTIMIZATION PASSED\nReport:',path)


if __name__=='__main__':
    main()
