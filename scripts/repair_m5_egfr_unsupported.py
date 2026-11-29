"""M5.9b.4c.3: scoped EGFR repair; never overwrite source coordinates."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

SOURCES = {
    'egfr_a': (Path('data/structures/m5_9a/extracted/1M17_chainA_protein_only.pdb'),
               '046b076a9cc7f0ca1f2a3cfaa1322b3bc4fff94b552523baadea3030e09dd0db'),
    'egfr_b': (Path('data/structures/m5_9b3/1M17_chainA_altB_coordinate_only.pdb'),
               'f038cd45b004ddf0f49ce219122eb9347e6f79e460a90a956db37c02b9a17913'),
}
EXPECTED = {
    725: {'N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'OE1', 'OE2'},
    730: {'CG', 'CD', 'CE', 'NZ'},
    961: {'CB', 'CG', 'CD', 'OE1', 'OE2'},
    962: {'CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2'},
    963: {'CB', 'CG', 'SD', 'CE'},
    978: {'CB', 'CG', 'SD', 'CE'},
    994: {'CB', 'CG1', 'CG2', 'CD1'},
}
OUT = Path('data/structures/m5_9b4c3')
REPORT = Path('reports/milestones/M5_9b4c3_egfr_repair.json')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(line):
    return int(line[22:26]), line[12:16].strip()


def xyz(line):
    return tuple(float(line[i:i+8]) for i in (30, 38, 46))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(path, digest):
    require(sha(path) == digest, f'Source hash mismatch: {path}')
    atoms = [line for line in path.read_text().splitlines() if line.startswith('ATOM  ')]
    require(all(line[21] == 'A' and line[26] == ' ' for line in atoms), 'Unexpected chain/insertion code')
    require(len({key(line) for line in atoms}) == len(atoms), 'Duplicate atom keys')
    zero = {key(line) for line in atoms if float(line[54:60]) == 0}
    expected = {(r, a) for r, names in EXPECTED.items() for a in names}
    require(zero == expected, 'Zero occupancy inventory changed')
    require({key(line) for line in atoms if key(line)[0] == 725} == {(725, a) for a in EXPECTED[725]}, 'Unexpected GLU725 atoms')
    kept = [line for line in atoms if key(line) not in zero]
    require(len({key(line)[0] for line in kept}) == 311, 'Unexpected residue count')
    return kept, zero - {(725, a) for a in EXPECTED[725]}


def segment(residue):
    return 'A' if residue <= 724 else 'B' if residue <= 964 else 'C'


def repair(kept, wanted):
    from openmm import Platform, unit
    from pdbfixer import PDBFixer

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'input.pdb'
        lines = []
        prev = None
        for line in kept:
            chain = segment(key(line)[0])
            if prev is not None and chain != prev:
                lines.append('TER')
            lines.append(line[:16] + ' ' + line[17:21] + chain + line[22:])
            prev = chain
        path.write_text('\n'.join(lines + ['TER', 'END']) + '\n')
        fixer = PDBFixer(filename=str(path), platform=Platform.getPlatformByName('CPU'))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        found = {(int(res.id), atom.name) for res, atoms in fixer.missingAtoms.items() for atom in atoms}
        require(found == wanted, f'Unexpected missing atom inventory: {found ^ wanted}')
        fixer.missingTerminals = {}
        fixer.addMissingAtoms(seed=714)
        positions = fixer.positions.value_in_unit(unit.angstrom)
        original = {key(line): line for line in kept}
        generated = {}
        seen = set()
        for atom, pos in zip(fixer.topology.atoms(), positions, strict=True):
            k = (int(atom.residue.id), atom.name)
            require(k not in seen, f'Duplicate output atom {k}')
            seen.add(k)
            p = tuple(float(v) for v in pos)
            require(all(math.isfinite(v) for v in p), f'Nonfinite coordinate {k}')
            if k in original:
                require(math.dist(p, xyz(original[k])) < 0.01, f'Supported atom moved: {k}')
            elif k in wanted:
                generated[k] = (p, atom.element.symbol)
            else:
                raise ValueError(f'Unexpected output atom: {k}')
        require(seen == set(original) | wanted, 'Output atom inventory mismatch')
        require(all(a.residue.chain.id == b.residue.chain.id for a, b in fixer.topology.bonds()), 'Cross-segment bond detected')
    # Use original atom lines verbatim (apart from serial numbering); modeled occupancy
    # is a file-format convention, not experimental evidence. JSON records every modeled atom.
    by_res = {}
    for line in kept:
        by_res.setdefault(key(line)[0], []).append(line)
    output = ['REMARK 900 MODELED ATOMS LISTED IN M5_9b4c3_egfr_repair.json',
              'REMARK 900 MODELED ATOM OCCUPANCY 1.00 IS NOT EXPERIMENTAL EVIDENCE']
    serial = 1
    prev = None
    for r, lines in by_res.items():
        if prev is not None and segment(r) != segment(prev):
            output.append('TER')
        for line in lines:
            output.append(f'ATOM  {serial:5d}' + line[11:])
            serial += 1
        for (res, name), (p, element) in sorted(generated.items()):
            if res != r:
                continue
            atom_name = f' {name:<3}' if len(name) < 4 else name
            output.append(f'ATOM  {serial:5d} {atom_name} {lines[0][17:20]} A{r:4d}    '
                          f'{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2}')
            serial += 1
        prev = r
    all_coords = {k: xyz(line) for k, line in original.items()}
    all_coords.update({k: p for k, (p, _) in generated.items()})
    clashes = []
    for k in generated:
        for other, p in all_coords.items():
            if k != other and math.dist(all_coords[k], p) < 1.0:
                clashes.append([list(k), list(other), math.dist(all_coords[k], p)])
    require(not clashes, f'Severe heavy atom overlaps: {clashes}')
    return '\n'.join(output + ['TER', 'END']) + '\n', [
        {'residue': r, 'atom': a, 'xyz_A': list(p), 'provenance': 'computationally modeled'}
        for (r, a), (p, _) in sorted(generated.items())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['preflight', 'build'], required=True)
    args = parser.parse_args()
    inputs = {name: inspect(path, digest) for name, (path, digest) in SOURCES.items()}
    report = {'status': 'PREFLIGHT_PASSED_NOT_DOCKING_READY', 'seed': 714,
              'platform': 'CPU', 'source_sha256': {name: digest for name, (_, digest) in SOURCES.items()},
              'excluded_residue': 725, 'modeled_atoms_per_variant': 28,
              'artificial_breaks': [[724, 726], [964, 977]], 'protonation_performed': False,
              'docking_performed': False, 'manual_review_required': True}
    if args.mode == 'build':
        results = {name: repair(*data) for name, data in inputs.items()}
        require(all(sha(path) == digest for path, digest in SOURCES.values()), 'Source changed')
        OUT.mkdir(parents=True, exist_ok=True)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        report['receptors'] = {}
        for name, (pdb, modeled) in results.items():
            path = OUT / f'{name}_repaired.pdb'
            path.write_text(pdb, encoding='ascii')
            report['receptors'][name] = {'path': str(path), 'sha256': sha(path), 'modeled_atoms': modeled}
        report['status'] = 'LOCAL_REPAIR_BUILT_MANUAL_REVIEW_REQUIRED_NOT_DOCKING_READY'
        REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
