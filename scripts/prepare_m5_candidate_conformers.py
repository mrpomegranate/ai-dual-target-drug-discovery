"""Prepare frozen M5.10 protonation states; preserve original neutral coordinates."""
import hashlib
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path('reports/milestones')
MANIFEST = ROOT / 'M5_10a2_protonation_manifest.json'
SOURCE = ROOT / 'M5_8_similarity_080_shortlist_characterization_lowest_conformers.sdf'
CSV = ROOT / 'M5_8_similarity_080_shortlist_characterization_candidate_characterization.csv'
OUT = ROOT / 'M5_10a3_conformers'
HASHES = {
    MANIFEST: '229d17f6b3e02b6ab8a4d2b7797758503a6d30d125e3ef3ca882e4ad340bc88e',
    SOURCE: '0d80fff6e029fac77bdcb0330674306a236dc80f22bc4f8251437669c4402b15',
    CSV: 'df4f920343883699650d51a42d17348d2153a5ec5270844def1091a15b150a29',
}
SEED, NUM_CONFS, MAX_ITERS = 714, 20, 1000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(mol):
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def state_identity(mol):
    # 3D SDF readers can infer tetrahedral tags on protonated amines.
    # The frozen manifest specifies no such N-H+ stereo; ignore only these
    # newly implied tags, never carbon stereochemistry or double-bond stereo.
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        if (atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 1
                and atom.GetTotalNumHs(includeNeighbors=True) > 0):
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return canonical(copy)


def validate(mol, expected):
    require(mol is not None, 'Unreadable molecule')
    require(state_identity(expected) == canonical(expected), 'Explicit protonated nitrogen stereochemistry requires review')
    require(state_identity(mol) == canonical(expected), 'State graph/stereo mismatch')
    require(Chem.GetFormalCharge(mol) == Chem.GetFormalCharge(expected), 'Charge mismatch')
    require(mol.GetNumAtoms() == Chem.AddHs(expected).GetNumAtoms(), 'Atom count mismatch')
    require(Chem.AddHs(mol).GetNumAtoms() == mol.GetNumAtoms(), 'Missing explicit hydrogens')
    require(mol.GetNumConformers() == 1, 'Expected one conformer')
    conf = mol.GetConformer()
    require(conf.Is3D() and np.isfinite(conf.GetPositions()).all(), 'Invalid 3D coordinates')


def embed_charged(expected):
    mol = Chem.AddHs(Chem.Mol(expected))
    mol.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    params.numThreads = 1
    params.enforceChirality = True
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=NUM_CONFS, params=params))
    require(ids, 'No conformers embedded')
    require(AllChem.MMFFHasAllMoleculeParams(mol), 'MMFF94 parameters unavailable')
    results = AllChem.MMFFOptimizeMoleculeConfs(
        mol, numThreads=1, maxIters=MAX_ITERS, mmffVariant='MMFF94')
    actual_ids = [c.GetId() for c in mol.GetConformers()]
    require(ids == actual_ids and len(results) == len(ids), 'Conformer/result mismatch')
    converged = [(float(e), cid) for cid, (status, e) in zip(ids, results)
                 if status == 0 and math.isfinite(e)]
    require(converged, 'No finite converged MMFF94 conformers')
    energy, cid = min(converged)
    selected = Chem.Conformer(mol.GetConformer(cid))
    mol.RemoveAllConformers()
    mol.AddConformer(selected, assignId=True)
    validate(mol, expected)
    return mol, dict(method='ETKDGv3_MMFF94', embedded=len(ids),
                     converged=len(converged), selected_conformer_id=cid,
                     selected_energy_kcal_mol=energy)


def prepare_state(row, parent):
    expected = Chem.MolFromSmiles(row['state_smiles'])
    require(expected is not None, 'Invalid state SMILES')
    require(canonical(parent) == row['parent_smiles'], 'Parent identity mismatch')
    charge = Chem.GetFormalCharge(expected)
    require(charge == row['formal_charge'], 'Manifest charge mismatch')
    require(expected.GetNumHeavyAtoms() == parent.GetNumHeavyAtoms(), 'Heavy atom count changed')
    require(canonical(rdMolStandardize.Uncharger().uncharge(Chem.Mol(expected))) == canonical(parent),
            'Neutralized derivative differs from parent')
    require(Chem.AddHs(expected).GetNumAtoms() - parent.GetNumAtoms() == charge,
            'Unexpected explicit atom count change')
    if row['is_original_state']:
        require(charge == 0, 'Original state is not neutral')
        mol = Chem.Mol(parent)
        details = dict(method='reuse_M5_8', embedded=0, converged=0,
                       selected_conformer_id=None, selected_energy_kcal_mol=None)
    else:
        require(charge in (1, 2), 'Unexpected non-original neutral state')
        mol, details = embed_charged(expected)
    validate(mol, expected)
    mol.SetProp('_Name', row['state_id'])
    for key in ('candidate_id', 'state_id', 'library', 'parent_smiles', 'state_smiles'):
        mol.SetProp(key, row[key])
    mol.SetIntProp('shortlist_index', row['shortlist_index'])
    mol.SetIntProp('formal_charge', charge)
    mol.SetProp('baseline', str(row['baseline']).lower())
    mol.SetProp('preparation_method', details['method'])
    return mol, expected, details


def write_sdf(path, mol):
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)


def main():
    require(not OUT.exists(), f'Refusing to overwrite {OUT}')
    for path, expected_hash in HASHES.items():
        require(sha(path) == expected_hash, f'Frozen input hash mismatch: {path}')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    require(manifest['status'] == 'ENUMERATION_FROZEN_PREPARATION_PENDING', 'Unexpected manifest status')
    rows = manifest['records']
    require(len(rows) == 43 and len({r['state_id'] for r in rows}) == 43, 'State count mismatch')
    require(Counter(r['formal_charge'] for r in rows) == {0: 19, 1: 20, 2: 4}, 'Charge counts mismatch')
    require(sum(r['baseline'] for r in rows) == 20, 'Baseline count mismatch')
    parents = {}
    for mol in Chem.SDMolSupplier(str(SOURCE), removeHs=False, sanitize=True):
        require(mol is not None, 'Invalid parent SDF record')
        name = mol.GetProp('_Name')
        require(name not in parents, 'Duplicate parent ID')
        parents[name] = mol
    require(len(parents) == 20 and set(parents) == {r['candidate_id'] for r in rows}, 'Parent ID mismatch')
    print('RDKit:', rdBase.rdkitVersion, flush=True)
    records = []
    with tempfile.TemporaryDirectory(prefix='m5_10a3_', dir=ROOT) as tmp:
        staging = Path(tmp) / 'conformers'
        staging.mkdir()
        (staging / 'states').mkdir()
        combined = staging / 'all_states.sdf'
        with Chem.SDWriter(str(combined)) as writer:
            for row in rows:
                sid = row['state_id']
                require(sid == row['candidate_id'] + '__' + hashlib.sha256(row['state_smiles'].encode()).hexdigest()[:16],
                        'State ID mismatch')
                require(Path(sid).name == sid and all(c.isalnum() or c in '-_' for c in sid), 'Unsafe state ID')
                parent = parents[row['candidate_id']]
                mol, expected, details = prepare_state(row, parent)
                relative = Path('states') / (sid + '.sdf')
                path = staging / relative
                write_sdf(path, mol)
                recovered = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)[0]
                validate(recovered, expected)
                require(recovered.GetProp('_Name') == sid, 'Export ID mismatch')
                displacement = float(np.max(np.linalg.norm(
                    recovered.GetConformer().GetPositions() - mol.GetConformer().GetPositions(), axis=1)))
                require(displacement < 0.0001, 'SDF export coordinate mismatch')
                if row['is_original_state']:
                    require(np.array_equal(recovered.GetConformer().GetPositions(), parent.GetConformer().GetPositions()),
                            'Neutral coordinates changed')
                writer.write(recovered)
                records.append({**row, **details, 'sdf': relative.as_posix(), 'sha256': sha(path),
                                'heavy_atoms': recovered.GetNumHeavyAtoms(), 'total_atoms': recovered.GetNumAtoms(),
                                'max_export_displacement_angstrom': displacement})
                print(f"Candidate {row['shortlist_index']:02d} | {sid[-16:]} | charge {row['formal_charge']:+d} | "
                      f"{details['method']} | converged {details['converged']}/{details['embedded']}", flush=True)
        combined_mols = list(Chem.SDMolSupplier(str(combined), removeHs=False, sanitize=True))
        require(len(combined_mols) == len(records), 'Combined SDF count mismatch')
        for mol, rec in zip(combined_mols, records):
            validate(mol, Chem.MolFromSmiles(rec['state_smiles']))
            require(mol.GetProp('_Name') == rec['state_id'], 'Combined SDF ID mismatch')
        for path, expected_hash in HASHES.items():
            require(sha(path) == expected_hash, f'Input changed during preparation: {path}')
        report = dict(status='CONFORMERS_PREPARED_PDBQT_PENDING', rdkit_version=rdBase.rdkitVersion,
                      inputs={p.as_posix(): h for p, h in HASHES.items()},
                      parameters=dict(seed=SEED, num_conformers=NUM_CONFS, max_iters=MAX_ITERS,
                                      embedding='ETKDGv3', force_field='MMFF94', threads=1),
                      state_count=len(records), neutral_reused=19, charged_prepared=24,
                      combined_sdf='all_states.sdf', combined_sha256=sha(combined), records=records,
                      limitations=['Charged conformers independently embedded; conformer effects and protonation effects are not isolated.',
                                   'MMFF energies do not establish populations or binding affinity.',
                                   '3D-implied stereotags on N-H+ are not frozen stereochemical identities; ignored only for identity checks.',
                                   'No docking or experimental validation performed.'])
        (staging / 'conformer_manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        require(not OUT.exists(), f'Output appeared during preparation: {OUT}')
        staging.rename(OUT)
    print('Neutral conformers reused: 19')
    print('Charged conformers prepared: 24')
    print('Total validated states: 43')
    print('Manifest:', OUT / 'conformer_manifest.json')
    print('SHA256:', sha(OUT / 'conformer_manifest.json'))
    print('CONFORMER PREPARATION COMPLETE; PDBQT PREPARATION PENDING')


if __name__ == '__main__':
    main()
