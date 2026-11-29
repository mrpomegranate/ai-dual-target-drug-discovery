"""M5.0: fit-only-seeded BRICS candidate generation for the frozen M4 screen.

This stage does NOT score predictions, fit models, change calibration/threshold
rules, or evaluate any reserved potency labels. All curated SMILES may be read
for exact novelty filtering; ONLY FIT potency is allowed to select seed molecules.

Generated structures are computational proposals, not validated inhibitors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import (
    BRICS,
    Descriptors,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

from scripts import run_similarity_rf_cv as m4rf

EXPECTED_SEEDS = 400
EXPECTED_ALL = 10866
EXPECTED_FIT = 5210
M5_POLICY = "M5.0-fit-dual-active-brics-recombination-v1"


@dataclass(frozen=True)
class GenerationConfig:
    seed: int = 714
    requested: int = 1000
    max_enumerated: int = 30000
    fragment_pool: int = 100
    rounds: int = 8
    max_depth: int = 2
    min_mw: float = 180.0
    max_mw: float = 650.0
    min_heavy_atoms: int = 12
    max_heavy_atoms: int = 65
    max_clogp: float = 6.0
    max_tpsa: float = 160.0
    max_hbd: int = 6
    max_hba: int = 12
    max_rotatable: int = 12

    def __post_init__(self) -> None:
        for name in ("requested", "max_enumerated", "fragment_pool", "rounds", "max_depth"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.fragment_pool < 2:
            raise ValueError("At least two fragments are required")
        if self.requested > self.max_enumerated:
            raise ValueError("requested cannot exceed max_enumerated")
        if self.max_depth > 3:
            raise ValueError("max_depth must be <= 3 to bound enumeration")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not (self.min_mw > 0 and self.min_mw < self.max_mw):
            raise ValueError("Invalid molecular-weight limits")
        if self.min_heavy_atoms < 1 or self.min_heavy_atoms >= self.max_heavy_atoms:
            raise ValueError("Invalid heavy-atom limits")
        for name in ("max_clogp", "max_tpsa", "max_hbd", "max_hba", "max_rotatable"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"Invalid property bound {name}")


def canon(mol: Chem.Mol) -> str:
    """Canonical isomeric SMILES from sanitized, single-component molecules."""
    if mol is None:
        raise ValueError("Cannot canonicalize a missing molecule")
    molecule = Chem.Mol(mol)
    Chem.SanitizeMol(molecule)
    if molecule.GetNumAtoms() == 0 or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("Requires nonempty, single-component molecule")
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        raise ValueError("Reject unresolved BRICS attachment atom")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def extract_seeds(
    dataset: Path, metadata: dict[str, dict],
) -> tuple[list[tuple[str, str]], set[str], list[str]]:
    """Select dual-active fit seeds; read NON-FIT SMILES but never NON-FIT potency."""
    m4rf.require_sha(dataset, m4rf.EXPECTED_DATASET, "M4 curated source")
    seen: set[str] = set()
    all_canonical: set[str] = set()
    seeds: list[tuple[str, str]] = []
    fit_smiles: list[str] = []
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
            "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Dataset schema differs from the frozen source")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in seen or sid not in metadata:
                raise ValueError("Duplicate or unexpected molecule identity")
            seen.add(sid)
            info = metadata[sid]
            if (row["scaffold_group_id"] != info["scaffold"]
                    or row["egfr_mask"] != str(info["egfr_mask"])
                    or row["her2_mask"] != str(info["her2_mask"])):
                raise ValueError("Frozen scaffold or target mask changed")
            mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
            if mol is None:
                raise ValueError(f"Unparseable curated SMILES: {sid}")
            smiles = canon(mol)
            all_canonical.add(smiles)
            if info["role"] != "fit":
                continue  # Do not even inspect pIC50 fields for reserved roles.
            fit_smiles.append(smiles)
            if not (info["egfr_mask"] == 1 and info["her2_mask"] == 1):
                continue
            egfr = m4rf._parse_fit_label(row, info["egfr_mask"], "egfr")
            her2 = m4rf._parse_fit_label(row, info["her2_mask"], "her2")
            if egfr > 6.0 and her2 > 6.0:
                seeds.append((sid, smiles))
    if seen != set(metadata) or len(seen) != EXPECTED_ALL:
        raise ValueError("Curated molecule inventory differs from frozen manifest")
    if len(seeds) != EXPECTED_SEEDS:
        raise ValueError(f"Expected exactly {EXPECTED_SEEDS} fit dual-active seeds, got {len(seeds)}")
    if len(fit_smiles) != EXPECTED_FIT:
        raise ValueError(f"Expected exactly {EXPECTED_FIT} fit molecules")
    return sorted(seeds), all_canonical, sorted(fit_smiles)


def seed_fragment_pool(seeds: list[tuple[str, str]]) -> list[str]:
    fragments: set[str] = set()
    for _, smiles in seeds:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Seed SMILES failed to parse")
        fragments.update(BRICS.BRICSDecompose(mol, silent=True))
    # Exclude 'fragments' that contain no BRICS attachment point: those are
    # standalone molecules, not useful for assembling new products.
    valid = []
    for smiles in sorted(fragments):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None and any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
            valid.append(smiles)
    if len(valid) < 2:
        raise ValueError("Too few usable BRICS fragments")
    return valid


def quality(mol: Chem.Mol, config: GenerationConfig) -> dict[str, int | float] | None:
    """Heuristic screening constraints, NOT druglikeness/synthesis guarantees."""
    try:
        smiles = canon(mol)
        check = Chem.MolFromSmiles(smiles)
        if check is None:
            return None
        if any(atom.GetNumRadicalElectrons() or atom.GetIsotope() for atom in check.GetAtoms()):
            return None
        mw = float(Descriptors.MolWt(check))
        heavy = int(check.GetNumHeavyAtoms())
        logp = float(Descriptors.MolLogP(check))
        tpsa = float(rdMolDescriptors.CalcTPSA(check))
        hbd = int(Lipinski.NumHDonors(check))
        hba = int(Lipinski.NumHAcceptors(check))
        rot = int(Lipinski.NumRotatableBonds(check))
        unassigned = sum(tag == "?" for _, tag in Chem.FindMolChiralCenters(
            check, includeUnassigned=True, useLegacyImplementation=False
        ))
        if not (
            config.min_mw <= mw <= config.max_mw
            and config.min_heavy_atoms <= heavy <= config.max_heavy_atoms
            and logp <= config.max_clogp
            and tpsa <= config.max_tpsa
            and hbd <= config.max_hbd
            and hba <= config.max_hba
            and rot <= config.max_rotatable
        ):
            return None
        return {
            "mw": round(mw, 3), "clogp": round(logp, 3),
            "tpsa": round(tpsa, 3), "hbd": hbd, "hba": hba,
            "rotatable": rot, "heavy_atoms": heavy,
            "unassigned_stereocenters": unassigned,
        }
    except (ValueError, RuntimeError):
        return None


def generate(
    fragments: list[str], all_known: set[str], fit_smiles: list[str],
    config: GenerationConfig,
) -> tuple[list[dict], dict[str, int]]:
    """Bounded deterministic BRICS enumeration; reject all known molecules."""
    rng = random.Random(config.seed)
    all_fragments = sorted(set(fragments))
    if len(all_fragments) < 2:
        raise ValueError("Not enough fragments to enumerate")
    if not fit_smiles:
        raise ValueError("Cannot compute nearest-fit similarity with an empty fit reference")
    fp_maker = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True,
    )
    fit_fps = [fp_maker.GetFingerprint(Chem.MolFromSmiles(s)) for s in fit_smiles]
    rows: list[dict] = []
    accepted: set[str] = set()
    counts: Counter = Counter()
    enumerated = 0
    for rnd in range(config.rounds):
        chosen = rng.sample(all_fragments, min(len(all_fragments), config.fragment_pool))
        # Fixed input order and scrambleReagents=False make enumeration stable.
        fragment_mols = [Chem.MolFromSmiles(s) for s in sorted(chosen)]
        for mol in BRICS.BRICSBuild(
            fragment_mols, onlyCompleteMols=True,
            uniquify=True, scrambleReagents=False, maxDepth=config.max_depth,
        ):
            enumerated += 1
            if enumerated > config.max_enumerated:
                break
            try:
                smiles = canon(mol)
            except (ValueError, RuntimeError):
                counts["invalid"] += 1
                continue
            if smiles in all_known:
                counts["existing_curated"] += 1
                continue
            if smiles in accepted:
                counts["duplicate_generated"] += 1
                continue
            descriptors = quality(mol, config)
            if descriptors is None:
                counts["failed_property_filter"] += 1
                continue
            fp = fp_maker.GetFingerprint(Chem.MolFromSmiles(smiles))
            nearest = float(max(DataStructs.BulkTanimotoSimilarity(fp, fit_fps)))
            candidate_id = "BRICS1-" + hashlib.sha256(smiles.encode()).hexdigest()[:24]
            rows.append({
                "candidate_id": candidate_id,
                "canonical_isomeric_smiles": smiles,
                "generation_round": rnd,
                "max_tanimoto_to_fit": round(nearest, 6),
                "passes_exact_novelty": 1,
                "model_scored": 0,
                **descriptors,
            })
            accepted.add(smiles)
            if len(rows) >= config.requested:
                break
        if len(rows) >= config.requested or enumerated >= config.max_enumerated:
            break
    counts["enumerated"] = min(enumerated, config.max_enumerated)
    counts["accepted"] = len(rows)
    return rows, dict(counts)


def validate_receipts(screening: Path, dataset: Path, manifest: Path,
                      cv: Path, freeze: Path) -> dict[str, dict]:
    m4rf.require_sha(dataset, m4rf.EXPECTED_DATASET, "M4 curated dataset")
    metadata = m4rf.load_frozen_metadata(manifest, cv, freeze)
    obj = json.loads(screening.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError("Screening freeze receipt should be JSON object")
    if (obj.get("status") != "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN"
            or obj.get("source_dataset_sha256") != m4rf.EXPECTED_DATASET
            or obj.get("similarity_manifest_sha256") != m4rf.EXPECTED_MANIFEST
            or obj.get("fit_cv_manifest_sha256") != m4rf.EXPECTED_FOLDS
            or obj.get("ensemble_weights") != {"rf": 0.9, "gine": 0.1}
            or obj.get("external_confirmation_obtained") is not False):
        raise ValueError("M4.11 screening receipt differs from frozen evidence")
    if len(metadata) != EXPECTED_ALL:
        raise ValueError("Frozen M4 metadata incomplete")
    return metadata


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        if not rows:
            raise ValueError("No candidates to write")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("reports/milestones")
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/interim/M2_1_scaffold_split_molecules.csv"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/interim/M4_0_similarity_080_candidate_manifest.csv"))
    parser.add_argument("--fit-cv", type=Path,
                        default=base / "M4_1_similarity_080_integrity_fit_cv_folds.csv")
    parser.add_argument("--freeze", type=Path,
                        default=base / "M4_3_similarity_080_FROZEN.json")
    parser.add_argument("--screening-freeze", type=Path,
                        default=base / "M4_11_similarity_080_SCREENING_FROZEN.json")
    parser.add_argument("--out-prefix", type=Path,
                        default=base / "M5_0_similarity_080_BRICS_candidates")
    parser.add_argument("--requested", type=int, default=1000)
    parser.add_argument("--max-enumerated", type=int, default=30000)
    parser.add_argument("--fragment-pool", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=714)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    config = GenerationConfig(
        seed=args.seed, requested=args.requested, max_enumerated=args.max_enumerated,
        fragment_pool=args.fragment_pool, rounds=args.rounds, max_depth=args.max_depth,
    )
    paths = {
        "report": args.out_prefix.with_suffix(".json"),
        "candidates": args.out_prefix.with_name(args.out_prefix.name + "_candidates.csv"),
    }
    if any(path.exists() for path in paths.values()):
        parser.error("Refusing to overwrite an existing M5.0 generation output")
    metadata = validate_receipts(
        args.screening_freeze, args.dataset, args.manifest, args.fit_cv, args.freeze,
    )
    if args.preflight:
        print(json.dumps({
            "status": "M5_0_PREFLIGHT_PASSED",
            "fit_molecules": EXPECTED_FIT,
            "frozen_m4_receipt_sha256": m4rf.sha256_file(args.screening_freeze),
            "potency_labels_parsed": False,
            "model_predictions_calculated": False,
            "config": asdict(config),
        }, indent=2, sort_keys=True))
        return 0
    seeds, all_known, all_fit_smiles = extract_seeds(args.dataset, metadata)
    fragment_pool = seed_fragment_pool(seeds)
    rows, stats = generate(
        fragment_pool, all_known, all_fit_smiles, config,
    )
    if not rows:
        raise ValueError("BRICS enumerated no passing novel candidates; no files written")
    write_csv(paths["candidates"], rows)
    report = {
        "status": ("M5_0_CANDIDATES_GENERATED_NOT_SCORED"
                   if len(rows) >= config.requested else "M5_0_PARTIAL_GENERATION_NOT_SCORED"),
        "policy": M5_POLICY,
        "source_dataset_sha256": m4rf.EXPECTED_DATASET,
        "similarity_manifest_sha256": m4rf.EXPECTED_MANIFEST,
        "screening_freeze_sha256": m4rf.sha256_file(args.screening_freeze),
        "rdkit_version": rdBase.rdkitVersion,
        "seed_molecules": len(seeds),
        "seed_ids_sha256": hashlib.sha256("\n".join(sid for sid, _ in seeds).encode()).hexdigest(),
        "fragments_available": len(fragment_pool),
        "fragment_pool_sha256": hashlib.sha256("\n".join(fragment_pool).encode()).hexdigest(),
        "fingerprint_reference": "all 5,210 fit-only molecules",
        "known_curated_molecules": len(all_known),
        "config": asdict(config),
        "counts": stats,
        "candidate_csv": str(paths["candidates"]),
        "candidate_csv_sha256": m4rf.sha256_file(paths["candidates"]),
        "potency_roles_read": ["fit"],
        "novelty_reference_roles": ["fit", "calibration", "threshold", "validation", "test"],
        "model_predictions_calculated": False,
        "warnings": [
            "Exact novelty is relative to the 10,866 curated molecules only, not the known chemical universe.",
            "BRICS chemical validity does not demonstrate synthesis feasibility, safety or potency.",
            "Unassigned stereocenters are reported but not silently assigned.",
            "Similarity to fit molecules is an applicability proxy, not calibration or activity evidence.",
            "Candidate properties are exploratory filters, not validated medicinal chemistry rules.",
        ],
    }
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    paths["report"].write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "seed_molecules": report["seed_molecules"],
        "fragments_available": report["fragments_available"],
        "counts": report["counts"],
        "outputs": {key: str(value) for key, value in paths.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
