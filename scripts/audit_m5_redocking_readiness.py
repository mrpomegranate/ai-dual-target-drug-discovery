"""M5.9b: immutable receptor pocket-integrity and docking-software readiness gate.

Never docks, protonates, adds charges, repairs loops, or consumes potency labels.
Interprets M5.9a coordinates and source PDBs without altering frozen artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

from scripts import prepare_m5_receptors as m59a

EXPECTED_RAW = {
    "1M17": "5b020cd186307d657de80611793554b074f6936a3443d33f81d9b1a58004962e",
    "3RCD": "4c2efb08c0d1719f11c0346bd04393f9251b30ecb4f46db045827daef34f0c12",
}
EXPECTED_PDB = {
    "egfr": ("1M17", "A", "AQ4", 29),
    "her2": ("3RCD", "A", "03P", 38),
}
NEAR_POCKET_ANGSTROM = 8.0
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"})


class AuditError(ValueError):
    """An input changed or a receptor-source assumption is violated."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return obj


def atoms_from_extract(path: Path) -> list[m59a.PDBAtom]:
    return [m59a.parse_atom_line(line) for line in path.read_text(encoding="ascii").splitlines()
            if line.startswith(("ATOM  ", "HETATM"))]


def min_distance(left: list[m59a.PDBAtom], right: list[m59a.PDBAtom]) -> float | None:
    if not left or not right:
        return None
    a = np.array([x.coord for x in left], dtype=float)
    b = np.array([x.coord for x in right], dtype=float)
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)).min())


def contiguous_missing_segments(rows: list[str]) -> list[dict]:
    """Group depositor-reported missing residues by consecutive PDB residue number."""
    nums: list[int] = []
    for raw in rows:
        parts = raw.split()
        if len(parts) != 2 or not parts[1].lstrip("-").isdigit():
            raise AuditError(f"Unrecognized depositor missing-residue description: {raw}")
        nums.append(int(parts[1]))
    if len(nums) != len(set(nums)):
        raise AuditError("Duplicate missing-residue numbers")
    segments: list[dict] = []
    for num in sorted(nums):
        if not segments or num > segments[-1]["last"] + 1:
            segments.append({"first": num, "last": num, "count": 1})
        else:
            segments[-1]["last"] = num
            segments[-1]["count"] += 1
    return segments


def match_expected_receptor(entry: dict) -> tuple[str, str, str, int]:
    target = entry.get("target")
    if target not in EXPECTED_PDB:
        raise AuditError("Unexpected receptor target")
    pdb, chain, ligand, ligand_heavy = EXPECTED_PDB[target]
    if (entry.get("pdb_id") != pdb or entry.get("protein_chain") != chain
            or entry.get("co_crystal_ligand") != ligand
            or entry.get("selected_ligand_heavy_atoms") != ligand_heavy):
        raise AuditError(f"Unexpected {target} receptor or reference ligand identity")
    return pdb, chain, ligand, ligand_heavy


def verify_files(report: dict, raw_dir: Path, extracted_dir: Path) -> dict[str, dict]:
    if report.get("status") != "M5_9A_CHAIN_EXTRACTION_COMPLETE_NOT_DOCKING_READY":
        raise AuditError("M5.9a extraction not complete")
    if report.get("potency_labels_parsed") is not False or report.get("models_or_candidates_modified") is not False:
        raise AuditError("M5.9a evidence does not maintain provenance restrictions")
    if report.get("safe_to_claim_validated_docking") is not False:
        raise AuditError("M5.9a wrongly claims validated docking")
    prior = report.get("prior_provenance", {})
    if prior.get("curated_dataset_sha256") != m59a.EXPECTED_DATASET:
        raise AuditError("M5.9a curated data lineage changed")
    if prior.get("m4_screening_sha256") != m59a.EXPECTED_M4_SCREENING:
        raise AuditError("M5.9a screening lineage changed")
    if prior.get("shortlist_sha256") != m59a.EXPECTED_SHORTLIST:
        raise AuditError("M5.9a shortlist lineage changed")
    entries = report.get("receptors")
    if not isinstance(entries, list) or len(entries) != 2:
        raise AuditError("Expected exactly two receptors")
    by_target: dict[str, dict] = {}
    for entry in entries:
        pdb, chain, ligand, _ = match_expected_receptor(entry)
        target = entry["target"]
        if target in by_target:
            raise AuditError("Duplicate receptor")
        raw_path = raw_dir / f"{pdb}.pdb"
        raw_hash = EXPECTED_RAW[pdb]
        if not raw_path.is_file() or sha256(raw_path) != raw_hash:
            raise AuditError(f"Source PDB {pdb} has changed or is missing")
        if entry.get("source_raw", {}).get("sha256") != raw_hash:
            raise AuditError(f"M5.9a report records a different {pdb} source")
        stem = f"{pdb}_chain{chain}"
        expected_names = {
            "protein": f"{stem}_protein_only.pdb",
            "ligand": f"{stem}_{ligand}_reference.pdb",
            "box": f"{stem}_box_PROPOSAL.txt",
        }
        for label, name in expected_names.items():
            path = extracted_dir / name
            info = entry.get("output_files", {}).get(label, {})
            if not path.is_file() or info.get("sha256") != sha256(path):
                raise AuditError(f"M5.9a {target} {label} extract missing or modified")
        by_target[target] = {"entry": entry, "raw": raw_path, "raw_sha256": raw_hash,
                             "protein": extracted_dir / expected_names["protein"],
                             "ligand": extracted_dir / expected_names["ligand"],
                             "box": extracted_dir / expected_names["box"]}
    if set(by_target) != set(EXPECTED_PDB):
        raise AuditError("Both EGFR and HER2 required")
    return by_target


def _residue_atoms(protein: list[m59a.PDBAtom], residue_number: int) -> list[m59a.PDBAtom]:
    return [a for a in protein if a.resseq == residue_number and a.element not in {"H", "D"}]


def inspect_receptor(entry: dict, raw_path: Path, protein_path: Path,
                     ligand_path: Path) -> dict:
    pdb, chain, lig_code, heavy_count = match_expected_receptor(entry)
    protein = atoms_from_extract(protein_path)
    ligand = [a for a in atoms_from_extract(ligand_path) if a.element not in {"H", "D"}]
    raw_atoms = [m59a.parse_atom_line(line) for line in raw_path.read_text(encoding="ascii").splitlines()
                 if line.startswith(("ATOM  ", "HETATM"))]
    if len(ligand) != heavy_count or any(a.resname != lig_code or a.chain != chain for a in ligand):
        raise AuditError("Reference ligand changed")
    if len(protein) != entry.get("protein_atoms_written") or any(a.chain != chain for a in protein):
        raise AuditError("Protein extract changed")
    if any(a.record != "ATOM" for a in protein):
        raise AuditError("Nonprotein atoms found in protein extract")
    if (len(entry.get("missing_residues_reported_by_depositors", [])) !=
            len(set(entry.get("missing_residues_reported_by_depositors", [])))):
        raise AuditError("Duplicate missing-residue entries")
    segments = contiguous_missing_segments(entry.get("missing_residues_reported_by_depositors", []))
    for s in segments:
        left = _residue_atoms(protein, s["first"] - 1)
        right = _residue_atoms(protein, s["last"] + 1)
        dl = min_distance(left, ligand)
        dr = min_distance(right, ligand)
        near = any(d is not None and d < NEAR_POCKET_ANGSTROM for d in (dl, dr))
        s.update({"before_residue": s["first"] - 1, "before_ligand_min_A": dl,
                  "after_residue": s["last"] + 1, "after_ligand_min_A": dr,
                  "both_flanks_observed": bool(left and right),
                  "flanking_residue_within_8A": near,
                  "interpretation": ("review_pocket_proximity" if near else
                                     "unmodeled_segment_no_near_flank_observed")})
    pocket_numbers = {int(row.split()[1].rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
                      for row in entry.get("pocket_residues_within_4A", [])}
    missing_backbone = []
    for number in sorted(pocket_numbers):
        observed = _residue_atoms(protein, number)
        names = {a.name for a in observed}
        missed = sorted(BACKBONE_ATOMS - names)
        if missed:
            missing_backbone.append({"residue_number": number, "atoms": missed})
    raw_protein = [a for a in raw_atoms if a.record == "ATOM" and a.chain == chain]
    dropped_altloc = [a for a in raw_protein if a.altloc.strip() not in {"", "A"}]
    zero_occ = [a for a in protein if a.occupancy == 0]
    zero_occ_near = [a for a in zero_occ if min_distance([a], ligand) is not None
                     and min_distance([a], ligand) <= 6.0]
    altloc_near = [a for a in dropped_altloc if min_distance([a], ligand) is not None
                   and min_distance([a], ligand) <= 6.0]
    if len(zero_occ) != entry.get("zero_occupancy_protein_atoms"):
        raise AuditError("Zero-occupancy source count differs from M5.9a")
    if len(dropped_altloc) != entry.get("protein_altloc_atoms_excluded"):
        raise AuditError("Alternate-location count differs from M5.9a")
    if sorted(f"{a.resname} {a.resseq} {a.name}" for a in zero_occ_near) != sorted(
            entry.get("zero_occupancy_protein_atoms_within_6A", [])):
        raise AuditError("Zero-occupancy pocket proximity differs from M5.9a")
    # This is a coordinate audit, NOT an automatic protein repair or docking gate.
    return {
        "target": entry["target"], "pdb_id": pdb, "protein_chain": chain,
        "reference_ligand": lig_code,
        "ligand_heavy_atoms": len(ligand),
        "depositor_missing_segments": segments,
        "missing_segment_count": len(segments),
        "missing_segments_near_ligand_by_flank": sum(s["flanking_residue_within_8A"] for s in segments),
        "missing_pocket_residue_backbone": missing_backbone,
        "zero_occupancy_protein_atoms_total": len(zero_occ),
        "zero_occupancy_atoms_within_6A": len(zero_occ_near),
        "alternate_location_atoms_excluded": len(dropped_altloc),
        "excluded_alternate_atoms_within_6A": len(altloc_near),
        "water_within_4A_by_m59a": entry.get("waters_within_4A"),
        "minimum_ligand_protein_heavy_distance_A": min_distance(
            [a for a in protein if a.element not in {"H", "D"}], ligand),
        "manual_review_required": True,
        "protonated": False, "docking_ready": False, "redocking_validated": False,
    }


def environment_inventory() -> dict:
    packages = {name: importlib.util.find_spec(name) is not None
                for name in ("rdkit", "meeko", "vina", "openmm", "pdbfixer")}
    executables = {name: shutil.which(name) for name in
                   ("vina", "mk_prepare_receptor.py", "mk_prepare_ligand.py",
                    "mk_export.py", "reduce2", "reduce2.py", "obabel")}
    return {"python_packages_importable": packages, "executables_on_path": executables,
            "note": "Availability is not validated receptor preparation; versions and output quality must be checked."}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "inspect", "software"), default="preflight")
    p.add_argument("--m59a-report", type=Path, default=Path("reports/milestones/M5_9a_receptor_chain_and_pocket_audit.json"))
    p.add_argument("--m59a-raw", type=Path, default=Path("data/structures/m5_9a/raw"))
    p.add_argument("--m59a-extracted", type=Path, default=Path("data/structures/m5_9a/extracted"))
    p.add_argument("--output", type=Path, default=Path("reports/milestones/M5_9b_receptor_readiness_audit.json"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    report = read_json(args.m59a_report)
    verified = verify_files(report, args.m59a_raw, args.m59a_extracted)
    info = {"m59a_report_sha256": sha256(args.m59a_report),
            "raw_pdb_sha256": {target: row["raw_sha256"] for target, row in verified.items()}}
    if args.mode == "preflight":
        result = {"status": "M5_9B_PREFLIGHT_PASSED", "source": info,
                  "no_potency_labels_parsed": True, "no_models_loaded": True,
                  "no_preparation_or_docking_performed": True}
    elif args.mode == "software":
        result = {"status": "M5_9B_SOFTWARE_INVENTORY_ONLY", "source": info,
                  "software": environment_inventory()}
    else:
        if args.output.exists():
            raise FileExistsError("Refusing to overwrite previous M5.9b audit")
        audited = [inspect_receptor(verified[k]["entry"], verified[k]["raw"],
                                    verified[k]["protein"], verified[k]["ligand"])
                   for k in ("egfr", "her2")]
        result = {"status": "M5_9B_POCKET_READINESS_AUDITED_REDOCKING_NOT_STARTED",
                  "source": info, "receptors": audited,
                  "preparation_policy_proposal": {
                      "target": "validate source-pocket integrity then prepare with explicit protonation policy",
                      "reference_ligand": "preserve crystallographic heavy-atom coordinates and bond-order mapping",
                      "water": "omit for initial dry-pocket baseline; record EGFR nearby water for sensitivity analysis",
                      "zero_occupancy": "never silently use unsupported atoms in final receptor; document handling",
                      "missing_loop": "inspect flanking residues; do not automatically fill unmodeled loops",
                      "receptor_chains": "EGFR 1M17 A and HER2 3RCD A only",
                      "vina_box": "use frozen M5.9a ligand-centered proposed box, then validate by redocking",
                      "docking": "not yet performed; heavy-atom symmetry-aware pose RMSD <=2.0A proposed validation gate",
                  },
                  "evidence_status": {"redocking_performed": False,
                                      "receptor_preparation_performed": False,
                                      "potency_labels_parsed": False,
                                      "frozen_M4_or_M5_shortlist_modified": False,
                                      "ready_for_candidate_docking": False},
                  "software_inventory": environment_inventory()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                               encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
