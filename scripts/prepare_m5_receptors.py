"""M5.9a: audit and extract experimental EGFR/HER2 docking *source* receptors.

Does not dock, protonate, assign charges, repair loops, mutate models, or read labels.
Explicit network access occurs ONLY in --mode fetch for two whitelisted RCSB PDBs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

EXPECTED_DATASET = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
EXPECTED_M4_SCREENING = "1bb07ecd30bc3f9ba7ac9239e7a46dd8fe26480a0548d7c64fd326bd55c5744a"
EXPECTED_SHORTLIST = "ca09df357c680081b4ca47a48712a671714914c69f447f7f1fca36f82eac7d7e"
POCKET_CONTACT_ANGSTROM = 4.0
WATER_CONTACT_ANGSTROM = 4.0
BOX_PADDING_ANGSTROM = 6.0
BOX_MIN_SIDE_ANGSTROM = 24.0


@dataclass(frozen=True)
class ReceptorSpec:
    target: str
    pdb_id: str
    protein_chain: str
    ligand_resname: str
    ligand_resseq: int
    ligand_heavy_atom_count: int
    expected_resolution_angstrom: float


RECEPTORS = (
    ReceptorSpec("egfr", "1M17", "A", "AQ4", 999, 29, 2.60),
    ReceptorSpec("her2", "3RCD", "A", "03P", 9001, 38, 3.21),
)


@dataclass(frozen=True)
class PDBAtom:
    record: str
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    element: str
    occupancy: float
    coord: tuple[float, float, float]
    line: str


class AuditError(ValueError):
    """Violation of the evidence-preserving receptor extraction protocol."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    item = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(item, dict):
        raise TypeError(f"Expected JSON object at {path}")
    return item


def validate_m58(report: Path, csv_file: Path, sdf_file: Path, m4_receipt: Path) -> dict:
    """Verify earlier frozen evidence; never inspect IC50 or any CSV/SDF content."""
    record = read_json(report)
    prov = record.get("input_provenance", {})
    if record.get("status") != "M5_8_STRUCTURAL_CHARACTERIZATION_COMPLETE_NOT_DOCKING":
        raise AuditError("M5.8 is not a completed characterization report")
    if record.get("experimental_potency_parsed") is not False:
        raise AuditError("M5.8 did not establish inference-only status")
    if record.get("no_model_training_or_reranking") is not True:
        raise AuditError("M5.8 did not establish its frozen model/shortlist status")
    if int(record.get("summary", {}).get("candidates", -1)) != 20:
        raise AuditError("M5.8 expected exactly 20 shortlisted molecules")
    if (prov.get("curated_dataset_sha256") != EXPECTED_DATASET
            or prov.get("shortlist_sha256") != EXPECTED_SHORTLIST
            or prov.get("m4_screening_sha256") != EXPECTED_M4_SCREENING):
        raise AuditError("M5.8 source/shortlist lineage is not the frozen M4/M5 pipeline")
    hashes = record.get("output_hashes", {})
    for label, path in (("csv", csv_file), ("sdf", sdf_file)):
        if not path.is_file() or hashes.get(label) != sha256(path):
            raise AuditError(f"M5.8 {label.upper()} missing or modified")
    if not m4_receipt.is_file() or sha256(m4_receipt) != EXPECTED_M4_SCREENING:
        raise AuditError("M4.11 screening receipt missing or modified")
    if read_json(m4_receipt).get("status") != "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN":
        raise AuditError("M4.11 screening status is not frozen")
    return {
        "m58_report_sha256": sha256(report),
        "m58_csv_sha256": hashes["csv"],
        "m58_sdf_sha256": hashes["sdf"],
        "m4_screening_sha256": EXPECTED_M4_SCREENING,
        "curated_dataset_sha256": EXPECTED_DATASET,
        "shortlist_sha256": EXPECTED_SHORTLIST,
    }


def parse_atom_line(line: str) -> PDBAtom:
    if line[:6].strip() not in {"ATOM", "HETATM"}:
        raise AuditError("Not a PDB coordinate line")
    if len(line) < 54:
        raise AuditError("Truncated PDB coordinate line")
    try:
        coords = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        if not np.isfinite(coords).all():
            raise AuditError("Nonfinite atom coordinates")
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not element:
            # Atom names in PDB records are element-aligned; conservative fallback.
            element = re.sub(r"[^A-Za-z]", "", line[12:16]).upper()[:1]
        return PDBAtom(
            record=line[:6].strip(), serial=int(line[6:11]),
            name=line[12:16].strip(), altloc=line[16:17],
            resname=line[17:20].strip(), chain=line[21:22],
            resseq=int(line[22:26]), icode=line[26:27],
            element=element,
            occupancy=float(line[54:60]) if line[54:60].strip() else 1.0,
            coord=coords, line=line.rstrip("\r\n"),
        )
    except (ValueError, IndexError) as exc:
        raise AuditError("Malformed PDB atom coordinate record") from exc


def parse_missing_residues(lines: list[str], chain: str) -> list[str]:
    """Read author-supplied REMARK 465, not inferred from coordinate gaps."""
    result: list[str] = []
    for line in lines:
        if not line.startswith("REMARK 465"):
            continue
        pieces = line.split()
        if (len(pieces) >= 5 and pieces[3] == chain
                and pieces[4].lstrip("-").isdigit()
                and len(pieces[2]) == 3 and pieces[2].isalpha()):
            result.append(f"{pieces[2]} {pieces[4]}")
    return result


def parse_pdb(text: str, expected_pdb: str) -> tuple[list[str], list[PDBAtom], float | None]:
    lines = text.splitlines()
    header = next((row for row in lines if row.startswith("HEADER")), "")
    if header[62:66].strip().upper() != expected_pdb:
        raise AuditError(f"PDB header ID mismatch; expected {expected_pdb}")
    atoms = [parse_atom_line(row) for row in lines
             if row.startswith(("ATOM  ", "HETATM"))]
    if not atoms:
        raise AuditError("No PDB atomic coordinates")
    if len(atoms) != len({atom.serial for atom in atoms}):
        raise AuditError("Duplicate PDB serials; multi-model structures not supported")
    matches = re.findall(r"REMARK\s+2\s+RESOLUTION\.\s+([0-9.]+)\s+ANGSTROMS", text)
    resolution = float(matches[0]) if matches else None
    return lines, atoms, resolution


def heavy(atoms: list[PDBAtom]) -> list[PDBAtom]:
    return [atom for atom in atoms if atom.element not in {"H", "D"}]


def _minimum_distances(a: list[PDBAtom], b: list[PDBAtom]) -> np.ndarray:
    left = np.array([atom.coord for atom in a], dtype=float)
    right = np.array([atom.coord for atom in b], dtype=float)
    if not len(left) or not len(right):
        return np.empty(len(left))
    return np.sqrt(((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=2)).min(axis=1)


def _to_pdb(rows: list[str], metadata: str, conect: list[str] | None = None) -> str:
    return "REMARK 900 M5.9A READ-ONLY COORDINATE EXTRACTION; NOT DOCKING-READY\n" + (
        "REMARK 900 " + metadata + "\n"
    ) + "\n".join(rows) + "\n" + ("\n".join(conect) + "\n" if conect else "") + "END\n"


def analyze_structure(text: str, spec: ReceptorSpec) -> tuple[dict, dict[str, str]]:
    lines, atoms, resolution = parse_pdb(text, spec.pdb_id)
    if resolution is None or abs(resolution - spec.expected_resolution_angstrom) > 0.025:
        raise AuditError("PDB resolution differs from prespecified receptor source")
    raw_protein = [a for a in atoms if a.record == "ATOM" and a.chain == spec.protein_chain]
    raw_ligand = [a for a in atoms if a.record == "HETATM"
                  and a.chain == spec.protein_chain and a.resname == spec.ligand_resname
                  and a.resseq == spec.ligand_resseq]
    if not raw_protein:
        raise AuditError("Selected receptor chain has no protein atoms")
    if not raw_ligand:
        raise AuditError("Selected reference ligand is missing")
    if any(a.altloc.strip() not in {"", "A"} for a in raw_ligand):
        raise AuditError("Reference ligand altlocs are ambiguous; manual review required")
    protein_altlocs = [a for a in raw_protein if a.altloc.strip() not in {"", "A"}]
    protein = [a for a in raw_protein if a.altloc.strip() in {"", "A"}]
    lig = [a for a in raw_ligand if a.altloc.strip() in {"", "A"}]
    if len(heavy(lig)) != spec.ligand_heavy_atom_count:
        raise AuditError("Reference ligand heavy atom count differs from curated structure")
    if len({a.serial for a in lig}) != len(lig):
        raise AuditError("Repeated ligand atoms")
    protein_heavy, ligand_heavy = heavy(protein), heavy(lig)
    if not protein_heavy:
        raise AuditError("Selected receptor has no heavy protein atoms")
    lig_xyz = np.array([a.coord for a in ligand_heavy], dtype=float)
    center = lig_xyz.mean(axis=0)
    size = np.maximum(BOX_MIN_SIDE_ANGSTROM, np.ptp(lig_xyz, axis=0) + 2 * BOX_PADDING_ANGSTROM)
    protein_min_dist = _minimum_distances(protein_heavy, ligand_heavy)
    contact_atoms = [p for p, d in zip(protein_heavy, protein_min_dist, strict=True)
                     if d <= POCKET_CONTACT_ANGSTROM]
    contact_residues = sorted({(p.resseq, p.icode, p.resname) for p in contact_atoms})
    waters = [a for a in atoms if a.record == "HETATM" and a.resname in {"HOH", "WAT"}
              and a.chain == spec.protein_chain]
    near_waters = [a for a, d in zip(waters, _minimum_distances(waters, ligand_heavy), strict=True)
                   if d <= WATER_CONTACT_ANGSTROM] if waters else []
    other_hetero = [a for a in atoms if a.record == "HETATM"
                    and a.chain == spec.protein_chain
                    and a.resname not in {spec.ligand_resname, "HOH", "WAT"}]
    zero_occ_protein = [a for a in protein if a.occupancy == 0]
    zero_occ_near_ligand = [a for a, d in zip(protein_heavy, protein_min_dist, strict=True)
                            if a.occupancy == 0 and d <= 6.0]
    observed_residues = sorted({a.resseq for a in protein})
    gaps = [f"{left + 1}-{right - 1}" for left, right in pairwise(observed_residues)
            if right > left + 1]
    ligand_copies = sorted({f"{a.chain}:{a.resseq}{a.icode.strip()}" for a in atoms
                            if a.record == "HETATM" and a.resname == spec.ligand_resname})
    ligand_serials = {a.serial for a in lig}
    conect = []
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        chunks = [line[j:j + 5] for j in range(6, len(line), 5)]
        try:
            serials = [int(x) for x in chunks if x.strip()]
        except ValueError:
            continue
        if serials and serials[0] in ligand_serials:
            keep = [serials[0], *[x for x in serials[1:] if x in ligand_serials]]
            if len(keep) >= 2:
                conect.append("CONECT" + "".join(f"{i:5d}" for i in keep))
    box = {
        "center_x": round(float(center[0]), 4),
        "center_y": round(float(center[1]), 4),
        "center_z": round(float(center[2]), 4),
        "size_x": round(float(size[0]), 4),
        "size_y": round(float(size[1]), 4),
        "size_z": round(float(size[2]), 4),
    }
    warnings = [
        "Protein extract is a coordinate-only, unprotonated structure: NOT docking-ready PDBQT.",
        "Hydrogens, protonation states, histidine tautomers, charges, and waters require review.",
        "Unmodeled residues were not rebuilt; examine whether any missing loop borders the pocket.",
        "A single ligand-bound chain was chosen; other chains and assembly contacts were excluded.",
        "Suggested box is ligand-centered only; refine and validate using reference-ligand redocking.",
        "RCSB mutation count does not verify sequence or experimental construct identity.",
    ]
    if protein_altlocs:
        warnings.append("Nonblank/non-A protein alternate locations omitted; inspect before docking.")
    if zero_occ_protein:
        warnings.append("Protein atoms with zero occupancy retained; manual inspection required.")
    if near_waters:
        warnings.append("Crystallographic waters near reference ligand omitted from protein-only extract.")
    if other_hetero:
        warnings.append("Other hetero atoms omitted from protein-only extract.")
    report = {
        "target": spec.target, "pdb_id": spec.pdb_id,
        "resolution_angstrom": resolution, "protein_chain": spec.protein_chain,
        "co_crystal_ligand": spec.ligand_resname,
        "co_crystal_ligand_resseq": spec.ligand_resseq,
        "ligand_copies_in_original_asymmetric_unit": ligand_copies,
        "protein_atoms_written": len(protein),
        "protein_residues_observed": len({(a.resseq, a.icode) for a in protein}),
        "selected_ligand_heavy_atoms": len(ligand_heavy),
        "selected_ligand_atoms_written": len(lig),
        "missing_residues_reported_by_depositors": parse_missing_residues(lines, spec.protein_chain),
        "unmodeled_numbering_gaps": gaps,
        "pocket_residues_within_4A": [f"{name} {num}{icode.strip()}" for num, icode, name in contact_residues],
        "pocket_protein_heavy_atoms_within_4A": len(contact_atoms),
        "zero_occupancy_protein_atoms": len(zero_occ_protein),
        "zero_occupancy_protein_atoms_within_6A": [
            f"{a.resname} {a.resseq} {a.name}" for a in zero_occ_near_ligand
        ],
        "protein_altloc_atoms_excluded": len(protein_altlocs),
        "waters_in_chain": len(waters), "waters_within_4A": len(near_waters),
        "other_hetero_atoms_excluded": len(other_hetero),
        "reference_ligand_conect_records": len(conect),
        "proposed_vina_box_angstrom": box,
        "warnings": warnings, "manual_review_required": True,
        "protonated": False, "charge_assigned": False, "docking_ready": False,
        "redocking_validated": False,
    }
    files = {
        "protein": _to_pdb([a.line for a in protein],
                           f"{spec.pdb_id} CHAIN {spec.protein_chain} PROTEIN ATOMS ONLY"),
        "ligand": _to_pdb([a.line for a in lig],
                          f"{spec.pdb_id} {spec.ligand_resname} REFERENCE COORDINATES",
                          conect),
        "box": ("# M5.9a proposed ligand-centered bounding box; NOT validated\n"
                + "\n".join(f"{k} = {v:.4f}" for k, v in box.items()) + "\n"),
    }
    return report, files


def fetch_raw(raw_dir: Path) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for spec in RECEPTORS:
        path = raw_dir / f"{spec.pdb_id}.pdb"
        if path.exists():
            text = path.read_text(encoding="ascii")
            parse_pdb(text, spec.pdb_id)
            receipt[spec.pdb_id] = {"path": str(path), "sha256": sha256(path), "source": "existing_local_file"}
            continue
        url = f"https://files.rcsb.org/download/{spec.pdb_id}.pdb"
        request = Request(url, headers={"User-Agent": "M5.9a-provenance-audit/1.0"})
        with urlopen(request, timeout=45) as response:
            data = response.read(6_000_000)
        if len(data) < 2000 or len(data) >= 6_000_000:
            raise AuditError("RCSB file size implausible")
        text = data.decode("ascii")
        parse_pdb(text, spec.pdb_id)
        path.write_bytes(data)
        receipt[spec.pdb_id] = {"path": str(path), "sha256": sha256(path), "source": url}
    return receipt


def planned_output_paths(prepared_dir: Path, report_file: Path) -> list[Path]:
    paths = [report_file]
    for spec in RECEPTORS:
        stem = f"{spec.pdb_id}_chain{spec.protein_chain}"
        paths.extend((prepared_dir / f"{stem}_protein_only.pdb",
                      prepared_dir / f"{stem}_{spec.ligand_resname}_reference.pdb",
                      prepared_dir / f"{stem}_box_PROPOSAL.txt"))
    return paths


def prepare(raw_dir: Path, prepared_dir: Path, report_file: Path, provenance: dict) -> dict:
    files = planned_output_paths(prepared_dir, report_file)
    existing = [str(p) for p in files if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing M5.9a outputs: " + ", ".join(existing))
    results = []
    pending: dict[Path, bytes] = {}
    for spec in RECEPTORS:
        path = raw_dir / f"{spec.pdb_id}.pdb"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run --mode fetch first")
        content = path.read_bytes()
        report, extracted = analyze_structure(content.decode("ascii"), spec)
        stem = f"{spec.pdb_id}_chain{spec.protein_chain}"
        outputs = {
            "protein": prepared_dir / f"{stem}_protein_only.pdb",
            "ligand": prepared_dir / f"{stem}_{spec.ligand_resname}_reference.pdb",
            "box": prepared_dir / f"{stem}_box_PROPOSAL.txt",
        }
        for key, output in outputs.items():
            pending[output] = extracted[key].encode("ascii")
        report["source_raw"] = {"path": str(path), "sha256": sha256(path),
                                "url": f"https://files.rcsb.org/download/{spec.pdb_id}.pdb"}
        report["output_files"] = {
            key: {"path": str(p), "sha256": hashlib.sha256(pending[p]).hexdigest()}
            for key, p in outputs.items()
        }
        results.append(report)
    body = {
        "status": "M5_9A_CHAIN_EXTRACTION_COMPLETE_NOT_DOCKING_READY",
        "scope": "EGFR/HER2 experimental chain/ligand coordinate audit only",
        "prior_provenance": provenance,
        "receptors": results,
        "protocol": {
            "fixed_chains": [asdict(spec) for spec in RECEPTORS],
            "pocket_contact_angstrom": POCKET_CONTACT_ANGSTROM,
            "box_min_side_angstrom": BOX_MIN_SIDE_ANGSTROM,
            "box_padding_angstrom_each_side": BOX_PADDING_ANGSTROM,
            "altloc_policy": "retain blank/A; report excluded alternates; fail on ligand alternates",
            "water_policy": "excluded from protein extract but counted in audit",
            "protein_policy": "only ATOM records of explicitly chosen chain",
            "reference_ligand_policy": "unmodified co-crystal ligand HETATM coordinates + ligand CONECT",
            "protonation_and_charge": "NOT PERFORMED",
            "loop_repair": "NOT PERFORMED",
            "docking_and_redocking": "NOT PERFORMED",
        },
        "manual_review_required": True,
        "safe_to_claim_validated_docking": False,
        "potency_labels_parsed": False,
        "models_or_candidates_modified": False,
    }
    pending[report_file] = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    for path, data in pending.items():
        path.write_bytes(data)
    return body


def arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "fetch", "prepare"), default="preflight")
    p.add_argument("--m58-report", type=Path, default=Path(
        "reports/milestones/M5_8_similarity_080_shortlist_characterization.json"))
    p.add_argument("--m58-csv", type=Path, default=Path(
        "reports/milestones/M5_8_similarity_080_shortlist_characterization_candidate_characterization.csv"))
    p.add_argument("--m58-sdf", type=Path, default=Path(
        "reports/milestones/M5_8_similarity_080_shortlist_characterization_lowest_conformers.sdf"))
    p.add_argument("--m4-freeze", type=Path, default=Path(
        "reports/milestones/M4_11_similarity_080_SCREENING_FROZEN.json"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/structures/m5_9a/raw"))
    p.add_argument("--prepared-dir", type=Path, default=Path("data/structures/m5_9a/extracted"))
    p.add_argument("--report", type=Path, default=Path(
        "reports/milestones/M5_9a_receptor_chain_and_pocket_audit.json"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = arg_parser().parse_args(argv)
    prov = validate_m58(args.m58_report, args.m58_csv, args.m58_sdf, args.m4_freeze)
    if args.mode == "preflight":
        result = {
            "status": "M5_9A_PREFLIGHT_PASSED", "candidate_count": 20,
            "provenance": prov,
            "selected": [{"pdb_id": r.pdb_id, "target": r.target,
                          "chain": r.protein_chain, "ligand": r.ligand_resname}
                         for r in RECEPTORS],
            "network_used": False, "models_loaded": False, "potency_labels_parsed": False,
        }
    elif args.mode == "fetch":
        result = {"status": "M5_9A_SOURCE_PDBS_FETCHED", "files": fetch_raw(args.raw_dir),
                  "potency_labels_parsed": False}
    else:
        body = prepare(args.raw_dir, args.prepared_dir, args.report, prov)
        result = {"status": body["status"], "report": str(args.report),
                  "receptors": [{"target": r["target"], "pdb_id": r["pdb_id"],
                                 "protein_chain": r["protein_chain"],
                                 "ligand": r["co_crystal_ligand"],
                                 "protein_atoms": r["protein_atoms_written"],
                                 "pocket_residues": len(r["pocket_residues_within_4A"]),
                                 "missing_residues": len(r["missing_residues_reported_by_depositors"]),
                                 "zero_occupancy_atoms": r["zero_occupancy_protein_atoms"]}
                                for r in body["receptors"]]}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
