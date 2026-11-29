"""M5.9b-2: read-only EGFR/HER2 crystallographic alternate-location review.

No receptor conversion, protonation, docking, potency labels, or model loading.
Sources and extracts must match the M5.9a hash-verified evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
from math import dist
from pathlib import Path

from scripts import audit_m5_redocking_readiness as gate
from scripts import prepare_m5_receptors as m59a

DISTANCE_A = 6.0
TARGETS = ("egfr", "her2")


def identity(atom: m59a.PDBAtom) -> tuple[str, int, str, str, str]:
    return (atom.chain, atom.resseq, atom.icode, atom.resname, atom.name)


def nearest_heavy(atom: m59a.PDBAtom, ligand: list[m59a.PDBAtom]) -> float:
    coords = [x.coord for x in ligand if x.element not in {"H", "D"}]
    if not coords:
        raise gate.AuditError("Reference ligand has no heavy atoms")
    return min(dist(atom.coord, coord) for coord in coords)


def alternate_atom_rows(
    raw_atoms: list[m59a.PDBAtom],
    protein_atoms: list[m59a.PDBAtom],
    ligand_atoms: list[m59a.PDBAtom],
    chain: str,
) -> list[dict]:
    """Describe excluded raw alternate coordinates and their selected counterparts."""
    original_protein = [a for a in raw_atoms if a.record == "ATOM" and a.chain == chain]
    selected = {identity(a): a for a in protein_atoms}
    rows = []
    for alt in original_protein:
        if not alt.altloc.strip() or alt.altloc == "A":
            continue
        chosen = selected.get(identity(alt))
        distance_to_ligand = nearest_heavy(alt, ligand_atoms)
        rows.append({
            "chain": alt.chain,
            "residue": f"{alt.resname} {alt.resseq}{alt.icode.strip()}",
            "atom": alt.name,
            "excluded_altloc": alt.altloc.strip(),
            "excluded_occupancy": alt.occupancy,
            "excluded_min_ligand_A": round(distance_to_ligand, 4),
            "within_6A": distance_to_ligand <= DISTANCE_A,
            "selected_counterpart_found": chosen is not None,
            "selected_altloc": chosen.altloc.strip() if chosen else None,
            "selected_occupancy": chosen.occupancy if chosen else None,
            "selected_min_ligand_A": round(nearest_heavy(chosen, ligand_atoms), 4) if chosen else None,
            "alternate_displacement_A": round(dist(chosen.coord, alt.coord), 4) if chosen else None,
            "excluded_more_occupied_than_selected": (alt.occupancy > chosen.occupancy) if chosen else None,
        })
    return sorted(rows, key=lambda x: (x["excluded_min_ligand_A"], x["residue"], x["atom"], x["excluded_altloc"]))


def inspect_target(
    *,
    target: str,
    raw_path: Path,
    protein_path: Path,
    ligand_path: Path,
    prior: dict,
) -> tuple[dict, list[dict]]:
    raw = gate.atoms_from_extract(raw_path)
    protein = gate.atoms_from_extract(protein_path)
    ligand = gate.atoms_from_extract(ligand_path)
    if not ligand or not protein:
        raise gate.AuditError("Missing extracted ligand or receptor atoms")
    if any(a.chain != "A" for a in protein):
        raise gate.AuditError("Expected selected receptor chain A")
    rows = alternate_atom_rows(raw, protein, ligand, "A")
    near = [row for row in rows if row["within_6A"]]
    expected_count = prior.get("alternate_location_atoms_excluded")
    expected_near = prior.get("excluded_alternate_atoms_within_6A")
    if len(rows) != expected_count or len(near) != expected_near:
        raise gate.AuditError("Alternate-location counts differ from frozen M5.9b readiness audit")
    if target == "egfr" and (len(rows) != 14 or len(near) != 7):
        raise gate.AuditError("Expected exactly 14 excluded EGFR altloc atoms, 7 within 6 Å")
    if target == "her2" and rows:
        raise gate.AuditError("Unexpected HER2 alternate-location coordinates")
    summary = {
        "target": target,
        "excluded_altloc_atoms": len(rows),
        "excluded_within_6A": len(near),
        "near_altloc_residues": sorted({r["residue"] for r in near}),
        "near_atoms_with_selected_counterpart": sum(r["selected_counterpart_found"] for r in near),
        "near_atoms_without_selected_counterpart": sum(not r["selected_counterpart_found"] for r in near),
        "near_excluded_more_occupied_than_selected": sum(r["excluded_more_occupied_than_selected"] is True for r in near),
        "interpretation": "manual_pocket_conformation_review_required" if near else "no_excluded_altloc_in_6A",
    }
    return summary, [{"target": target, **row} for row in rows]


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "inspect"), default="preflight")
    parser.add_argument("--m59a-report", type=Path, default=Path("reports/milestones/M5_9a_receptor_chain_and_pocket_audit.json"))
    parser.add_argument("--m59b-report", type=Path, default=Path("reports/milestones/M5_9b_receptor_readiness_audit.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/structures/m5_9a/raw"))
    parser.add_argument("--extracted-dir", type=Path, default=Path("data/structures/m5_9a/extracted"))
    parser.add_argument("--out-prefix", type=Path, default=Path("reports/milestones/M5_9b2_altloc_pocket_review"))
    args = parser.parse_args(argv)
    a = gate.read_json(args.m59a_report)
    verified = gate.verify_files(a, args.raw_dir, args.extracted_dir)
    b = gate.read_json(args.m59b_report)
    if b.get("status") != "M5_9B_POCKET_READINESS_AUDITED_REDOCKING_NOT_STARTED":
        raise gate.AuditError("M5.9b readiness status invalid")
    if b.get("source", {}).get("m59a_report_sha256") != gate.sha256(args.m59a_report):
        raise gate.AuditError("M5.9b readiness report does not match M5.9a audit")
    audits = b.get("receptors", [])
    if len(audits) != 2 or {r.get("target") for r in audits} != set(TARGETS):
        raise gate.AuditError("M5.9b audit must contain both receptors")
    for r in audits:
        if b["source"]["raw_pdb_sha256"].get(r["target"]) != verified[r["target"]]["raw_sha256"]:
            raise gate.AuditError("M5.9b source raw PDB hash mismatch")
    source = {"m59a_report_sha256": gate.sha256(args.m59a_report),
              "m59b_report_sha256": gate.sha256(args.m59b_report),
              "raw_pdb_sha256": b["source"]["raw_pdb_sha256"]}
    if args.mode == "preflight":
        result = {"status": "M5_9B2_ALTLOC_PREFLIGHT_PASSED", "source": source,
                  "no_receptor_modifications": True, "no_docking": True}
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    out_json = args.out_prefix.with_suffix(".json")
    out_csv = args.out_prefix.with_name(args.out_prefix.name + "_excluded_atoms.csv")
    if out_json.exists() or out_csv.exists():
        raise FileExistsError("Refusing overwrite of prior alternate-location evidence")
    summaries, rows = [], []
    for target in TARGETS:
        v = verified[target]
        prev = next(r for r in audits if r["target"] == target)
        summary, details = inspect_target(
            target=target, raw_path=v["raw"], protein_path=v["protein"],
            ligand_path=v["ligand"], prior=prev)
        summaries.append(summary)
        rows.extend(details)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["target", "chain", "residue", "atom", "excluded_altloc",
                  "excluded_occupancy", "excluded_min_ligand_A", "within_6A",
                  "selected_counterpart_found", "selected_altloc", "selected_occupancy",
                  "selected_min_ligand_A", "alternate_displacement_A",
                  "excluded_more_occupied_than_selected"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "M5_9B2_ALTLOC_COORDINATES_AUDITED_NOT_DOCKING_READY",
              "source": source, "summary": summaries,
              "output_csv": str(out_csv), "output_csv_sha256": gate.sha256(out_csv),
              "no_receptor_modifications": True,
              "no_docking_or_candidate_selection": True,
              "next_gate": "Review EGFR near-pocket alternate conformations and select a documented receptor variant before docking"}
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
