"""M5.9b.3: create an audited, unprotonated EGFR altloc-B receptor variant.

Preserves immutable M5.9a receptor A and deposited PDBs. Replaces only whole
alternate-atom sets in EGFR CYS751/ASP831, from frozen 1M17 chain A. Does
not repair missing residues, add H, assign charges, create PDBQT or dock.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts import audit_m5_redocking_readiness as gate
from scripts import prepare_m5_receptors as m59a

EXPECTED_ALTLOC_RESIDUES = {("CYS", 751, " "), ("ASP", 831, " ")}
EXPECTED_NEAR_EXCLUDED = 7


def atomic_key(atom: m59a.PDBAtom) -> tuple:
    return (atom.chain, atom.resseq, atom.icode, atom.resname, atom.name)


def residue_key(atom: m59a.PDBAtom) -> tuple:
    return (atom.resname, atom.resseq, atom.icode)


def make_variant_b(
    original: list[m59a.PDBAtom], raw_atoms: list[m59a.PDBAtom],
    selected_residues: set[tuple],
) -> tuple[list[str], list[dict]]:
    """Swap complete A atom sets for B using original atom IDs/ordering.

    Atom serials, atom names and chain/residue IDs remain those in the frozen
    A extract; B coordinates/occupancies/temperature factors come from source.
    The output uses blank altloc (a single-coordinate *computational* variant).
    """
    if selected_residues != EXPECTED_ALTLOC_RESIDUES:
        raise gate.AuditError("Missing or unexpected prespecified alternate residues")
    selected = {atomic_key(a): a for a in original}
    if len(selected) != len(original):
        raise gate.AuditError("Duplicate atom keys in source A extract")
    alt: dict[tuple, dict[str, m59a.PDBAtom]] = defaultdict(dict)
    for a in raw_atoms:
        if a.record != "ATOM" or a.chain != "A" or residue_key(a) not in selected_residues:
            continue
        if a.altloc not in {"A", "B"}:
            continue
        key = atomic_key(a)
        if a.altloc in alt[key]:
            raise gate.AuditError("Duplicate alternate atom identity")
        alt[key][a.altloc] = a
    if not alt:
        raise gate.AuditError("No A/B alternate atoms in required residues")
    by_residue = defaultdict(lambda: {"A": set(), "B": set()})
    for key, alternatives in alt.items():
        for branch in alternatives:
            by_residue[(key[3], key[1], key[2])][branch].add(key)
        if set(alternatives) != {"A", "B"}:
            raise gate.AuditError(f"Incomplete A/B atom pair: {key}")
        if key not in selected:
            raise gate.AuditError(f"Alternate atom absent from frozen A extract: {key}")
        if selected[key].altloc != "A":
            raise gate.AuditError("M5.9a did not select altloc A consistently")
        a, b = alternatives["A"], alternatives["B"]
        if (a.element != b.element or abs(a.occupancy - b.occupancy) > 1e-6
                or a.occupancy <= 0):
            raise gate.AuditError("A/B element or occupancy mismatch; manual review required")
    if set(by_residue) != selected_residues:
        raise gate.AuditError("Missing or unexpected A/B alternate residues")
    for resid, atoms in by_residue.items():
        if atoms["A"] != atoms["B"]:
            raise gate.AuditError(f"Incomplete residue alternate conformer: {resid}")
    new_lines = []
    changes = []
    for a in original:
        pair = alt.get(atomic_key(a))
        if pair:
            b = pair["B"]
            # Different original serial numbers are normal; atom names and
            # residue identity were already checked via atomic_key.
            if a.line[:16] != b.line[:16] and a.name != b.name:
                raise gate.AuditError("Alternate atom-name mismatch")
            # Preserve the selected-A serial and atom name. Substitute B atom
            # coordinates, occupancy and temperature. Blank the altloc column
            # because this is a single-conformer *derived* coordinate file.
            updated = a.line[:16] + " " + a.line[17:30] + b.line[30:66] + a.line[66:]
            x = m59a.parse_atom_line(updated)
            if x.coord != b.coord or x.occupancy != b.occupancy or x.altloc.strip():
                raise gate.AuditError("Derived variant atom failed integrity reparse")
            changes.append({
                "residue": f"{a.resname} {a.resseq}", "atom": a.name,
                "a_occupancy": a.occupancy, "b_occupancy": b.occupancy,
                "displacement_A": round(sum((v-w)**2 for v, w in zip(a.coord, b.coord, strict=True))**0.5, 4),
            })
            new_lines.append(updated)
        else:
            # Unlike a docking-ready file, this raw coordinate variant keeps
            # all common atoms and untouched alternate labels outside pocket.
            new_lines.append(a.line)
    if len(changes) != len(alt):
        raise gate.AuditError("Did not replace all alternate positions")
    assert len(new_lines) == len(original)
    for old, new in zip(original, new_lines, strict=True):
        parsed = m59a.parse_atom_line(new)
        if atomic_key(parsed) != atomic_key(old):
            raise gate.AuditError("Receptor atom identity or order changed")
        if atomic_key(old) not in alt and (parsed.coord != old.coord or parsed.occupancy != old.occupancy):
            raise gate.AuditError("Unrelated receptor atom coordinates altered")
    return new_lines, changes


def verify_and_plan(args: argparse.Namespace) -> tuple[dict, list[str], list[dict]]:
    a = gate.read_json(args.m59a_report)
    inventory = gate.verify_files(a, args.raw_dir, args.extracted_dir)
    b = gate.read_json(args.m59b_report)
    c = gate.read_json(args.m59b2_report)
    if b.get("status") != "M5_9B_POCKET_READINESS_AUDITED_REDOCKING_NOT_STARTED":
        raise gate.AuditError("M5.9b readiness incomplete")
    if c.get("status") != "M5_9B2_ALTLOC_COORDINATES_AUDITED_NOT_DOCKING_READY":
        raise gate.AuditError("M5.9b.2 alternate review incomplete")
    if b.get("source", {}).get("m59a_report_sha256") != gate.sha256(args.m59a_report):
        raise gate.AuditError("M5.9b source lineage mismatch")
    if c.get("source", {}).get("m59a_report_sha256") != gate.sha256(args.m59a_report):
        raise gate.AuditError("M5.9b.2 source lineage mismatch")
    if c.get("source", {}).get("m59b_report_sha256") != gate.sha256(args.m59b_report):
        raise gate.AuditError("M5.9b.2 readiness lineage mismatch")
    if c.get("output_csv_sha256") != gate.sha256(args.m59b2_csv):
        raise gate.AuditError("M5.9b.2 raw atom review CSV changed")
    for target in ("egfr", "her2"):
        if c["source"]["raw_pdb_sha256"][target] != inventory[target]["raw_sha256"]:
            raise gate.AuditError("Raw PDB lineage mismatch")
    with args.m59b2_csv.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    near = [r for r in records if r["target"] == "egfr" and r["within_6A"].strip().lower() == "true"]
    if len(near) != EXPECTED_NEAR_EXCLUDED:
        raise gate.AuditError(f"Expected seven near-pocket excluded atoms, saw {len(near)}")
    if {r["residue"] for r in near} != {"CYS 751", "ASP 831"}:
        raise gate.AuditError("Unexpected alternate residues in pocket")
    if len(records) != 14 or any(r["target"] != "egfr" for r in records):
        raise gate.AuditError("Expected 14 EGFR alternate rows only")
    if any(r["selected_counterpart_found"] != "True" for r in near):
        raise gate.AuditError("Missing selected counterpart in near-pocket altlocs")
    original = gate.atoms_from_extract(inventory["egfr"]["protein"])
    raw = gate.atoms_from_extract(inventory["egfr"]["raw"])
    lines, changes = make_variant_b(original, raw, EXPECTED_ALTLOC_RESIDUES)
    source = {
        "raw_1m17_sha256": inventory["egfr"]["raw_sha256"],
        "m59a_report_sha256": gate.sha256(args.m59a_report),
        "m59b_report_sha256": gate.sha256(args.m59b_report),
        "m59b2_report_sha256": gate.sha256(args.m59b2_report),
        "m59b2_csv_sha256": gate.sha256(args.m59b2_csv),
        "original_A_extract_sha256": gate.sha256(inventory["egfr"]["protein"]),
    }
    return source, lines, changes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "build"), default="preflight")
    p.add_argument("--m59a-report", type=Path, default=Path("reports/milestones/M5_9a_receptor_chain_and_pocket_audit.json"))
    p.add_argument("--m59b-report", type=Path, default=Path("reports/milestones/M5_9b_receptor_readiness_audit.json"))
    p.add_argument("--m59b2-report", type=Path, default=Path("reports/milestones/M5_9b2_altloc_pocket_review.json"))
    p.add_argument("--m59b2-csv", type=Path, default=Path("reports/milestones/M5_9b2_altloc_pocket_review_excluded_atoms.csv"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/structures/m5_9a/raw"))
    p.add_argument("--extracted-dir", type=Path, default=Path("data/structures/m5_9a/extracted"))
    p.add_argument("--out", type=Path, default=Path("data/structures/m5_9b3/1M17_chainA_altB_coordinate_only.pdb"))
    p.add_argument("--report", type=Path, default=Path("reports/milestones/M5_9b3_egfr_altloc_variant_audit.json"))
    args = p.parse_args(argv)
    src, lines, changes = verify_and_plan(args)
    result = {
        "source": src,
        "near_pocket_excluded_atoms_reviewed": EXPECTED_NEAR_EXCLUDED,
        "alternate_residues": ["ASP 831", "CYS 751"],
        "complete_a_b_atom_pairs": len(changes),
        "swapped_atoms": changes,
        "original_A_unchanged": True,
        "protonation_performed": False,
        "charges_assigned": False,
        "pdbqt_prepared": False,
        "docking_performed": False,
        "candidate_scoring_performed": False,
        "protonation_or_other_issues_resolved": False,
        "next_gate": "Review A/B variant and select protonation/preparation protocol; then redock references",
    }
    if args.mode == "preflight":
        result["status"] = "M5_9B3_VARIANT_PREFLIGHT_PASSED"
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.out.exists() or args.report.exists():
        raise FileExistsError("Refusing to overwrite previous M5.9b.3 variant evidence")
    body = (
        "REMARK 900 M5.9B3 UNPROTONATED EGFR CHAIN A ALTLOC B COMPUTATIONAL VARIANT\n"
        "REMARK 900 ONLY CYS751 AND ASP831 SWITCHED TO COMPLETE DEPOSITED B ALTERNATES\n"
        "REMARK 900 ALL OTHER ATOMS FROM HASH-VERIFIED M5.9A A EXTRACT\n"
        + "\n".join(lines) + "\nEND\n"
    ).encode("ascii")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)
    result.update({"status": "M5_9B3_EGFR_ALT_B_COORDINATE_VARIANT_SAVED_NOT_DOCKING_READY",
                   "output_pdb": str(args.out),
                   "output_pdb_sha256": hashlib.sha256(body).hexdigest()})
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output_pdb": str(args.out),
                      "report": str(args.report), "swapped_atoms": len(changes),
                      "original_A_unchanged": True, "pdbqt_prepared": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
