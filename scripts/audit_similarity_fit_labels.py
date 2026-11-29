"""M4.2: audit accepted potency/activity inside similarity FIT folds only.

This is a read-only gate before any M4 model fitting or hyperparameter tuning.
No potency values from calibration, threshold, validation or test are parsed.
Structural roles/folds must match the already generated M4.0/M4.1 hashes.

Run from repo root with `python scripts/audit_similarity_fit_labels.py --help`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

EXPECTED_DATASET_SHA256 = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
EXPECTED_MANIFEST_SHA256 = "ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327"
EXPECTED_FOLDS_SHA256 = "596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86"
EXPECTED_POLICY = "M4.0-morgan2-2048-chiral-scaffold-union-tanimoto-components-v1"
EXPECTED_MOLECULES = 10866
EXPECTED_FIT = 5210
EXPECTED_FOLDS = 5
ACTIVITY_THRESHOLD = 6.0  # strictly greater than 6, IC50 strictly below 1000 nM

MANIFEST_COLUMNS = {
    "m18c_structure_id", "original_scaffold_group_id", "similarity_group_id",
    "outer_role", "development_role", "egfr_mask", "her2_mask",
}
SOURCE_COLUMNS = {
    "m18c_structure_id", "scaffold_group_id", "egfr_mask", "her2_mask",
    "egfr_pic50", "her2_pic50",
}
FOLD_COLUMNS = {
    "m18c_structure_id", "similarity_group_id", "original_scaffold_group_id", "holdout_fold",
}


@dataclass(frozen=True)
class Assignment:
    sid: str
    scaffold: str
    group: str
    role: str
    egfr_mask: int
    her2_mask: int


@dataclass(frozen=True)
class FitLabel:
    sid: str
    scaffold: str
    group: str
    fold: int
    egfr: float | None
    her2: float | None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"{label} checksum mismatch; do not proceed with this protocol")


def parse_mask(value: str) -> int:
    if value not in ("0", "1"):
        raise ValueError(f"Invalid accepted-label mask {value!r}")
    return int(value)


def parse_fit_label(value: str, mask: int, name: str) -> float | None:
    # Call this function exclusively for fit-role source rows.
    if not mask:
        if value.strip():
            raise ValueError(f"Masked FIT label not blank for {name}")
        return None
    if not value.strip():
        raise ValueError(f"Accepted FIT label missing for {name}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite FIT pIC50 for {name}")
    return result


def read_assignments(path: Path, *, expected_n: int = EXPECTED_MOLECULES) -> dict[str, Assignment]:
    assignments: dict[str, Assignment] = {}
    group_roles: dict[str, str] = {}
    scaffold_roles: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not MANIFEST_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("Missing M4 manifest columns")
        for row in reader:
            sid = row["m18c_structure_id"]
            if not sid or sid in assignments:
                raise ValueError("Missing or duplicate manifest molecule ID")
            outer, inner = row["outer_role"], row["development_role"]
            if outer == "train" and inner in ("fit", "calibration", "threshold"):
                role = inner
            elif outer in ("validation", "test") and not inner:
                role = outer
            else:
                raise ValueError(f"Unexpected M4 data role: {sid}")
            scaffold, group = row["original_scaffold_group_id"], row["similarity_group_id"]
            if not scaffold or not group:
                raise ValueError("Missing scaffold/similarity group")
            for key, seen in ((scaffold, scaffold_roles), (group, group_roles)):
                previous = seen.setdefault(key, role)
                if previous != role:
                    raise ValueError("Chemical group spans multiple M4 roles")
            egfr_mask, her2_mask = parse_mask(row["egfr_mask"]), parse_mask(row["her2_mask"])
            if not (egfr_mask or her2_mask):
                raise ValueError("Molecule without accepted target measurements")
            assignments[sid] = Assignment(sid, scaffold, group, role, egfr_mask, her2_mask)
    if len(assignments) != expected_n:
        raise ValueError(f"Expected {expected_n} manifest rows; observed {len(assignments)}")
    return assignments


def read_fit_folds(path: Path, assignments: dict[str, Assignment], n_folds: int = 5) -> dict[str, int]:
    fold_map: dict[str, int] = {}
    seen_groups: dict[str, int] = {}
    seen_scaffolds: dict[str, int] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not FOLD_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("Missing M4 fit CV columns")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in fold_map or sid not in assignments or assignments[sid].role != "fit":
                raise ValueError("Repeated/non-FIT/unknown CV molecule")
            assignment = assignments[sid]
            if (row["similarity_group_id"] != assignment.group or
                    row["original_scaffold_group_id"] != assignment.scaffold):
                raise ValueError("CV group metadata differs from M4 manifest")
            number = int(row["holdout_fold"])
            if not 0 <= number < n_folds:
                raise ValueError("Invalid holdout fold number")
            for group, seen in ((assignment.group, seen_groups), (assignment.scaffold, seen_scaffolds)):
                prev = seen.setdefault(group, number)
                if prev != number:
                    raise ValueError("Scaffold/similarity group divided across FIT CV folds")
            fold_map[sid] = number
    fit_ids = {sid for sid, row in assignments.items() if row.role == "fit"}
    if set(fold_map) != fit_ids or set(fold_map.values()) != set(range(n_folds)):
        raise ValueError("FIT fold manifest does not cover FIT exactly once")
    return fold_map


def read_fit_labels_only(
    source: Path,
    assignments: dict[str, Assignment],
    fold_map: dict[str, int],
) -> tuple[FitLabel, ...]:
    """Check all molecule IDs/masks, but parse measured potency ONLY when role='fit'."""
    seen: set[str] = set()
    labels: list[FitLabel] = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not SOURCE_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("Missing curated source columns")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in seen or sid not in assignments:
                raise ValueError("Unexpected/duplicate curated molecule")
            seen.add(sid)
            assignment = assignments[sid]
            if (row["scaffold_group_id"] != assignment.scaffold or
                    parse_mask(row["egfr_mask"]) != assignment.egfr_mask or
                    parse_mask(row["her2_mask"]) != assignment.her2_mask):
                raise ValueError("Source scaffold or label masks differ from M4 manifest")
            if assignment.role != "fit":
                continue  # Crucial: never access non-FIT potency fields.
            egfr = parse_fit_label(row["egfr_pic50"], assignment.egfr_mask, "EGFR")
            her2 = parse_fit_label(row["her2_pic50"], assignment.her2_mask, "HER2")
            labels.append(FitLabel(sid, assignment.scaffold, assignment.group, fold_map[sid], egfr, her2))
    if seen != set(assignments) or {r.sid for r in labels} != set(fold_map):
        raise ValueError("Source and FIT/CV molecule coverage mismatch")
    return tuple(labels)


def count_classes(records: tuple[FitLabel, ...] | list[FitLabel]) -> dict[str, int]:
    c: Counter[str] = Counter()
    c["molecules"] = len(records)
    for r in records:
        if r.egfr is not None:
            c["egfr_labels"] += 1
            c["egfr_active"] += int(r.egfr > ACTIVITY_THRESHOLD)
            c["egfr_nonactive"] += int(r.egfr <= ACTIVITY_THRESHOLD)
        if r.her2 is not None:
            c["her2_labels"] += 1
            c["her2_active"] += int(r.her2 > ACTIVITY_THRESHOLD)
            c["her2_nonactive"] += int(r.her2 <= ACTIVITY_THRESHOLD)
        if r.egfr is not None and r.her2 is not None:
            c["paired_labels"] += 1
            a, b = r.egfr > ACTIVITY_THRESHOLD, r.her2 > ACTIVITY_THRESHOLD
            if a and b:
                c["dual_active"] += 1
            else:
                c["not_dual_active"] += 1
                if a:
                    c["egfr_only_active"] += 1
                elif b:
                    c["her2_only_active"] += 1
                else:
                    c["neither_active"] += 1
    keys = (
        "molecules", "egfr_labels", "her2_labels", "egfr_active", "egfr_nonactive",
        "her2_active", "her2_nonactive", "paired_labels", "dual_active",
        "not_dual_active", "egfr_only_active", "her2_only_active", "neither_active",
    )
    return {key: c[key] for key in keys}


def audit_fit_folds(labels: tuple[FitLabel, ...], n_folds: int = 5,
                    min_dual_class: int = 10) -> tuple[dict, list[dict], list[str]]:
    totals = count_classes(labels)
    if totals["molecules"] == 0:
        raise ValueError("No FIT molecules")
    rows: list[dict] = []
    warnings: list[str] = []
    for fold in range(n_folds):
        held = [r for r in labels if r.fold == fold]
        train = [r for r in labels if r.fold != fold]
        if not held or not train:
            raise ValueError(f"Empty FIT CV fold {fold}")
        hold = count_classes(held)
        fitting = count_classes(train)
        concentration = max(Counter(r.group for r in held).values()) / len(held)
        if min(hold["dual_active"], hold["not_dual_active"]) < min_dual_class:
            warnings.append(f"fold {fold}: insufficient paired positive/negative labels in holdout")
        if min(fitting["dual_active"], fitting["not_dual_active"]) < min_dual_class:
            warnings.append(f"fold {fold}: insufficient paired positive/negative labels in training")
        if min(hold["egfr_labels"], hold["her2_labels"]) < 20:
            warnings.append(f"fold {fold}: sparse target label coverage")
        if concentration > 0.5:
            warnings.append(f"fold {fold}: >50% holdout in one similarity component; use group-level diagnostics")
        rows.append({
            "fold": fold,
            "train": fitting,
            "holdout": hold,
            "holdout_max_group_fraction": round(concentration, 6),
        })
    return totals, rows, warnings


def verify_provenance(dataset: Path, manifest: Path, folds: Path, candidate: Path,
                      structural: Path, *, strict: bool = True) -> dict:
    if strict:
        require_hash(dataset, EXPECTED_DATASET_SHA256, "M2.1 curated dataset")
        require_hash(manifest, EXPECTED_MANIFEST_SHA256, "M4.0 manifest")
        require_hash(folds, EXPECTED_FOLDS_SHA256, "M4.1 fit CV manifest")
    m4_candidate = json.loads(candidate.read_text(encoding="utf-8"))
    m4_structural = json.loads(structural.read_text(encoding="utf-8"))
    if (m4_candidate.get("policy") != EXPECTED_POLICY or
            m4_candidate.get("manifest_sha256") != sha256_file(manifest) or
            m4_candidate.get("dataset_sha256") != sha256_file(dataset) or
            m4_candidate.get("cross_role_tanimoto_below_cutoff") is not True or
            m4_candidate.get("tanimoto_threshold") != 0.8):
        raise ValueError("M4.0 candidate provenance/integrity mismatch")
    if (m4_structural.get("manifest_sha256") != sha256_file(manifest) or
            m4_structural.get("dataset_sha256") != sha256_file(dataset) or
            m4_structural.get("fit_cv_manifest_sha256") != sha256_file(folds) or
            m4_structural.get("does_not_read_potency") is not True or
            m4_structural.get("status") != "structural_audit_complete_not_frozen"):
        raise ValueError("M4.1 structural report/fit-CV provenance mismatch")
    return {
        "dataset_sha256": sha256_file(dataset),
        "manifest_sha256": sha256_file(manifest),
        "fit_cv_manifest_sha256": sha256_file(folds),
        "similarity_cutoff": m4_candidate["tanimoto_threshold"],
        "grouping_policy": EXPECTED_POLICY,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--structural-json", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--min-dual-class", type=int, default=10)
    args = parser.parse_args(argv)
    if args.min_dual_class < 1:
        raise ValueError("--min-dual-class must be positive")
    evidence = verify_provenance(
        args.dataset, args.manifest, args.fit_cv,
        args.candidate_json, args.structural_json,
    )
    assignments = read_assignments(args.manifest)
    fold_map = read_fit_folds(args.fit_cv, assignments, n_folds=EXPECTED_FOLDS)
    fit_labels = read_fit_labels_only(args.dataset, assignments, fold_map)
    if len(fit_labels) != EXPECTED_FIT:
        raise ValueError(f"Expected {EXPECTED_FIT} FIT molecules")
    totals, fold_summary, warnings = audit_fit_folds(
        fit_labels, n_folds=EXPECTED_FOLDS, min_dual_class=args.min_dual_class
    )
    if (totals["egfr_labels"] != 4343 or totals["her2_labels"] != 1524 or
            totals["paired_labels"] != 657):
        raise ValueError("FIT target-label availability differs from M4.0 candidate counts")
    report = {
        "status": "fit_only_activity_audit_complete_review_before_freeze",
        "provenance": evidence,
        "activity_rule": "pIC50 > 6.0 (IC50 < 1000 nM), both targets observed for paired class",
        "reads_potency_roles": ["fit"],
        "non_fit_potency_read": False,
        "fit_totals": totals,
        "fit_cv_folds": fold_summary,
        "warnings": warnings,
        "ready_for_rf_gine_cv": all(
            min(fold["holdout"]["dual_active"], fold["holdout"]["not_dual_active"]) >= args.min_dual_class
            and min(fold["train"]["dual_active"], fold["train"]["not_dual_active"]) >= args.min_dual_class
            and min(fold["holdout"]["egfr_labels"], fold["holdout"]["her2_labels"]) >= 20
            for fold in fold_summary
        ),
        "notes": [
            "No model was trained and no threshold was tuned in this step.",
            "Calibration, threshold, validation and retrospective test potency were not parsed.",
            "CV fold 0 is chemically concentrated; report molecule-weighted and group-aware metrics.",
            "Retrospective M4 testing on M2.1 molecules will not be pristine independent confirmation.",
        ],
    }
    out_path = args.out_prefix.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
