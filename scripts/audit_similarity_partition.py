"""M4.1: read-only structural and label-availability audit of M4.0 partitions.

No measured potency is read. Existing M2.1 artifacts are never rewritten.
Runs five GroupKFold splits on FIT ONLY (grouped by similarity components).
The new retrospective test partition remains unexamined for potency labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

EXPECTED_DATASET_SHA256 = (
    "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
)
EXPECTED_MOLECULES = 10866
EXPECTED_POLICY = "M4.0-morgan2-2048-chiral-scaffold-union-tanimoto-components-v1"
VALID_OUTER = frozenset(("train", "validation", "test"))
VALID_INNER = frozenset(("fit", "calibration", "threshold"))
MANIFEST_REQUIRED = {
    "m18c_structure_id", "original_scaffold_group_id", "similarity_group_id",
    "outer_role", "development_role", "egfr_mask", "her2_mask",
}
SOURCE_REQUIRED = {
    "m18c_structure_id", "scaffold_group_id", "egfr_mask", "her2_mask",
}


@dataclass(frozen=True)
class Assignment:
    sid: str
    scaffold: str
    similarity: str
    outer: str
    inner: str
    egfr: int
    her2: int

    @property
    def role(self) -> str:
        return self.inner if self.outer == "train" else self.outer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _parse_mask(value: str) -> int:
    if value not in ("0", "1"):
        raise ValueError(f"Invalid target mask: {value!r}")
    return int(value)


def read_manifest(path: Path) -> tuple[Assignment, ...]:
    out = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not MANIFEST_REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("M4.0 manifest missing required columns")
        for row in reader:
            sid = row["m18c_structure_id"]
            outer, inner = row["outer_role"], row["development_role"]
            if not sid or sid in seen:
                raise ValueError("Missing or duplicate molecule ID in M4.0 manifest")
            seen.add(sid)
            if outer not in VALID_OUTER:
                raise ValueError(f"Invalid outer role for {sid}: {outer}")
            if (outer == "train" and inner not in VALID_INNER) or (
                outer != "train" and inner != ""
            ):
                raise ValueError(f"Invalid role nesting for {sid}")
            if not row["similarity_group_id"] or not row["original_scaffold_group_id"]:
                raise ValueError(f"Missing chemical grouping for {sid}")
            egfr, her2 = _parse_mask(row["egfr_mask"]), _parse_mask(row["her2_mask"])
            if not (egfr or her2):
                raise ValueError(f"No accepted target measurements for {sid}")
            out.append(Assignment(
                sid, row["original_scaffold_group_id"], row["similarity_group_id"],
                outer, inner, egfr, her2,
            ))
    return tuple(out)


def audit_source_identity(path: Path, assignments: tuple[Assignment, ...]) -> None:
    """Verify M4 manifest against unchanged curated identities and masks only."""
    by_id = {a.sid: a for a in assignments}
    if len(by_id) != len(assignments):
        raise ValueError("Duplicate manifest IDs")
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not SOURCE_REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("Source dataset missing required columns")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in seen or sid not in by_id:
                raise ValueError(f"Source identity differs from manifest: {sid}")
            seen.add(sid)
            a = by_id[sid]
            if (row["scaffold_group_id"] != a.scaffold or
                _parse_mask(row["egfr_mask"]) != a.egfr or
                _parse_mask(row["her2_mask"]) != a.her2):
                raise ValueError(f"Source scaffold or target masks differ: {sid}")
    if seen != set(by_id):
        raise ValueError("Molecule identity coverage mismatch")


def audit_groups(assignments: tuple[Assignment, ...]) -> dict:
    if not assignments:
        raise ValueError("Empty M4.0 manifest")
    by_role: dict[str, list[Assignment]] = defaultdict(list)
    group_roles = {}
    scaffold_roles = {}
    for a in assignments:
        by_role[a.role].append(a)
        for name, key, store in (
            ("similarity", a.similarity, group_roles),
            ("scaffold", a.scaffold, scaffold_roles),
        ):
            prior = store.setdefault(key, a.role)
            if prior != a.role:
                raise ValueError(f"{name} group spans roles: {key}: {prior} and {a.role}")
    expected_roles = VALID_INNER | {"validation", "test"}
    if set(by_role) != expected_roles:
        raise ValueError(f"Missing roles: {sorted(expected_roles - set(by_role))}")
    output = {}
    for role in ("fit", "calibration", "threshold", "validation", "test"):
        rows = by_role[role]
        sizes = Counter(a.similarity for a in rows)
        ranked = sizes.most_common(3)
        output[role] = {
            "molecules": len(rows),
            "similarity_groups": len(sizes),
            "original_scaffolds": len({a.scaffold for a in rows}),
            "egfr_labels_available": sum(a.egfr for a in rows),
            "her2_labels_available": sum(a.her2 for a in rows),
            "paired_labels_available": sum(a.egfr * a.her2 for a in rows),
            "largest_component_size": ranked[0][1],
            "largest_component_fraction": round(ranked[0][1] / len(rows), 6),
            "top_three_fraction": round(sum(x[1] for x in ranked) / len(rows), 6),
            "top_three_groups": [{"group": gid, "molecules": size} for gid, size in ranked],
        }
    return output


def make_fit_folds(assignments: tuple[Assignment, ...], n_splits: int = 5):
    fit = tuple(sorted((a for a in assignments if a.role == "fit"), key=lambda x: x.sid))
    if len({a.similarity for a in fit}) < n_splits:
        raise ValueError("Not enough fit-only similarity groups for CV")
    X = np.arange(len(fit))
    groups = [a.similarity for a in fit]
    rows = []
    summary = []
    seen_holdout = set()
    for number, (train_indices, held_indices) in enumerate(
        GroupKFold(n_splits=n_splits).split(X, groups=groups)
    ):
        train = [fit[int(i)] for i in train_indices]
        held = [fit[int(i)] for i in held_indices]
        train_groups = {a.similarity for a in train}
        held_groups = {a.similarity for a in held}
        if train_groups & held_groups or {a.scaffold for a in train} & {a.scaffold for a in held}:
            raise ValueError("Chemical group leakage within CV")
        held_ids = {a.sid for a in held}
        if held_ids & seen_holdout:
            raise ValueError("Duplicate CV holdout molecule")
        seen_holdout |= held_ids
        for a in held:
            rows.append((a.sid, a.similarity, a.scaffold, number))
        sizes = Counter(a.similarity for a in held)
        summary.append({
            "fold": number,
            "fit_molecules": len(train),
            "holdout_molecules": len(held),
            "holdout_similarity_groups": len(sizes),
            "holdout_max_group_fraction": round(max(sizes.values()) / len(held), 6),
            "train_egfr": sum(a.egfr for a in train),
            "train_her2": sum(a.her2 for a in train),
            "train_paired": sum(a.egfr * a.her2 for a in train),
            "holdout_egfr": sum(a.egfr for a in held),
            "holdout_her2": sum(a.her2 for a in held),
            "holdout_paired": sum(a.egfr * a.her2 for a in held),
        })
    if seen_holdout != {a.sid for a in fit}:
        raise ValueError("Fit-only CV does not cover all fit molecules")
    return sorted(rows), summary


def verify_candidate(candidate: dict, dataset_path: Path, manifest_path: Path,
                     assignments: tuple[Assignment, ...]) -> None:
    if candidate.get("policy") != EXPECTED_POLICY:
        raise ValueError("Unexpected similarity grouping policy")
    if candidate.get("status") != "candidate_needs_review_and_freeze":
        raise ValueError("Expected M4.0 candidate, not a final or feasibility-only manifest")
    if candidate.get("dataset_sha256") != sha256_file(dataset_path):
        raise ValueError("Candidate JSON dataset checksum mismatch")
    if candidate.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Candidate JSON manifest checksum mismatch")
    if candidate.get("molecules") != len(assignments):
        raise ValueError("Candidate JSON row count mismatch")
    if (candidate.get("cross_role_tanimoto_below_cutoff") is not True or
        candidate.get("maximum_cross_role_tanimoto", 1) >= candidate.get("tanimoto_threshold", 0)):
        raise ValueError("Missing/failed pairwise chemical isolation proof")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args(argv)
    if sha256_file(args.dataset) != EXPECTED_DATASET_SHA256:
        raise ValueError("Frozen M2.1 source dataset has changed: abort")
    assignments = read_manifest(args.manifest)
    if len(assignments) != EXPECTED_MOLECULES:
        raise ValueError(f"Expected exactly {EXPECTED_MOLECULES} molecules")
    candidate = json.loads(args.candidate_json.read_text(encoding="utf-8"))
    verify_candidate(candidate, args.dataset, args.manifest, assignments)
    audit_source_identity(args.dataset, assignments)
    group_summary = audit_groups(assignments)
    folds, fold_summary = make_fit_folds(assignments, n_splits=args.n_folds)
    # Warning only: no retrospective cutoff selection based on unseen activity values.
    warnings = []
    for role in ("validation", "test"):
        if group_summary[role]["largest_component_fraction"] > 0.25:
            warnings.append(f"{role} largest group exceeds 25% of its population")
    for fold in fold_summary:
        if min(fold["holdout_egfr"], fold["holdout_her2"], fold["holdout_paired"]) < 10:
            warnings.append(f"fold {fold['fold']} has fewer than 10 observed labels for a task")
        if fold["holdout_max_group_fraction"] > 0.50:
            warnings.append(f"fold {fold['fold']} holdout dominated by largest chemical component")
    prefix = args.out_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    cv_path = prefix.parent / (prefix.name + "_fit_cv_folds.csv")
    with cv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("m18c_structure_id", "similarity_group_id", "original_scaffold_group_id", "holdout_fold"))
        writer.writerows(folds)
    report = {
        "status": "structural_audit_complete_not_frozen",
        "dataset_sha256": sha256_file(args.dataset),
        "manifest_sha256": sha256_file(args.manifest),
        "candidate_tanimoto_cutoff": candidate["tanimoto_threshold"],
        "previous_pairwise_verification_passed": True,
        "observed_maximum_cross_role_tanimoto": candidate["maximum_cross_role_tanimoto"],
        "molecule_count": len(assignments),
        "role_audit": group_summary,
        "fit_cv_n_folds": args.n_folds,
        "fit_cv_folds": fold_summary,
        "fit_cv_manifest_sha256": sha256_file(cv_path),
        "warnings": warnings,
        "does_not_read_potency": True,
        "retrospective_test_is_not_pristine": True,
        "next_gate": "Review structural report; separately audit positive/negative labels on fit-only before model tuning; do not use test potency for decisions",
    }
    json_path = prefix.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
