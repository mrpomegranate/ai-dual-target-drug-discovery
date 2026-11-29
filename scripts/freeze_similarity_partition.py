"""M4.3: freeze the audited, similarity-separated EGFR/HER2 partitions.

This is a metadata-only gate. It NEVER parses potency or fits any model.
It does NOT change M2.1/M3 data, models, or test-unlock evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED_DATASET = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
EXPECTED_MANIFEST = "ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327"
EXPECTED_FOLDS = "596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86"
EXPECTED_POLICY = "M4.0-morgan2-2048-chiral-scaffold-union-tanimoto-components-v1"
EXPECTED_TOTAL = 10866
EXPECTED_FIT = 5210
ROLES = ("fit", "calibration", "threshold", "validation", "test")
MANIFEST_FIELDS = {
    "m18c_structure_id", "original_scaffold_group_id", "similarity_group_id",
    "outer_role", "development_role", "egfr_mask", "her2_mask",
}
FOLD_FIELDS = {
    "m18c_structure_id", "similarity_group_id", "original_scaffold_group_id", "holdout_fold",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expect_sha(path: Path, expected: str, name: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{name} SHA mismatch: {observed}; expected {expected}")


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
         raise TypeError(f"Expected JSON object: {path}")
    return obj


def audit_manifest(path: Path) -> tuple[dict[str, dict], dict[str, int]]:
    """Check roles/groups/masks without reading experimental pIC50."""
    ids: dict[str, dict] = {}
    role_scaffolds: dict[str, str] = {}
    role_components: dict[str, str] = {}
    counts: Counter = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not MANIFEST_FIELDS.issubset(reader.fieldnames or []):
            raise ValueError("M4.0 manifest schema mismatch")
        for row in reader:
            sid = row["m18c_structure_id"]
            outer = row["outer_role"]
            inner = row["development_role"]
            if outer not in ("train", "validation", "test"):
                raise ValueError("Invalid outer role")
            if outer == "train" and inner not in ("fit", "calibration", "threshold"):
                raise ValueError("Invalid nested development role")
            if outer != "train" and inner:
                raise ValueError("Non-training entry has development role")
            role = inner if outer == "train" else outer
            if not sid or sid in ids:
                raise ValueError("Duplicate or empty molecule ID")
            if (row["egfr_mask"] not in ("0", "1") or row["her2_mask"] not in ("0", "1")
                    or row["egfr_mask"] == row["her2_mask"] == "0"):
                raise ValueError("Invalid/missing target availability")
            scaffold, component = row["original_scaffold_group_id"], row["similarity_group_id"]
            if not scaffold or not component:
                raise ValueError("Missing scaffold or similarity group")
            for group, registry in ((scaffold, role_scaffolds), (component, role_components)):
                previous = registry.setdefault(group, role)
                if previous != role:
                    raise ValueError("Scaffold/similarity group crosses a data role")
            ids[sid] = {"role": role, "component": component, "scaffold": scaffold}
            counts[role] += 1
    if set(counts) != set(ROLES):
        raise ValueError("Missing required data role")
    return ids, dict(counts)


def audit_folds(path: Path, ids: dict[str, dict], n_folds: int = 5) -> dict[int, int]:
    """Validate entire fit-only CV membership and component isolation."""
    seen: set[str] = set()
    group_fold: dict[str, int] = {}
    scaffold_fold: dict[str, int] = {}
    counts: Counter = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not FOLD_FIELDS.issubset(reader.fieldnames or []):
            raise ValueError("M4.1 CV manifest schema mismatch")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid not in ids or ids[sid]["role"] != "fit" or sid in seen:
                raise ValueError("CV row has unknown, duplicate or non-fit molecule")
            seen.add(sid)
            if (ids[sid]["component"] != row["similarity_group_id"] or
                    ids[sid]["scaffold"] != row["original_scaffold_group_id"]):
                raise ValueError("CV chemical group differs from manifest")
            try:
                fold = int(row["holdout_fold"])
            except ValueError as exc:
                raise ValueError("Malformed CV fold") from exc
            if fold not in range(n_folds):
                raise ValueError("CV fold out of range")
            for key, registry in ((row["similarity_group_id"], group_fold),
                                  (row["original_scaffold_group_id"], scaffold_fold)):
                if registry.setdefault(key, fold) != fold:
                    raise ValueError("A chemical group crosses CV folds")
            counts[fold] += 1
    expected = {sid for sid, row in ids.items() if row["role"] == "fit"}
    if seen != expected or set(counts) != set(range(n_folds)):
        raise ValueError("CV folds are incomplete")
    return dict(counts)


def verify_reports(candidate: dict, structural: dict, activity: dict,
                   counts: dict[str, int], cv_counts: dict[int, int]) -> list[str]:
    """Verify the three reports agree on identity, roles and fit eligibility."""
    if (candidate.get("status") != "candidate_needs_review_and_freeze" or
            candidate.get("dataset_sha256") != EXPECTED_DATASET or
            candidate.get("manifest_sha256") != EXPECTED_MANIFEST or
            candidate.get("policy") != EXPECTED_POLICY or
            candidate.get("tanimoto_threshold") != 0.8 or
            candidate.get("cross_role_tanimoto_below_cutoff") is not True or
            candidate.get("maximum_cross_role_tanimoto", 1) >= 0.8):
        raise ValueError("M4.0 candidate is not an audited 0.80 partition")
    if (structural.get("status") != "structural_audit_complete_not_frozen" or
            structural.get("dataset_sha256") != EXPECTED_DATASET or
            structural.get("manifest_sha256") != EXPECTED_MANIFEST or
            structural.get("fit_cv_manifest_sha256") != EXPECTED_FOLDS or
            structural.get("does_not_read_potency") is not True or
            structural.get("fit_cv_n_folds") != 5):
        raise ValueError("M4.1 structural evidence mismatch")
    if (activity.get("status") != "fit_only_activity_audit_complete_review_before_freeze" or
            activity.get("ready_for_rf_gine_cv") is not True or
            activity.get("non_fit_potency_read") is not False or
            activity.get("reads_potency_roles") != ["fit"]):
        raise ValueError("M4.2 label eligibility/read-boundary check failed")
    provenance = activity.get("provenance", {})
    if (provenance.get("dataset_sha256") != EXPECTED_DATASET or
            provenance.get("manifest_sha256") != EXPECTED_MANIFEST or
            provenance.get("fit_cv_manifest_sha256") != EXPECTED_FOLDS or
            provenance.get("similarity_cutoff") != 0.8 or
            provenance.get("grouping_policy") != EXPECTED_POLICY):
        raise ValueError("M4.2 provenance mismatch")
    if len(activity.get("fit_cv_folds", [])) != 5:
        raise ValueError("Missing fit CV activity reports")
    if counts.get("fit") != EXPECTED_FIT or sum(counts.values()) != EXPECTED_TOTAL:
        raise ValueError("Partition sizes differ from reviewed M4.0/M4.1 evidence")
    if any(structural.get("role_audit", {}).get(role, {}).get("molecules") != counts[role]
           for role in ROLES):
        raise ValueError("Structural role counts differ from actual manifest")
    totals = activity.get("fit_totals", {})
    if (totals.get("molecules") != EXPECTED_FIT or
            totals.get("paired_labels") != 657 or
            totals.get("dual_active") != 400 or totals.get("not_dual_active") != 257):
        raise ValueError("Fit activity totals differ from reviewed audit")
    warnings = list(structural.get("warnings", [])) + list(activity.get("warnings", []))
    observed_folds = set()
    for entry in activity["fit_cv_folds"]:
        fold = entry.get("fold")
        if fold in observed_folds or fold not in cv_counts:
            raise ValueError("Activity CV fold index invalid/duplicated")
        observed_folds.add(fold)
        if entry.get("holdout", {}).get("molecules") != cv_counts[fold]:
            raise ValueError("Activity CV fold count mismatch")
        for role in ("train", "holdout"):
            data = entry.get(role, {})
            if min(data.get("dual_active", 0), data.get("not_dual_active", 0)) < 10:
                raise ValueError("Paired activity class too small for CV")
            if min(data.get("egfr_labels", 0), data.get("her2_labels", 0)) < 20:
                raise ValueError("Insufficient target labels in CV")
    return sorted(set(warnings))


def build_receipt(dataset: Path, manifest: Path, folds: Path,
                  candidate_json: Path, structural_json: Path, activity_json: Path) -> dict:
    expect_sha(dataset, EXPECTED_DATASET, "M2.1 dataset")
    expect_sha(manifest, EXPECTED_MANIFEST, "M4.0 candidate manifest")
    expect_sha(folds, EXPECTED_FOLDS, "M4.1 fit CV manifest")
    ids, counts = audit_manifest(manifest)
    fold_counts = audit_folds(folds, ids)
    candidate, structural, activity = map(read_json, (candidate_json, structural_json, activity_json))
    warnings = verify_reports(candidate, structural, activity, counts, fold_counts)
    return {
        "status": "FROZEN_FOR_FIT_ONLY_DEVELOPMENT",
        "policy": EXPECTED_POLICY,
        "tanimoto_cutoff": 0.8,
        "seed": candidate.get("seed"),
        "dataset_sha256": EXPECTED_DATASET,
        "manifest_sha256": EXPECTED_MANIFEST,
        "fit_cv_manifest_sha256": EXPECTED_FOLDS,
        "candidate_report_sha256": sha256_file(candidate_json),
        "structural_report_sha256": sha256_file(structural_json),
        "fit_activity_report_sha256": sha256_file(activity_json),
        "role_counts": counts,
        "cv_holdout_counts": {str(k): v for k, v in sorted(fold_counts.items())},
        "warnings_retained": warnings,
        "rules": [
            "No change to M2.1/M3 original frozen benchmark",
            "All model/hyperparameter selection uses M4 FIT CV only",
            "Calibration and threshold sets are separate; no tuning on those labels",
            "New validation is exploratory and new test is retrospective (same previously seen source cohort)",
            "No independent external confirmation is claimed",
            "No posthoc threshold/seed/grouping changes based on model performance",
        ],
        "test_status": "RETROSPECTIVE_NOT_PRISTINE",
        "read_potency_in_freeze_step": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--structural-json", type=Path, required=True)
    parser.add_argument("--activity-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = build_receipt(args.dataset, args.manifest, args.fit_cv,
                            args.candidate_json, args.structural_json, args.activity_json)
    if args.out.exists():
        raise FileExistsError("Freeze receipt exists: refuse overwrite")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
