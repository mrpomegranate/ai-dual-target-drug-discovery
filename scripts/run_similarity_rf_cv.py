"""M4.4: fixed-reference Morgan RF on the frozen similarity FIT-only folds.

No outer validation/test, calibration, or threshold potency is parsed. Never
modify M2.1/M3 artifacts. This is fit-only OOF model development, not a new
independent test or a tuned multiobjective/conformal evaluation.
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
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error

EXPECTED_DATASET = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
EXPECTED_MANIFEST = "ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327"
EXPECTED_FOLDS = "596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86"
POLICY = "M4.0-morgan2-2048-chiral-scaffold-union-tanimoto-components-v1"
ROLES = ("fit", "calibration", "threshold", "validation", "test")
FOLD_NUMBERS = frozenset(range(5))
N_FIT = 5210
N_DATASET = 10866
SEED = 714
N_TREES = 200
FP_BITS = 2048


@dataclass(frozen=True)
class FitRecord:
    sid: str
    smiles: str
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


def require_sha(path: Path, expected: str, label: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"{label} SHA-256 differs from M4.3 frozen evidence")


def load_frozen_metadata(manifest: Path, cv_path: Path, receipt: Path) -> dict[str, dict]:
    """Validate all five roles and every fold before any potency is parsed."""
    require_sha(manifest, EXPECTED_MANIFEST, "M4 manifest")
    require_sha(cv_path, EXPECTED_FOLDS, "M4 fit CV")
    freeze = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(freeze, dict):
        raise TypeError("Freeze receipt must be a JSON object")
    if (
        freeze.get("status") != "FROZEN_FOR_FIT_ONLY_DEVELOPMENT"
        or freeze.get("dataset_sha256") != EXPECTED_DATASET
        or freeze.get("manifest_sha256") != EXPECTED_MANIFEST
        or freeze.get("fit_cv_manifest_sha256") != EXPECTED_FOLDS
        or freeze.get("policy") != POLICY
        or freeze.get("tanimoto_cutoff") != 0.8
        or freeze.get("read_potency_in_freeze_step") is not False
        or freeze.get("test_status") != "RETROSPECTIVE_NOT_PRISTINE"
    ):
        raise ValueError("M4 freeze receipt missing or incompatible")
    if freeze.get("role_counts") != {
        "fit": 5210, "calibration": 1737, "threshold": 1737,
        "validation": 1096, "test": 1086,
    }:
        raise ValueError("M4 frozen role counts differ from audited counts")
    if freeze.get("cv_holdout_counts") != {str(i): 1042 for i in FOLD_NUMBERS}:
        raise ValueError("M4 frozen fold counts differ from audited counts")

    required = {
        "m18c_structure_id", "original_scaffold_group_id", "similarity_group_id",
        "outer_role", "development_role", "egfr_mask", "her2_mask",
    }
    by_id: dict[str, dict] = {}
    group_role: dict[str, str] = {}
    scaffold_role: dict[str, str] = {}
    role_counts: Counter = Counter()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("M4 manifest schema differs from frozen protocol")
        for r in reader:
            sid = r["m18c_structure_id"]
            outer, inner = r["outer_role"], r["development_role"]
            if outer not in ("train", "validation", "test"):
                raise ValueError("Invalid M4 outer role")
            if (outer == "train" and inner not in ("fit", "calibration", "threshold")) or (
                outer != "train" and inner
            ):
                raise ValueError("Invalid M4 nested role")
            role = inner if outer == "train" else outer
            if not sid or sid in by_id:
                raise ValueError("Missing or duplicate M4 molecular identity")
            scaffold, group = r["original_scaffold_group_id"], r["similarity_group_id"]
            if not scaffold or not group:
                raise ValueError("Missing M4 chemical group")
            e, h = r["egfr_mask"], r["her2_mask"]
            if e not in ("0", "1") or h not in ("0", "1") or e == h == "0":
                raise ValueError("Invalid target measurement mask")
            for group_id, mapping in ((group, group_role), (scaffold, scaffold_role)):
                if mapping.setdefault(group_id, role) != role:
                    raise ValueError("Chemical group crosses frozen M4 data roles")
            by_id[sid] = {
                "scaffold": scaffold, "group": group, "role": role,
                "egfr_mask": int(e), "her2_mask": int(h),
            }
            role_counts[role] += 1
    if len(by_id) != N_DATASET or set(role_counts) != set(ROLES):
        raise ValueError("Frozen M4 manifest incomplete")
    if dict(role_counts) != freeze["role_counts"]:
        raise ValueError("Frozen M4 role census mismatch")

    cv_required = {
        "m18c_structure_id", "similarity_group_id",
        "original_scaffold_group_id", "holdout_fold",
    }
    fold_groups: dict[str, int] = {}
    fold_scaffolds: dict[str, int] = {}
    fold_counts: Counter = Counter()
    seen_fold_ids: set[str] = set()
    with cv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not cv_required.issubset(reader.fieldnames or []):
            raise ValueError("M4 fit CV schema differs from frozen protocol")
        for r in reader:
            sid = r["m18c_structure_id"]
            if sid not in by_id or by_id[sid]["role"] != "fit" or sid in seen_fold_ids:
                raise ValueError("M4 CV contains duplicate, unknown, or non-fit molecule")
            seen_fold_ids.add(sid)
            try:
                fold = int(r["holdout_fold"])
            except ValueError as exc:
                raise ValueError("Invalid CV fold number") from exc
            if fold not in FOLD_NUMBERS:
                raise ValueError("Invalid CV fold number")
            info = by_id[sid]
            if r["similarity_group_id"] != info["group"] or (
                r["original_scaffold_group_id"] != info["scaffold"]
            ):
                raise ValueError("M4 CV group differs from manifest")
            for group_id, mapping in (
                (info["group"], fold_groups), (info["scaffold"], fold_scaffolds),
            ):
                if mapping.setdefault(group_id, fold) != fold:
                    raise ValueError("Similarity/scaffold leakage across M4 CV folds")
            info["fold"] = fold
            fold_counts[fold] += 1
    if seen_fold_ids != {sid for sid, info in by_id.items() if info["role"] == "fit"}:
        raise ValueError("M4 CV does not cover all and only fit molecules")
    if dict(fold_counts) != {i: 1042 for i in FOLD_NUMBERS}:
        raise ValueError("M4 fit CV holdout counts differ from freeze")
    return by_id


def _parse_fit_label(row: dict[str, str], mask: int, target: str) -> float | None:
    raw = row[f"{target}_pic50"].strip()
    if not mask:
        if raw:
            raise ValueError(f"Masked {target} label must be blank")
        return None
    if not raw:
        raise ValueError(f"Missing observed {target} potency")
    val = float(raw)
    if not np.isfinite(val):
        raise ValueError(f"Non-finite observed {target} potency")
    return val


def load_fit_only(dataset: Path, metadata: dict[str, dict]) -> tuple[FitRecord, ...]:
    """Access pIC50 columns ONLY after checking role == fit for that row."""
    require_sha(dataset, EXPECTED_DATASET, "M2.1 curated source")
    fit: list[FitRecord] = []
    seen: set[str] = set()
    required = {
        "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
        "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
    }
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("M2.1 source dataset schema mismatch")
        for r in reader:
            sid = r["m18c_structure_id"]
            if sid in seen or sid not in metadata:
                raise ValueError("Duplicate or unknown curated molecule")
            seen.add(sid)
            meta = metadata[sid]
            if (
                r["scaffold_group_id"] != meta["scaffold"]
                or r["egfr_mask"] != str(meta["egfr_mask"])
                or r["her2_mask"] != str(meta["her2_mask"])
            ):
                raise ValueError("Curated molecule scaffold/mask changed")
            if meta["role"] != "fit":
                continue  # NEVER parse or store potency from any reserved role.
            smiles = r["canonical_isomeric_smiles"]
            if not smiles:
                raise ValueError("Missing fit-only SMILES")
            fit.append(FitRecord(
                sid=sid, smiles=smiles, scaffold=meta["scaffold"],
                group=meta["group"], fold=meta["fold"],
                egfr=_parse_fit_label(r, meta["egfr_mask"], "egfr"),
                her2=_parse_fit_label(r, meta["her2_mask"], "her2"),
            ))
    if seen != set(metadata) or len(fit) != N_FIT:
        raise ValueError("Curated source identity or fit-only count mismatch")
    return tuple(sorted(fit, key=lambda item: item.sid))


def make_features(records: tuple[FitRecord, ...]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=FP_BITS, includeChirality=True,
    )
    matrix = np.empty((len(records), FP_BITS), dtype=np.uint8)
    for i, row in enumerate(records):
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"RDKit cannot parse fit SMILES: {row.sid}")
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), matrix[i])
    return matrix


def fit_predict_cv(records: tuple[FitRecord, ...], features: np.ndarray, *, n_trees: int = N_TREES):
    """Return each molecule's two predictions from models that excluded its fold."""
    if len(records) != len(features) or not records:
        raise ValueError("Mismatched or missing fit features")
    if n_trees < 2:
        raise ValueError("Need at least two reference forest trees")
    fold_indices = np.asarray([r.fold for r in records])
    if set(fold_indices) != FOLD_NUMBERS:
        raise ValueError("Expected five fixed fit-only folds")
    output = np.full((len(records), 2), np.nan, dtype=float)
    for fold in sorted(FOLD_NUMBERS):
        fit_idx = np.flatnonzero(fold_indices != fold)
        held_idx = np.flatnonzero(fold_indices == fold)
        if not len(held_idx):
            raise ValueError("Empty CV holdout")
        train_groups = {records[i].group for i in fit_idx}
        held_groups = {records[i].group for i in held_idx}
        if train_groups & held_groups:
            raise ValueError("Similarity component spans training and holdout")
        for col, target in enumerate(("egfr", "her2")):
            target_idx = np.asarray([
                i for i in fit_idx if getattr(records[i], target) is not None
            ], dtype=int)
            if len(target_idx) < 2:
                raise ValueError(f"Insufficient observed {target} training labels")
            y = np.asarray([getattr(records[i], target) for i in target_idx], dtype=float)
            model = RandomForestRegressor(
                n_estimators=n_trees, max_features="sqrt", random_state=SEED,
                n_jobs=-1,
            )
            model.fit(features[target_idx], y)
            output[held_idx, col] = model.predict(features[held_idx])
    if not np.isfinite(output).all():
        raise ValueError("Missing or invalid out-of-fold predictions")
    return output


def _metrics(values: list[float], predictions: list[float]) -> dict:
    if not values:
        return {"n": 0, "mae": None, "spearman": None}
    rho = None
    if len(values) >= 3 and len(set(values)) > 1 and len(set(predictions)) > 1:
        rho = float(spearmanr(values, predictions).statistic)
        if not np.isfinite(rho):
            rho = None
    return {
        "n": len(values), "mae": float(mean_absolute_error(values, predictions)),
        "spearman": rho,
    }


def evaluate_oof(records: tuple[FitRecord, ...], preds: np.ndarray):
    """Report micro and group-macro error, dual ranking, and large components."""
    if preds.shape != (len(records), 2) or not np.isfinite(preds).all():
        raise ValueError("Invalid two-target OOF prediction matrix")
    rows: list[dict] = []
    for record, pair in zip(records, preds, strict=True):
        paired = record.egfr is not None and record.her2 is not None
        rows.append({
            "m18c_structure_id": record.sid, "similarity_group_id": record.group,
            "original_scaffold_group_id": record.scaffold, "holdout_fold": record.fold,
            "egfr_mask": int(record.egfr is not None),
            "her2_mask": int(record.her2 is not None),
            "egfr_pic50": record.egfr, "her2_pic50": record.her2,
            "egfr_pred": float(pair[0]), "her2_pred": float(pair[1]),
            "dual_active": int(record.egfr > 6 and record.her2 > 6) if paired else None,
            "dual_score": float(min(pair) - 6.0),
        })
    per_group = defaultdict(list)
    for row in rows:
        per_group[(row["holdout_fold"], row["similarity_group_id"])].append(row)
    group_metrics: list[dict] = []
    for (fold, group), subset in sorted(per_group.items()):
        outcome = {
            "holdout_fold": fold, "similarity_group_id": group,
            "molecules": len(subset),
        }
        for target in ("egfr", "her2"):
            labeled = [r for r in subset if r[f"{target}_mask"]]
            outcome[f"{target}_n"] = len(labeled)
            outcome[f"{target}_mae"] = (
                float(np.mean([abs(r[f"{target}_pic50"] - r[f"{target}_pred"]) for r in labeled]))
                if labeled else None
            )
        group_metrics.append(outcome)
    def summarize(subset, *, fold: int | None = None):
        result = {}
        for target in ("egfr", "her2"):
            labeled = [r for r in subset if r[f"{target}_mask"]]
            result[target] = _metrics(
                [r[f"{target}_pic50"] for r in labeled],
                [r[f"{target}_pred"] for r in labeled],
            )
            groups = [
                g[f"{target}_mae"] for g in group_metrics
                if g[f"{target}_n"] and (fold is None or g["holdout_fold"] == fold)
            ]
            result[target]["group_macro_mae"] = float(np.mean(groups)) if groups else None
        paired = [r for r in subset if r["dual_active"] is not None]
        classes = [r["dual_active"] for r in paired]
        result["dual"] = {
            "n": len(paired), "positives": sum(classes),
            "prevalence": float(np.mean(classes)) if classes else None,
            "average_precision": (
                float(average_precision_score(classes, [r["dual_score"] for r in paired]))
                if classes and len(set(classes)) == 2 else None
            ),
        }
        return result
    aggregate = summarize(rows)
    by_fold = {
        str(fold): summarize([row for row in rows if row["holdout_fold"] == fold], fold=fold)
        for fold in sorted(FOLD_NUMBERS)
    }
    largest = max(group_metrics, key=lambda x: x["molecules"])
    fold0_groups = [g for g in group_metrics if g["holdout_fold"] == 0]
    fold0_count = sum(r["holdout_fold"] == 0 for r in rows)
    diagnostics = {
        "largest_holdout_group": largest,
        "fold0_largest_group_share": (
            max(g["molecules"] for g in fold0_groups) / fold0_count
            if fold0_count else None
        ),
    }
    return rows, group_metrics, aggregate, by_fold, diagnostics


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Verify hashes and fit-role membership without fitting RF")
    args = parser.parse_args(argv)
    metadata = load_frozen_metadata(args.manifest, args.fit_cv, args.freeze)
    require_sha(args.dataset, EXPECTED_DATASET, "M2.1 curated source")
    if args.preflight:
        print(json.dumps({
            "status": "PREFLIGHT_PASSED", "fit_molecules": N_FIT,
            "dataset_sha256": EXPECTED_DATASET,
            "manifest_sha256": EXPECTED_MANIFEST,
            "cv_sha256": EXPECTED_FOLDS,
            "potency_labels_parsed": False,
        }, indent=2, sort_keys=True))
        return
    outputs = {
        "summary": args.out_prefix.with_suffix(".json"),
        "predictions": args.out_prefix.with_name(args.out_prefix.name + "_oof_predictions.csv"),
        "groups": args.out_prefix.with_name(args.out_prefix.name + "_group_metrics.csv"),
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("M4.4 results already exist; refuse silent overwrite")
    records = load_fit_only(args.dataset, metadata)
    features = make_features(records)
    preds = fit_predict_cv(records, features)
    rows, groups, metrics, per_fold, diagnostics = evaluate_oof(records, preds)
    report = {
        "status": "FIT_ONLY_REFERENCE_RF_OOF_COMPLETE",
        "data_role": "fit_only",
        "not_an_independent_test": True,
        "non_fit_potency_parsed": False,
        "configuration": {
            "algorithm": "RandomForestRegressor", "n_estimators": N_TREES,
            "max_features": "sqrt", "random_state": SEED,
            "n_jobs": -1, "radius": 2, "fingerprint_bits": FP_BITS,
            "include_chirality": True,
            "per_target_models": True,
            "prior_m3_tuning_not_reused": True,
        },
        "provenance": {
            "dataset_sha256": EXPECTED_DATASET,
            "manifest_sha256": EXPECTED_MANIFEST,
            "cv_sha256": EXPECTED_FOLDS,
            "freeze_receipt_sha256": sha256_file(args.freeze),
            "rdkit_version": rdBase.rdkitVersion,
        },
        "observed_oof_metrics": metrics,
        "per_fold": per_fold,
        "diagnostics": diagnostics,
        "warnings": [
            "Fold 0 holdout is concentrated in a 727-molecule chemical component.",
            "Aggregate MAE is molecule-weighted; group macro MAE weights each group equally.",
            "Dual AP uses only paired experimentally labeled fit-only OOF molecules.",
            "This is a fixed reference model, not tuned RF, GINE, ensemble, or calibrated utility.",
            "The M4 historical source cohort is not an independent external test.",
        ],
    }
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(outputs["predictions"], rows)
    _write_csv(outputs["groups"], groups)
    outputs["summary"].write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
