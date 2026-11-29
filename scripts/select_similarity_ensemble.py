"""M4.6: select RF/GINE blend using only frozen similarity-FIT OOF predictions.

The output is a MODEL-SELECTION decision, not an unbiased performance estimate.
Calibration, threshold, development validation, and retrospective test are never read.
The utility lower-bound calibration is a later, separate step.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

DATASET_SHA = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
MANIFEST_SHA = "ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327"
CV_SHA = "596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86"
POLICY = "M4.0-morgan2-2048-chiral-scaffold-union-tanimoto-components-v1"
FIT_N = 5210
FOLDS = set(range(5))
# Deliberately small, interpretable grid; contains RF only and historical 75/25.
RF_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 0.90, 1.0)
OOF_COLUMNS = {
    "m18c_structure_id", "similarity_group_id", "original_scaffold_group_id",
    "holdout_fold", "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
    "egfr_pred", "her2_pred",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read_object(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return obj


def verify_provenance(freeze: Path, manifest: Path, cv: Path, rf_json: Path,
                      gine_json: Path, rf_oof: Path) -> dict:
    """Check frozen receipts and model evidence without opening any potency files."""
    if sha256_file(manifest) != MANIFEST_SHA or sha256_file(cv) != CV_SHA:
        raise ValueError("M4 manifest or CV file differs from the frozen hashes")
    frozen = read_object(freeze)
    if (
        frozen.get("status") != "FROZEN_FOR_FIT_ONLY_DEVELOPMENT"
        or frozen.get("dataset_sha256") != DATASET_SHA
        or frozen.get("manifest_sha256") != MANIFEST_SHA
        or frozen.get("fit_cv_manifest_sha256") != CV_SHA
        or frozen.get("policy") != POLICY
        or frozen.get("tanimoto_cutoff") != 0.8
        or frozen.get("role_counts", {}).get("fit") != FIT_N
        or frozen.get("test_status") != "RETROSPECTIVE_NOT_PRISTINE"
    ):
        raise ValueError("Incompatible M4 frozen protocol")
    freeze_sha = sha256_file(freeze)
    rf = read_object(rf_json)
    gine = read_object(gine_json)
    for label, report, status in (
        ("RF", rf, "FIT_ONLY_REFERENCE_RF_OOF_COMPLETE"),
        ("GINE", gine, "FIT_ONLY_REFERENCE_GINE_OOF_COMPLETE"),
    ):
        if report.get("status") != status:
            raise ValueError(f"{label} reference OOF run not completed")
        provenance = report.get("provenance", report)
        keys = ("dataset_sha256", "manifest_sha256", "cv_sha256", "freeze_receipt_sha256")
        expect = (DATASET_SHA, MANIFEST_SHA, CV_SHA, freeze_sha)
        if any(provenance.get(k) != v for k, v in zip(keys, expect, strict=True)):
            raise ValueError(f"{label} model evidence differs from frozen M4 evidence")
        if report.get("non_fit_potency_parsed") is not False:
            raise ValueError(f"{label} evidence did not confirm fit-only potency access")
    if gine.get("rf_oof_sha256") != sha256_file(rf_oof):
        raise ValueError("GINE comparison was made against a different RF OOF file")
    if gine.get("graph_inner_stop_key") != "similarity_group_id":
        raise ValueError("GINE stopping groups were not similarity components")
    return {"freeze_sha256": freeze_sha, "rf_oof_sha256": sha256_file(rf_oof)}


def read_fit_manifest(manifest: Path, cv: Path) -> dict[str, tuple[str, str, int, int, int]]:
    """Map the frozen FIT identities to grouping, fold and measurement masks."""
    by_id = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"m18c_structure_id", "outer_role", "development_role",
                    "similarity_group_id", "original_scaffold_group_id", "egfr_mask", "her2_mask"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Frozen manifest schema changed")
        for row in reader:
            if row["outer_role"] != "train" or row["development_role"] != "fit":
                continue
            sid = row["m18c_structure_id"]
            if not sid or sid in by_id:
                raise ValueError("Duplicate/empty FIT molecule ID")
            masks = (int(row["egfr_mask"]), int(row["her2_mask"]))
            if masks[0] not in (0, 1) or masks[1] not in (0, 1) or sum(masks) < 1:
                raise ValueError("Invalid FIT target masks")
            by_id[sid] = (row["similarity_group_id"], row["original_scaffold_group_id"],
                          -1, *masks)
    if len(by_id) != FIT_N:
        raise ValueError("Unexpected FIT role count")
    seen = set()
    with cv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"m18c_structure_id", "similarity_group_id", "original_scaffold_group_id", "holdout_fold"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Frozen fit-CV schema changed")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid not in by_id or sid in seen:
                raise ValueError("FIT-CV contains missing/duplicate molecule IDs")
            seen.add(sid)
            group, scaffold, _, e, h = by_id[sid]
            if (row["similarity_group_id"], row["original_scaffold_group_id"]) != (group, scaffold):
                raise ValueError("FIT-CV groups differ from frozen manifest")
            fold = int(row["holdout_fold"])
            if fold not in FOLDS:
                raise ValueError("FIT-CV fold number outside frozen five folds")
            by_id[sid] = (group, scaffold, fold, e, h)
    if seen != set(by_id):
        raise ValueError("FIT-CV does not cover all FIT records")
    return by_id


def load_oof(path: Path, frozen: dict[str, tuple]) -> dict[str, dict]:
    """Read predictions for exactly the frozen FIT molecules; no permissive joins."""
    result: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not OOF_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError(f"OOF schema mismatch: {path}")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid not in frozen or sid in result:
                raise ValueError(f"Unknown/repeated OOF identity: {sid}")
            group, scaffold, fold, e, h = frozen[sid]
            if (row["similarity_group_id"] != group or row["original_scaffold_group_id"] != scaffold
                    or int(row["holdout_fold"]) != fold or int(row["egfr_mask"]) != e
                    or int(row["her2_mask"]) != h):
                raise ValueError(f"Molecule/fold/mask mismatch for {sid}")
            item: dict = {"m18c_structure_id": sid, "similarity_group_id": group,
                          "original_scaffold_group_id": scaffold, "holdout_fold": fold,
                          "egfr_mask": e, "her2_mask": h}
            for target, mask in (("egfr", e), ("her2", h)):
                raw = row[f"{target}_pic50"].strip()
                if not mask and raw:
                    raise ValueError(f"Masked target label unexpectedly present: {sid}")
                if mask and not raw:
                    raise ValueError(f"Measured target label missing: {sid}")
                val = float(raw) if mask else None
                pred = float(row[f"{target}_pred"])
                if (mask and not math.isfinite(val)) or not math.isfinite(pred):
                    raise ValueError(f"Nonfinite potency or prediction: {sid}")
                item[f"{target}_pic50"] = val
                item[f"{target}_pred"] = pred
            result[sid] = item
    if set(result) != set(frozen):
        raise ValueError(f"OOF identities do not match all FIT molecules: {path}")
    return result


def align_oof(rf: dict[str, dict], gine: dict[str, dict]) -> list[dict]:
    if set(rf) != set(gine):
        raise ValueError("RF and GINE OOF molecule identities differ")
    combined = []
    for sid in sorted(rf):
        r, g = rf[sid], gine[sid]
        for key in ("similarity_group_id", "original_scaffold_group_id", "holdout_fold",
                    "egfr_mask", "her2_mask"):
            if r[key] != g[key]:
                raise ValueError(f"RF and GINE fold/identity mismatch: {sid}")
        entry = {key: r[key] for key in ("m18c_structure_id", "similarity_group_id",
                                            "original_scaffold_group_id", "holdout_fold",
                                            "egfr_mask", "her2_mask")}
        for target in ("egfr", "her2"):
            a, b = r[f"{target}_pic50"], g[f"{target}_pic50"]
            if (a is None) != (b is None) or (a is not None and not math.isclose(a, b, rel_tol=0, abs_tol=1e-4)):
                raise ValueError(f"RF and GINE observed FIT label mismatch: {sid}")
            entry[f"{target}_pic50"] = a
            entry[f"{target}_rf_pred"] = r[f"{target}_pred"]
            entry[f"{target}_gine_pred"] = g[f"{target}_pred"]
        combined.append(entry)
    return combined


def score_weight(rows: list[dict], rf_weight: float) -> tuple[dict, list[dict]]:
    """Evaluate potency and deterministic dual ranking on paired FIT OOF records."""
    if not 0 <= rf_weight <= 1 or not rows:
        raise ValueError("Need nonempty OOF records and RF weight in [0,1]")
    evaluated: list[dict] = []
    for row in rows:
        item = dict(row)
        for target in ("egfr", "her2"):
            item[f"{target}_ensemble_pred"] = (
                rf_weight * row[f"{target}_rf_pred"]
                + (1.0 - rf_weight) * row[f"{target}_gine_pred"]
            )
        item["dual_score_deterministic"] = (
            min(item["egfr_ensemble_pred"], item["her2_ensemble_pred"]) - 6.0
        )
        evaluated.append(item)
    metrics = {}
    for target in ("egfr", "her2"):
        measured = [x for x in evaluated if x[f"{target}_mask"]]
        true = np.asarray([x[f"{target}_pic50"] for x in measured], dtype=float)
        pred = np.asarray([x[f"{target}_ensemble_pred"] for x in measured], dtype=float)
        errors = np.abs(true - pred)
        group_errors = defaultdict(list)
        for x, err in zip(measured, errors, strict=True):
            group_errors[x["similarity_group_id"]].append(float(err))
        rho = float(spearmanr(true, pred).statistic) if len(true) > 2 else None
        metrics[target] = {
            "n": len(measured), "mae": float(errors.mean()),
            "spearman": rho,
            "group_macro_mae": float(np.mean([np.mean(v) for v in group_errors.values()])),
        }
    both = [x for x in evaluated if x["egfr_mask"] and x["her2_mask"]]
    classes = np.asarray([int(x["egfr_pic50"] > 6.0 and x["her2_pic50"] > 6.0) for x in both])
    dual_ap = float(average_precision_score(
        classes, [x["dual_score_deterministic"] for x in both]
    )) if 0 < classes.sum() < len(classes) else None
    metrics["dual"] = {"paired_n": len(both), "positives": int(classes.sum()),
                       "prevalence": float(classes.mean()), "average_precision": dual_ap}
    metrics["balanced_mae"] = (metrics["egfr"]["mae"] + metrics["her2"]["mae"]) / 2
    return metrics, evaluated


def select_weight(rows: list[dict], weights: tuple[float, ...] = RF_WEIGHTS) -> tuple[dict, list[dict]]:
    """Fixed selection policy: minimum equal-target pooled MAE; RF-heavier tie-break."""
    if not weights or len(weights) != len(set(weights)):
        raise ValueError("Weight grid must be nonempty and unique")
    candidates = []
    for weight in weights:
        metrics, _ = score_weight(rows, weight)
        candidates.append({"rf_weight": weight, "gine_weight": 1.0 - weight, "metrics": metrics})
    selected = min(candidates, key=lambda c: (c["metrics"]["balanced_mae"], -c["rf_weight"]))
    return selected, candidates


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--rf-json", type=Path, required=True)
    parser.add_argument("--gine-json", type=Path, required=True)
    parser.add_argument("--rf-oof", type=Path, required=True)
    parser.add_argument("--gine-oof", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    evidence = verify_provenance(
        args.freeze, args.manifest, args.fit_cv, args.rf_json, args.gine_json, args.rf_oof
    )
    if args.preflight:
        print(json.dumps({"status": "PREFLIGHT_PASSED", "potency_labels_parsed": False,
                          "freeze_sha256": evidence["freeze_sha256"],
                          "rf_oof_sha256": evidence["rf_oof_sha256"]}, indent=2))
        return
    by_id = read_fit_manifest(args.manifest, args.fit_cv)
    aligned = align_oof(load_oof(args.rf_oof, by_id), load_oof(args.gine_oof, by_id))
    selected, candidates = select_weight(aligned)
    metrics, chosen_rows = score_weight(aligned, selected["rf_weight"])
    prefix = args.out_prefix
    paths = {"json": prefix.with_suffix(".json"),
             "grid": prefix.with_name(prefix.name + "_weight_grid.csv"),
             "oof": prefix.with_name(prefix.name + "_selected_fit_oof.csv")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("M4.6 already exists; never overwrite prior model-selection evidence")
    grid_rows = [{"rf_weight": c["rf_weight"], "gine_weight": c["gine_weight"],
                  "balanced_mae": c["metrics"]["balanced_mae"],
                  "egfr_mae": c["metrics"]["egfr"]["mae"],
                  "her2_mae": c["metrics"]["her2"]["mae"],
                  "dual_average_precision": c["metrics"]["dual"]["average_precision"],
                  "egfr_group_macro_mae": c["metrics"]["egfr"]["group_macro_mae"],
                  "her2_group_macro_mae": c["metrics"]["her2"]["group_macro_mae"]}
                 for c in candidates]
    report = {
        "status": "FIT_ONLY_ENSEMBLE_WEIGHT_SELECTED_FOR_REFIT",
        "selection_criterion": "minimize_equal_target_pooled_MAE_on_fit_only_OOF",
        "not_unbiased_selected_model_test": True,
        "potency_roles_parsed": ["fit"],
        "weight_grid": list(RF_WEIGHTS),
        "selected_rf_weight": selected["rf_weight"],
        "selected_gine_weight": selected["gine_weight"],
        "selected_fit_oof_metrics": metrics,
        "weight_grid_metrics": grid_rows,
        "provenance": {"dataset_sha256": DATASET_SHA, "manifest_sha256": MANIFEST_SHA,
                       "fit_cv_sha256": CV_SHA, **evidence,
                       "gine_oof_sha256": sha256_file(args.gine_oof),
                       "rf_json_sha256": sha256_file(args.rf_json),
                       "gine_json_sha256": sha256_file(args.gine_json)},
        "limitations": [
            "This stage selects a weight based on FIT OOF; selected OOF metrics are optimistic for the selected model.",
            "No uncertainty-calibrated PAT lower bound or multiobjective ranking was performed.",
            "Selection criterion prioritizes equal-target MAE, not dual AP or Precision@K.",
            "M4 retrospective evaluation is not independent external confirmation.",
        ],
    }
    prefix.parent.mkdir(parents=True, exist_ok=True)
    save_csv(paths["grid"], grid_rows)
    save_csv(paths["oof"], chosen_rows)
    paths["json"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "selected_rf_weight": selected["rf_weight"],
                      "selected_gine_weight": selected["gine_weight"], "metrics": metrics,
                      "outputs": {k: str(v) for k, v in paths.items()}}, indent=2))


if __name__ == "__main__":
    main()
