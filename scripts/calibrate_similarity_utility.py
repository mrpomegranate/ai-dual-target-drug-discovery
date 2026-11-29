"""M4.8: calibrate frozen M4.7 90/10 ensemble on M4 CALIBRATION only.

Produces 90% marginal two-sided absolute-residual intervals and PAT-inspired
one-sided 95% lower bounds, with per-target RF tree spread as a NORMALIZATION
PROXY (not a probability or certified OOD coverage). Also computes symmetric
EGFR/HER2 lower-bound utility, but DOES NOT select a threshold, tune weights,
or evaluate validation/test. No other reserved-role potency is parsed.

Run with ``python -m scripts.calibrate_similarity_utility --help``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from scripts import run_similarity_rf_cv as rf

TARGETS = ("egfr", "her2")
CALIBRATION_N = 1737
CALIBRATION_LABEL_N = {"egfr": 1448, "her2": 508}
EXPECTED_MODEL_NAMES = {
    "rf_egfr": "M4_7_similarity_080_RF_EGFR.joblib",
    "rf_her2": "M4_7_similarity_080_RF_HER2.joblib",
    "gine": "M4_7_similarity_080_GINE_fit_only.pt",
}
RF_WEIGHT = 0.9
GINE_WEIGHT = 0.1
ACTIVITY_THRESHOLD = 6.0
SPREAD_FLOOR = 0.10
ONE_SIDED_ALPHA = 0.05
TWO_SIDED_ALPHA = 0.10


@dataclass(frozen=True)
class CalibrationRecord:
    sid: str
    smiles: str
    scaffold: str
    group: str
    egfr: float | None
    her2: float | None


def read_object(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return obj


def output_paths(out_prefix: Path) -> dict[str, Path]:
    return {
        "json": out_prefix.with_suffix(".json"),
        "predictions": out_prefix.with_name(out_prefix.name + "_calibration_predictions.csv"),
    }


def verify_refit(
    *, manifest: Path, cv: Path, freeze: Path, selection: Path,
    dataset: Path, refit: Path, model_dir: Path,
) -> tuple[dict, dict[str, Path]]:
    """Read/check frozen evidence and model file hashes, but not potency or pickle data."""
    rf.require_sha(dataset, rf.EXPECTED_DATASET, "M4 curated dataset")
    rf.load_frozen_metadata(manifest, cv, freeze)  # Full role/group/CV checks.
    report = read_object(refit)
    if report.get("status") != "FIT_ONLY_SELECTED_ENSEMBLE_REFIT_COMPLETE_NOT_CALIBRATED":
        raise ValueError("Selected M4.7 model has not completed FIT-only refit")
    if (
        report.get("fit_molecules") != rf.N_FIT
        or report.get("fit_label_counts") != {"egfr": 4343, "her2": 1524}
        or report.get("gine_refit_epochs") != 48
        or report.get("non_fit_potency_parsed") is not False
        or report.get("calibration_performed") is not False
        or report.get("threshold_selected") is not False
        or report.get("validation_or_test_scored") is not False
    ):
        raise ValueError("M4.7 fit-only refit receipt violates the frozen protocol")
    weights = report.get("weights", {})
    if not (
        math.isclose(float(weights.get("rf", -1)), RF_WEIGHT, abs_tol=1e-10)
        and math.isclose(float(weights.get("gine", -1)), GINE_WEIGHT, abs_tol=1e-10)
    ):
        raise ValueError("Refit weights differ from selected 90/10 combination")
    provenance = report.get("provenance", {})
    expected = {
        "dataset_sha256": rf.EXPECTED_DATASET,
        "manifest_sha256": rf.EXPECTED_MANIFEST,
        "cv_sha256": rf.EXPECTED_FOLDS,
        "freeze_sha256": rf.sha256_file(freeze),
        "selection_sha256": rf.sha256_file(selection),
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("Refit receipt does not match frozen source/selection hashes")
    s = read_object(selection)
    if s.get("status") != "FIT_ONLY_ENSEMBLE_WEIGHT_SELECTED_FOR_REFIT":
        raise ValueError("M4.6 selection receipt missing expected status")
    if not math.isclose(float(s.get("selected_rf_weight", -1)), RF_WEIGHT, abs_tol=1e-10):
        raise ValueError("M4.6 selected a different RF weight")
    report_files = report.get("model_files", {})
    if set(report_files) != set(EXPECTED_MODEL_NAMES):
        raise ValueError("M4.7 model receipt incomplete")
    model_paths = {}
    for kind, name in EXPECTED_MODEL_NAMES.items():
        info = report_files[kind]
        if Path(str(info.get("path", "")).replace("\\", "/")).name != name:
            raise ValueError(f"Unexpected M4.7 {kind} model filename")
        path = model_dir / name
        if not path.is_file() or rf.sha256_file(path) != info.get("sha256"):
            raise ValueError(f"M4.7 {kind} checkpoint missing or modified")
        model_paths[kind] = path
    return report, model_paths


def parse_calibration_label(raw: str, mask: int, *, sid: str, target: str) -> float | None:
    if mask not in (0, 1):
        raise ValueError("Invalid accepted-label mask")
    value = raw.strip()
    if mask == 0:
        if value:
            raise ValueError(f"Masked {target} label populated for {sid}")
        return None
    if not value:
        raise ValueError(f"Missing measured {target} label for {sid}")
    observed = float(value)
    if not math.isfinite(observed):
        raise ValueError(f"Nonfinite {target} label for {sid}")
    return observed


def load_calibration_records(dataset: Path, metadata: dict[str, dict]) -> tuple[CalibrationRecord, ...]:
    """Validate all IDs/masks but read pIC50 ONLY for calibration molecules."""
    rf.require_sha(dataset, rf.EXPECTED_DATASET, "Curated source")
    seen = set()
    chosen: list[CalibrationRecord] = []
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
            "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Curated source schema differs from M4")
        for row in reader:
            sid = row["m18c_structure_id"]
            if sid in seen or sid not in metadata:
                raise ValueError(f"Unknown or duplicate molecular identity {sid}")
            seen.add(sid)
            info = metadata[sid]
            if (
                row["scaffold_group_id"] != info["scaffold"]
                or row["egfr_mask"] != str(info["egfr_mask"])
                or row["her2_mask"] != str(info["her2_mask"])
            ):
                raise ValueError(f"M4 source scaffold/mask mismatch for {sid}")
            if info["role"] != "calibration":
                continue  # Critical: NEVER parse non-calibration potency.
            smiles = row["canonical_isomeric_smiles"]
            if not smiles:
                raise ValueError(f"Missing calibration SMILES {sid}")
            chosen.append(CalibrationRecord(
                sid=sid, smiles=smiles, scaffold=info["scaffold"], group=info["group"],
                egfr=parse_calibration_label(row["egfr_pic50"], info["egfr_mask"],
                                             sid=sid, target="egfr"),
                her2=parse_calibration_label(row["her2_pic50"], info["her2_mask"],
                                             sid=sid, target="her2"),
            ))
    if seen != set(metadata) or len(chosen) != CALIBRATION_N:
        raise ValueError("Calibration role or full source coverage differs from frozen M4")
    chosen.sort(key=lambda row: row.sid)
    observed_counts = {target: sum(getattr(row, target) is not None for row in chosen)
                       for target in TARGETS}
    if observed_counts != CALIBRATION_LABEL_N:
        raise ValueError("Calibration target-label coverage differs from frozen audit")
    return tuple(chosen)


def make_calibration_fingerprints(records: tuple[CalibrationRecord, ...]) -> np.ndarray:
    maker = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True,
    )
    features = np.empty((len(records), 2048), dtype=np.uint8)
    for i, row in enumerate(records):
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid RDKit structure: {row.sid}")
        DataStructs.ConvertToNumpyArray(maker.GetFingerprint(mol), features[i])
    return features


def load_predictive_models(paths: dict[str, Path], receipt: dict, *, device: str):
    """Load already hash-checked trusted checkpoints (joblib executes pickle code)."""
    import joblib
    import torch
    from dual_target.features.molecular_graph import GRAPH_SCHEMA_VERSION
    from dual_target.models.gnn import MolecularGNN

    forests = {}
    for target in TARGETS:
        bundle = joblib.load(paths[f"rf_{target}"])  # Trusted local files only.
        if (
            not isinstance(bundle, dict)
            or bundle.get("target") != target
            or bundle.get("feature_schema") != {
                "radius": 2, "bits": 2048, "include_chirality": True,
            }
            or bundle.get("provenance") != receipt["provenance"]
            or len(bundle["model"].estimators_) != 200
        ):
            raise ValueError(f"Incorrect RF-{target} M4.7 bundle")
        forests[target] = bundle["model"]

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    data = torch.load(paths["gine"], map_location="cpu", weights_only=True)
    if (
        data.get("graph_schema_version") != GRAPH_SCHEMA_VERSION
        or data.get("provenance") != receipt["provenance"]
        or data.get("refit_epochs") != 48
        or data.get("model_config") != {
            "hidden_dim": 128, "num_layers": 3, "dropout": 0.10,
        }
    ):
        raise ValueError("GINE M4.7 graph schema or refit provenance mismatch")
    model = MolecularGNN(**data["model_config"])
    model.load_state_dict(data["state_dict"], strict=True)
    model.to(device).eval()
    return forests, model


def predict_all(records: tuple[CalibrationRecord, ...], forests: dict,
                model, *, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict all cal molecules, with shape [N,2]; spread from RF trees only."""
    import torch
    from dual_target.data.gnn_dataset import make_graph_loader
    from dual_target.data.modeling_dataset import MoleculeRecord
    from dual_target.features.molecular_graph import molecule_to_graph

    features = make_calibration_fingerprints(records)
    rf_pred = np.empty((len(records), 2), dtype=float)
    rf_sd = np.empty((len(records), 2), dtype=float)
    for j, target in enumerate(TARGETS):
        estimator = forests[target]
        rf_pred[:, j] = estimator.predict(features)
        forest_members = np.stack(
            [tree.predict(features) for tree in estimator.estimators_], axis=0,
        )
        rf_sd[:, j] = np.std(forest_members, axis=0, ddof=0)
    graphs = []
    for row in records:
        graph = molecule_to_graph(MoleculeRecord(
            structure_id=row.sid, smiles=row.smiles, scaffold_group_id=row.group,
            egfr_mask=int(row.egfr is not None), her2_mask=int(row.her2 is not None),
            egfr_pic50=row.egfr, her2_pic50=row.her2,
        ))
        if graph.scaffold_group_id != row.group:
            raise ValueError("GINE graph has wrong similarity group")
        graphs.append(graph)
    results = []
    model.eval()
    with torch.inference_mode():
        for batch in make_graph_loader(tuple(graphs), batch_size=64, shuffle=False):
            result = model(batch.to(device)).detach().cpu().numpy()
            if result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all():
                raise ValueError("Invalid GINE calibration predictions")
            results.append(result)
    gine_pred = np.concatenate(results, axis=0)
    if gine_pred.shape != rf_pred.shape or not (
        np.isfinite(rf_pred).all() and np.isfinite(rf_sd).all()
        and np.isfinite(gine_pred).all()
    ):
        raise ValueError("Incomplete or nonfinite M4.7 model predictions")
    return rf_pred, gine_pred, rf_sd


def finite_sample_quantile(scores: np.ndarray, *, alpha: float) -> float:
    """Order-statistic quantile at ceil((n+1)*(1-alpha)), no interpolation."""
    vector = np.asarray(scores, dtype=float)
    if vector.ndim != 1 or vector.size < 1 or not np.isfinite(vector).all():
        raise ValueError("Require nonempty finite 1D calibration residuals")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    k = math.ceil((len(vector) + 1) * (1 - alpha))
    if k > len(vector):
        raise ValueError("Not enough calibration labels for requested coverage")
    return float(np.partition(vector, k - 1)[k - 1])


def calibrate_target(observed: np.ndarray, predicted: np.ndarray,
                     spread: np.ndarray) -> dict:
    """Estimate one-sided normalized and two-sided absolute-residual corrections."""
    y, yhat, sd = (
        np.asarray(x, dtype=float) for x in (observed, predicted, spread)
    )
    if not (y.ndim == yhat.ndim == sd.ndim == 1 and len(y) == len(yhat) == len(sd)):
        raise ValueError("Target calibration inputs need aligned 1D arrays")
    if not (np.isfinite(y).all() and np.isfinite(yhat).all() and np.isfinite(sd).all()):
        raise ValueError("Nonfinite target calibration inputs")
    if np.any(sd < 0):
        raise ValueError("RF spread must be nonnegative")
    width = np.maximum(sd, SPREAD_FLOOR)
    one_sided_scores = (yhat - y) / width
    correction = max(0.0, finite_sample_quantile(one_sided_scores, alpha=ONE_SIDED_ALPHA))
    absolute_correction = finite_sample_quantile(np.abs(y - yhat), alpha=TWO_SIDED_ALPHA)
    return {
        "n": len(y),
        "lower_bound_alpha": ONE_SIDED_ALPHA,
        "lower_bound_normalized_quantile": correction,
        "rf_tree_spread_floor": SPREAD_FLOOR,
        "two_sided_alpha": TWO_SIDED_ALPHA,
        "two_sided_half_width": absolute_correction,
        "calibration_mae_descriptive_only": float(np.mean(np.abs(y - yhat))),
    }


def calibrated_scores(prediction: np.ndarray, spread: np.ndarray, correction: float,
                      half_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pred, sd = np.asarray(prediction, dtype=float), np.asarray(spread, dtype=float)
    if pred.shape != sd.shape or pred.ndim != 1 or not (
        np.isfinite(pred).all() and np.isfinite(sd).all()
    ) or np.any(sd < 0):
        raise ValueError("Invalid prediction or RF spread")
    if not all(math.isfinite(x) and x >= 0 for x in (correction, half_width)):
        raise ValueError("Invalid calibration correction")
    lower = pred - correction * np.maximum(sd, SPREAD_FLOOR)
    return lower, pred - half_width, pred + half_width, pred


def build_outputs(records: tuple[CalibrationRecord, ...],
                  rf_pred: np.ndarray, gine_pred: np.ndarray, sd: np.ndarray) -> tuple[dict, list[dict]]:
    if (len(records), 2) != rf_pred.shape or rf_pred.shape != gine_pred.shape or (
        sd.shape != rf_pred.shape
    ) or len({row.sid for row in records}) != len(records):
        raise ValueError("Prediction arrays or molecule identity mismatch")
    ensemble = RF_WEIGHT * rf_pred + GINE_WEIGHT * gine_pred
    if not np.isfinite(ensemble).all():
        raise ValueError("Nonfinite calibrated ensemble prediction")
    quantiles = {}
    lows = np.empty_like(ensemble)
    interval_lo = np.empty_like(ensemble)
    interval_hi = np.empty_like(ensemble)
    for j, target in enumerate(TARGETS):
        observed_mask = np.asarray([getattr(row, target) is not None for row in records])
        y = np.asarray([getattr(row, target) for row in records if getattr(row, target) is not None])
        q = calibrate_target(y, ensemble[observed_mask, j], sd[observed_mask, j])
        quantiles[target] = q
        lows[:, j], interval_lo[:, j], interval_hi[:, j], _ = calibrated_scores(
            ensemble[:, j], sd[:, j], q["lower_bound_normalized_quantile"],
            q["two_sided_half_width"],
        )
    rows = []
    for i, record in enumerate(records):
        data = {
            "m18c_structure_id": record.sid,
            "similarity_group_id": record.group,
            "original_scaffold_group_id": record.scaffold,
        }
        for j, target in enumerate(TARGETS):
            actual = getattr(record, target)
            data.update({
                f"{target}_mask": int(actual is not None),
                f"{target}_pic50": actual if actual is not None else "",
                f"{target}_rf_pred": float(rf_pred[i, j]),
                f"{target}_gine_pred": float(gine_pred[i, j]),
                f"{target}_ensemble_pred": float(ensemble[i, j]),
                f"{target}_rf_tree_sd": float(sd[i, j]),
                f"{target}_lower_bound": float(lows[i, j]),
                f"{target}_interval_90_lo": float(interval_lo[i, j]),
                f"{target}_interval_90_hi": float(interval_hi[i, j]),
            })
        data["pat_symmetric_lower_bound_utility"] = float(min(lows[i]) - ACTIVITY_THRESHOLD)
        rows.append(data)
    return quantiles, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No calibration prediction rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--refit", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--preflight", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    paths = output_paths(args.out_prefix)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("M4.8 output already exists; do not silently overwrite")
    report, models = verify_refit(
        manifest=args.manifest, cv=args.fit_cv, freeze=args.freeze,
        selection=args.selection, dataset=args.dataset, refit=args.refit,
        model_dir=args.model_dir,
    )
    if args.preflight:
        print(json.dumps({
            "status": "PREFLIGHT_PASSED",
            "potency_labels_parsed": False,
            "stage": "M4.8_CALIBRATION_ONLY",
            "calibration_molecules": CALIBRATION_N,
            "selected_weights": {"rf": RF_WEIGHT, "gine": GINE_WEIGHT},
            "checkpoint_sha256": {k: rf.sha256_file(v) for k, v in models.items()},
        }, indent=2, sort_keys=True))
        return 0
    metadata = rf.load_frozen_metadata(args.manifest, args.fit_cv, args.freeze)
    records = load_calibration_records(args.dataset, metadata)
    forests, gine_model = load_predictive_models(models, report, device=args.device)
    rf_pred, gine_pred, sd = predict_all(records, forests, gine_model, device=args.device)
    calibrators, rows = build_outputs(records, rf_pred, gine_pred, sd)
    receipt = {
        "status": "M4_8_ENSEMBLE_CALIBRATED_PAT_SCORE_DEFINED_NOT_VALIDATED",
        "used_potency_roles": ["calibration"],
        "calibration_molecules": len(records),
        "per_target": calibrators,
        "weights": {"rf": RF_WEIGHT, "gine": GINE_WEIGHT},
        "scoring_rule": "min(egfr_ensemble_pred - egfr_q95*max(egfr_RF_tree_sd,0.1), "
                        "her2_ensemble_pred - her2_q95*max(her2_RF_tree_sd,0.1)) - 6",
        "marginal_two_sided_nominal": 0.90,
        "marginal_one_sided_nominal": 0.95,
        "joint_nominal_note": "Union-bound joint 90% only if marginal coverage assumptions hold; "
                              "not guaranteed under similarity shift",
        "calibration_model_note": "RF tree-to-tree SD is only a deterministic spread proxy. "
                                  "These quantiles apply to this exact RF90/GINE10 fit, not another model.",
        "no_threshold_selected": True,
        "no_validation_or_test_potency_access": True,
        "not_independent_performance_evidence": True,
        "provenance": {
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_manifest_sha256": rf.EXPECTED_FOLDS,
            "freeze_sha256": rf.sha256_file(args.freeze),
            "selection_sha256": rf.sha256_file(args.selection),
            "refit_sha256": rf.sha256_file(args.refit),
            "model_sha256": {k: rf.sha256_file(v) for k, v in models.items()},
            "rdkit_version": rdBase.rdkitVersion,
        },
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    write_csv(paths["predictions"], rows)
    paths["json"].write_text(json.dumps(receipt, indent=2, sort_keys=True,
                                        allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"],
        "per_target": calibrators,
        "used_potency_roles": receipt["used_potency_roles"],
        "outputs": receipt["outputs"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
