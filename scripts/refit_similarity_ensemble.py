"""M4.7: refit the selected 90/10 EGFR/HER2 ensemble on frozen M4 FIT only.

No calibration, threshold, validation, or retrospective-test potency is parsed.
The final GINE epoch count is the median of fit-only CV inner-stop selections.
This stage fits prediction models only; it does NOT calibrate uncertainty or PAT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np
from rdkit import rdBase
from sklearn.ensemble import RandomForestRegressor

from scripts import run_similarity_rf_cv as rf

TARGETS = ("egfr", "her2")
EXPECTED_WEIGHTS = (0.90, 0.10)
EXPECTED_SELECTION = "minimize_equal_target_pooled_MAE_on_fit_only_OOF"
EXPECTED_EPOCHS = (61, 34, 14, 48, 53)  # Prior reviewed M4.5 fold report.


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def require_report_links(
    selection: dict, rf_report: dict, gine_report: dict, *,
    selection_path: Path, rf_path: Path, gine_path: Path,
    freeze: Path, manifest: Path, cv: Path,
) -> tuple[float, float, int, dict]:
    """Fail closed on evidence mismatch without loading any molecule potency."""
    rf.require_sha(manifest, rf.EXPECTED_MANIFEST, "M4 manifest")
    rf.require_sha(cv, rf.EXPECTED_FOLDS, "M4 fit CV")
    if selection.get("status") != "FIT_ONLY_ENSEMBLE_WEIGHT_SELECTED_FOR_REFIT":
        raise ValueError("M4.6 ensemble weight has not been frozen for refit")
    if selection.get("selection_criterion") != EXPECTED_SELECTION:
        raise ValueError("Unexpected M4.6 selection objective")
    if selection.get("potency_roles_parsed") != ["fit"]:
        raise ValueError("M4.6 selection evidence must use FIT labels only")
    weight_rf = float(selection.get("selected_rf_weight", float("nan")))
    weight_gine = float(selection.get("selected_gine_weight", float("nan")))
    if (
        not math.isclose(weight_rf, EXPECTED_WEIGHTS[0], rel_tol=0, abs_tol=1e-10)
        or not math.isclose(weight_gine, EXPECTED_WEIGHTS[1], rel_tol=0, abs_tol=1e-10)
        or not math.isclose(weight_rf + weight_gine, 1.0, abs_tol=1e-10)
    ):
        raise ValueError("Unexpected selected RF/GINE weights")
    evidence = selection.get("provenance", {})
    expected = {
        "dataset_sha256": rf.EXPECTED_DATASET,
        "manifest_sha256": rf.EXPECTED_MANIFEST,
        "fit_cv_sha256": rf.EXPECTED_FOLDS,
        "freeze_sha256": rf.sha256_file(freeze),
        "rf_json_sha256": rf.sha256_file(rf_path),
        "gine_json_sha256": rf.sha256_file(gine_path),
    }
    if any(evidence.get(k) != value for k, value in expected.items()):
        raise ValueError("Selection evidence points to different frozen model results")
    if rf_report.get("status") != "FIT_ONLY_REFERENCE_RF_OOF_COMPLETE":
        raise ValueError("M4.4 RF reference report incomplete")
    if gine_report.get("status") != "FIT_ONLY_REFERENCE_GINE_OOF_COMPLETE":
        raise ValueError("M4.5 GINE reference report incomplete")
    rfc = rf_report.get("configuration", {})
    if rfc.get("n_estimators") != 200 or rfc.get("max_features") != "sqrt" or (
        rfc.get("random_state") != 714 or rfc.get("radius") != 2
        or rfc.get("fingerprint_bits") != 2048
        or rfc.get("include_chirality") is not True
    ):
        raise ValueError("RF reference model recipe differs from selected workflow")
    if (
        gine_report.get("graph_inner_stop_key") != "similarity_group_id"
        or gine_report.get("non_fit_potency_parsed") is not False
        or rf_report.get("non_fit_potency_parsed") is not False
    ):
        raise ValueError("References must use FIT-only similarity-group safeguards")
    for report in (rf_report, gine_report):
        prov = report.get("provenance", report)
        for field, value in (
            ("dataset_sha256", rf.EXPECTED_DATASET),
            ("manifest_sha256", rf.EXPECTED_MANIFEST),
            ("cv_sha256", rf.EXPECTED_FOLDS),
            ("freeze_receipt_sha256", expected["freeze_sha256"]),
        ):
            if prov.get(field) != value:
                raise ValueError(f"Reference model mismatch: {field}")
    config = gine_report.get("configuration", {})
    if (
        config.get("architecture") != "gine"
        or config.get("seed") != 719
        or config.get("max_epochs") != 80
        or config.get("patience") != 12
    ):
        raise ValueError("GINE reference training recipe differs from reviewed M4.5")
    folds = gine_report.get("fold_training", [])
    if sorted(item.get("fold") for item in folds) != list(range(5)):
        raise ValueError("GINE report must contain exactly five unique fold decisions")
    epochs = tuple(next(item["selected_epoch"] for item in folds if item["fold"] == i)
                   for i in range(5))
    if any(type(epoch) is not int for epoch in epochs) or epochs != EXPECTED_EPOCHS:
        raise ValueError("GINE selected epochs differ from reviewed M4.5 evidence")
    final_epochs = int(median(epochs))
    if final_epochs < 1 or final_epochs > config["max_epochs"]:
        raise ValueError("Invalid median GINE refit epoch count")
    if not selection_path.is_file():
        raise FileNotFoundError(selection_path)
    return weight_rf, weight_gine, final_epochs, config


def train_target_forests(records: tuple[rf.FitRecord, ...], features: np.ndarray) -> dict:
    """Refit identical RF reference recipe on ALL measured FIT labels per target."""
    if features.shape != (rf.N_FIT, rf.FP_BITS) or len(records) != rf.N_FIT:
        raise ValueError("Expected exactly 5,210 fitting molecule fingerprints")
    models: dict = {}
    for target in TARGETS:
        indices = np.asarray([i for i, row in enumerate(records)
                              if getattr(row, target) is not None], dtype=int)
        if len(indices) < 2:
            raise ValueError(f"Not enough FIT labels for {target}")
        y = np.asarray([getattr(records[i], target) for i in indices], dtype=float)
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite {target} fit labels")
        model = RandomForestRegressor(
            n_estimators=rf.N_TREES,
            max_features="sqrt",
            random_state=rf.SEED,
            n_jobs=-1,
        )
        model.fit(features[indices], y)
        models[target] = (model, len(indices))
    return models


def refit_gine(records: tuple[rf.FitRecord, ...], config_data: dict,
               epochs: int, device_name: str):
    """Train a FRESH GINE for the fixed CV-selected epoch count on all FIT graphs."""
    import torch
    from dual_target.data.gnn_dataset import make_graph_loader
    from dual_target.models.gnn import masked_huber_loss
    from dual_target.training.gnn_training import (
        GNNTrainingConfig,
        _make_model,
        _seed_torch,
    )

    from scripts.run_similarity_gine_cv import make_sim_graph

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config = GNNTrainingConfig(**config_data)
    if config.architecture != "gine" or epochs < 1 or epochs > config.max_epochs:
        raise ValueError("Invalid final GINE refit recipe")
    if len(records) != rf.N_FIT:
        raise ValueError("GINE must refit exactly the 5,210 frozen FIT molecules")
    graphs = tuple(make_sim_graph(record) for record in records)
    if len({graph.structure_id for graph in graphs}) != len(graphs) or any(
        graph.scaffold_group_id != graph.similarity_group_id for graph in graphs
    ):
        raise ValueError("GINE input identity or similarity grouping changed")
    device = torch.device(device_name)
    _seed_torch(config.seed)
    model = _make_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    loader = make_graph_loader(
        graphs, batch_size=config.batch_size, shuffle=True, seed=config.seed,
    )
    last_loss = None
    for epoch in range(1, epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for cpu_batch in loader:
            batch = cpu_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(batch)
            loss = masked_huber_loss(
                predicted, batch.y, batch.y_mask, delta=config.huber_delta,
            )
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite GINE FIT loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            total += float(loss.detach().cpu())
            batches += 1
        last_loss = total / batches
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"M4.7 final GINE refit: epoch {epoch}/{epochs}, mean batch loss={last_loss:.5f}", flush=True)
    return model.eval().cpu(), config, last_loss


def _output_paths(out_prefix: Path, model_dir: Path) -> dict[str, Path]:
    stem = "M4_7_similarity_080"
    return {
        "rf_egfr": model_dir / f"{stem}_RF_EGFR.joblib",
        "rf_her2": model_dir / f"{stem}_RF_HER2.joblib",
        "gine": model_dir / f"{stem}_GINE_fit_only.pt",
        "report": out_prefix.with_suffix(".json"),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--rf-json", type=Path, required=True)
    parser.add_argument("--gine-json", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--preflight", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    metadata = rf.load_frozen_metadata(args.manifest, args.fit_cv, args.freeze)
    rf.require_sha(args.dataset, rf.EXPECTED_DATASET, "Curated dataset")
    selected = read_object(args.selection)
    rf_report = read_object(args.rf_json)
    gine_report = read_object(args.gine_json)
    rf_weight, gine_weight, epochs, config_data = require_report_links(
        selected, rf_report, gine_report, selection_path=args.selection,
        rf_path=args.rf_json, gine_path=args.gine_json,
        freeze=args.freeze, manifest=args.manifest, cv=args.fit_cv,
    )
    paths = _output_paths(args.out_prefix, args.model_dir)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("M4.7 refit artifacts already exist; do not silently overwrite")
    if args.preflight:
        print(json.dumps({
            "status": "PREFLIGHT_PASSED",
            "potency_labels_parsed": False,
            "fit_molecules": rf.N_FIT,
            "selected_weights": {"rf": rf_weight, "gine": gine_weight},
            "gine_final_epochs": epochs,
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "cv_sha256": rf.EXPECTED_FOLDS,
        }, indent=2, sort_keys=True))
        return

    records = rf.load_fit_only(args.dataset, metadata)
    if len(records) != rf.N_FIT:
        raise ValueError("M4.7 refit must use exactly the 5,210 fitting molecules")
    matrix = rf.make_features(records)
    forests = train_target_forests(records, matrix)
    print("M4.7 RF refit complete for both targets", flush=True)
    model, config, last_loss = refit_gine(records, config_data, epochs, args.device)
    print("M4.7 GINE refit complete", flush=True)

    import joblib
    import torch
    from dual_target.features.molecular_graph import (
        ATOM_CARDINALITIES,
        ATOM_FEATURE_NAMES,
        BOND_CARDINALITIES,
        BOND_FEATURE_NAMES,
        GRAPH_SCHEMA_VERSION,
    )

    provenance = {
        "dataset_sha256": rf.EXPECTED_DATASET,
        "manifest_sha256": rf.EXPECTED_MANIFEST,
        "cv_sha256": rf.EXPECTED_FOLDS,
        "freeze_sha256": rf.sha256_file(args.freeze),
        "selection_sha256": rf.sha256_file(args.selection),
        "rf_reference_sha256": rf.sha256_file(args.rf_json),
        "gine_reference_sha256": rf.sha256_file(args.gine_json),
        "fit_id_sha256": hashlib.sha256(
            "\n".join(r.sid for r in records).encode("utf-8")
        ).hexdigest(),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    for target, artifact in (("egfr", "rf_egfr"), ("her2", "rf_her2")):
        forest, label_n = forests[target]
        joblib.dump({
            "model": forest, "target": target, "fit_target_labels": label_n,
            "feature_schema": {"radius": 2, "bits": 2048, "include_chirality": True},
            "provenance": provenance,
        }, paths[artifact])
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "model_config": {"hidden_dim": config.hidden_dim, "num_layers": config.num_layers,
                         "dropout": config.dropout},
        "training_config": asdict(config),
        "refit_epochs": epochs,
        "graph_schema_version": GRAPH_SCHEMA_VERSION,
        "atom_feature_names": ATOM_FEATURE_NAMES,
        "bond_feature_names": BOND_FEATURE_NAMES,
        "atom_cardinalities": ATOM_CARDINALITIES,
        "bond_cardinalities": BOND_CARDINALITIES,
        "provenance": provenance,
    }, paths["gine"])
    report = {
        "status": "FIT_ONLY_SELECTED_ENSEMBLE_REFIT_COMPLETE_NOT_CALIBRATED",
        "fit_molecules": rf.N_FIT,
        "fit_label_counts": {target: forests[target][1] for target in TARGETS},
        "weights": {"rf": rf_weight, "gine": gine_weight},
        "gine_refit_epochs": epochs,
        "gine_fold_selected_epochs": list(EXPECTED_EPOCHS),
        "gine_last_batch_average_loss": last_loss,
        "rf_config": {"n_estimators": 200, "max_features": "sqrt", "seed": 714,
                      "radius": 2, "fingerprint_bits": 2048, "chirality": True},
        "gine_config": asdict(config),
        "model_files": {name: {"path": str(paths[name]), "sha256": rf.sha256_file(paths[name])}
                        for name in ("rf_egfr", "rf_her2", "gine")},
        "provenance": provenance,
        "torch_version": torch.__version__,
        "rdkit_version": rdBase.rdkitVersion,
        "non_fit_potency_parsed": False,
        "calibration_performed": False,
        "threshold_selected": False,
        "validation_or_test_scored": False,
        "limitations": [
            "Selected 90/10 weight came from fit-only OOF optimization and is not independently validated.",
            "GINE refit epoch is the median of the five reviewed inner-stop selected epochs.",
            "The calibration, threshold, validation, and retrospective-test roles are reserved.",
            "Historical M3 test was consumed; no new independent test was created.",
        ],
    }
    paths["report"].write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"], "weights": report["weights"],
        "gine_refit_epochs": epochs, "fit_label_counts": report["fit_label_counts"],
        "model_files": report["model_files"], "report": str(paths["report"]),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
