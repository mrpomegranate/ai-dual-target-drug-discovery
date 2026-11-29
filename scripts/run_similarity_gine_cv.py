"""M4.5: reference GINE fit-only CV on frozen similarity components.

Every outer CV holdout is entirely excluded from training and inner early
stopping. Graph.scaffold_group_id is deliberately set to the frozen SIM group,
so the existing M3 inner-stopping trainer remains similarity-disjoint.

No calibration, threshold, development-validation or retrospective-test labels
are parsed. The fixed 75/25 ensemble is diagnostic, not a selected final model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from scripts import run_similarity_rf_cv as rf

if TYPE_CHECKING:
    from torch_geometric.data import Data


DEFAULT_RF_OOF = Path(
    "reports/milestones/M4_4_similarity_080_RF_fit_only_oof_predictions.csv"
)


def assert_fold_isolation(records: tuple[rf.FitRecord, ...], fold: int) -> None:
    """Check frozen SIM and original BM groups, and expected partition counts."""
    if fold not in rf.FOLD_NUMBERS:
        raise ValueError(f"Unknown frozen similarity CV fold {fold}")
    train = [r for r in records if r.fold != fold]
    held = [r for r in records if r.fold == fold]
    if len(train) != 4168 or len(held) != 1042:
        raise ValueError("Frozen M4 fold sizes differ from expected counts")
    for name in ("group", "scaffold"):
        if {getattr(r, name) for r in train} & {getattr(r, name) for r in held}:
            raise ValueError(f"CV {name} leakage across fold {fold}")


def make_sim_graph(record: rf.FitRecord) -> Data:
    """Convert a fit-only record, using similarity group for inner stopping."""
    from dual_target.data.modeling_dataset import MoleculeRecord
    from dual_target.features.molecular_graph import molecule_to_graph

    modeling = MoleculeRecord(
        structure_id=record.sid,
        smiles=record.smiles,
        # Important: inner GroupShuffleSplit sees frozen SIM group, not BM ID.
        scaffold_group_id=record.group,
        egfr_mask=int(record.egfr is not None),
        her2_mask=int(record.her2 is not None),
        egfr_pic50=record.egfr,
        her2_pic50=record.her2,
    )
    graph = molecule_to_graph(modeling)
    graph.original_scaffold_group_id = record.scaffold
    graph.similarity_group_id = record.group
    return graph


def build_graphs(records: tuple[rf.FitRecord, ...]) -> dict[str, Data]:
    """Build each training graph once, keeping all IDs and masks unchanged."""
    graphs = {r.sid: make_sim_graph(r) for r in records}
    if len(graphs) != rf.N_FIT:
        raise ValueError("Graph bank must contain exactly 5,210 unique fit molecules")
    return graphs


def make_fold_view(
    records: tuple[rf.FitRecord, ...], graphs: dict[str, Data], fold: int
):
    from dual_target.data.gnn_dataset import FoldGraphViews

    assert_fold_isolation(records, fold)
    if set(graphs) != {r.sid for r in records}:
        raise ValueError("Graph bank contains missing or extra molecule identities")
    train = tuple(graphs[r.sid] for r in records if r.fold != fold)
    held = tuple(graphs[r.sid] for r in records if r.fold == fold)
    if any(graph.scaffold_group_id != graph.similarity_group_id for graph in (*train, *held)):
        raise ValueError("Inner stopping would use a non-similarity grouping")
    return FoldGraphViews(number=fold, fit=train, holdout=held)


def predict_holdout(model, graphs: tuple[Data, ...], *, device, batch_size: int):
    """Return [N,2] in the exact same order as the held-out graph sequence."""
    import torch
    from dual_target.data.gnn_dataset import make_graph_loader

    model.eval()
    pairs = []
    with torch.inference_mode():
        for cpu_batch in make_graph_loader(graphs, batch_size=batch_size, shuffle=False):
            outputs = model(cpu_batch.to(device)).detach().cpu().numpy()
            if outputs.ndim != 2 or outputs.shape[1] != 2 or not np.isfinite(outputs).all():
                raise ValueError("GINE predictions must be finite two-target arrays")
            pairs.append(outputs)
    result = np.concatenate(pairs, axis=0)
    if result.shape != (len(graphs), 2):
        raise ValueError("GINE holdout prediction count mismatch")
    return result


def load_rf_predictions(path: Path, records: tuple[rf.FitRecord, ...]) -> np.ndarray:
    """Strictly align already-completed M4.4 RF predictions to GINE source rows."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing M4.4 reference RF OOF CSV: {path}")
    seen: dict[str, dict] = {}
    required = {
        "m18c_structure_id", "similarity_group_id", "original_scaffold_group_id",
        "holdout_fold", "egfr_mask", "her2_mask", "egfr_pic50", "her2_pic50",
        "egfr_pred", "her2_pred",
    }
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("M4.4 RF OOF CSV schema mismatch")
        for row in reader:
            sid = row["m18c_structure_id"]
            if not sid or sid in seen:
                raise ValueError("Duplicate or empty RF OOF molecule identity")
            seen[sid] = row
    if set(seen) != {r.sid for r in records}:
        raise ValueError("RF OOF identities differ from frozen M4 fit records")

    result = np.full((len(records), 2), np.nan, dtype=float)
    for i, record in enumerate(records):
        row = seen[record.sid]
        if (
            row["similarity_group_id"] != record.group
            or row["original_scaffold_group_id"] != record.scaffold
            or int(row["holdout_fold"]) != record.fold
        ):
            raise ValueError("RF OOF group or CV fold differs from frozen M4 assignments")
        for j, target in enumerate(("egfr", "her2")):
            observed = getattr(record, target)
            expected_mask = int(observed is not None)
            if int(row[f"{target}_mask"]) != expected_mask:
                raise ValueError("RF OOF measurement mask mismatch")
            old = row[f"{target}_pic50"].strip()
            if expected_mask:
                if not old or not math.isclose(float(old), observed, rel_tol=0, abs_tol=1e-4):
                    raise ValueError("RF OOF observed potency differs from frozen fit")
            elif old:
                raise ValueError("RF OOF exposed potency for a missing target")
            result[i, j] = float(row[f"{target}_pred"])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite RF predictions")
    return result


def compare_oof(
    records: tuple[rf.FitRecord, ...], rf_preds: np.ndarray, gine_preds: np.ndarray
) -> dict:
    """Matched exploratory 75/25 comparison; no weight selection."""
    if rf_preds.shape != (len(records), 2) or gine_preds.shape != rf_preds.shape:
        raise ValueError("RF/GINE matrices must align one-to-one")
    if not np.isfinite(rf_preds).all() or not np.isfinite(gine_preds).all():
        raise ValueError("Nonfinite RF/GINE OOF predictions")
    mix = 0.75 * rf_preds + 0.25 * gine_preds
    scores = {}
    for name, values in (("rf", rf_preds), ("gine", gine_preds), ("rf75_gine25", mix)):
        _, _, pooled, by_fold, diagnostic = rf.evaluate_oof(records, values)
        scores[name] = {"pooled": pooled, "by_fold": by_fold, "diagnostics": diagnostic}
    return scores


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fit-cv", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--rf-oof", type=Path, default=DEFAULT_RF_OOF)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--preflight", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.max_epochs < 20 or args.patience < 1:
        raise ValueError("Reference GINE requires max_epochs >=20 and patience >=1")
    metadata = rf.load_frozen_metadata(args.manifest, args.fit_cv, args.freeze)
    rf.require_sha(args.dataset, rf.EXPECTED_DATASET, "M2.1 curated source")
    if args.preflight:
        print(json.dumps({
            "status": "PREFLIGHT_PASSED",
            "dataset_sha256": rf.EXPECTED_DATASET,
            "manifest_sha256": rf.EXPECTED_MANIFEST,
            "fit_cv_manifest_sha256": rf.EXPECTED_FOLDS,
            "molecules": rf.N_FIT,
            "inner_stop_groups": "frozen_similarity_components",
            "potency_labels_parsed": False,
        }, indent=2, sort_keys=True))
        return

    # Ensure a failed or repeated experiment cannot overwrite earlier evidence.
    targets = {
        "json": args.out_prefix.with_suffix(".json"),
        "oof": args.out_prefix.with_name(args.out_prefix.name + "_oof_predictions.csv"),
        "groups": args.out_prefix.with_name(args.out_prefix.name + "_group_metrics.csv"),
        "matched": args.out_prefix.with_name(args.out_prefix.name + "_matched_comparison.json"),
    }
    if any(p.exists() for p in targets.values()):
        raise FileExistsError("M4.5 results already exist; refusing silent overwrite")

    import torch
    from dual_target.training.gnn_training import (
        GNNTrainingConfig,
        refit_cv_training_graphs,
        train_with_inner_stopping,
    )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch reports CUDA unavailable")
    torch_device = torch.device(args.device)
    records = rf.load_fit_only(args.dataset, metadata)
    for fold in sorted(rf.FOLD_NUMBERS):
        assert_fold_isolation(records, fold)
    rf_preds = load_rf_predictions(args.rf_oof, records)
    bank = build_graphs(records)
    config = replace(
        GNNTrainingConfig(), architecture="gine", max_epochs=args.max_epochs,
        patience=args.patience, seed=719,
    )
    predictions = np.full((len(records), 2), np.nan, dtype=float)
    summaries = []
    for fold in sorted(rf.FOLD_NUMBERS):
        view = make_fold_view(records, bank, fold)
        result = train_with_inner_stopping(view, config=config, device=torch_device)
        model = refit_cv_training_graphs(
            view, epochs=result.best_epoch, config=config, device=torch_device,
        )
        output = predict_holdout(
            model, view.holdout, device=torch_device, batch_size=config.batch_size,
        )
        indices = np.array([i for i, r in enumerate(records) if r.fold == fold])
        predictions[indices] = output
        summaries.append({
            "fold": fold,
            "train_n": len(view.fit), "holdout_n": len(view.holdout),
            "inner_train_n": result.inner_train_molecules,
            "inner_stop_n": result.inner_stop_molecules,
            "inner_train_similarity_groups": result.inner_train_scaffolds,
            "inner_stop_similarity_groups": result.inner_stop_scaffolds,
            "selected_epoch": result.best_epoch,
            "epochs_ran": result.epochs_ran,
            "inner_stop_mae": result.best_inner_mae,
        })
        print(f"M4.5 fold {fold} complete: epoch {result.best_epoch}", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("Missing or non-finite GINE OOF predictions")

    oof_rows, group_rows, pooled, per_fold, diagnostics = rf.evaluate_oof(records, predictions)
    matched = compare_oof(records, rf_preds, predictions)
    report = {
        "status": "FIT_ONLY_REFERENCE_GINE_OOF_COMPLETE",
        "role": "fit_only",
        "not_independent_test": True,
        "non_fit_potency_parsed": False,
        "dataset_sha256": rf.EXPECTED_DATASET,
        "manifest_sha256": rf.EXPECTED_MANIFEST,
        "cv_sha256": rf.EXPECTED_FOLDS,
        "freeze_receipt_sha256": rf.sha256_file(args.freeze),
        "rf_oof_sha256": rf.sha256_file(args.rf_oof),
        "graph_inner_stop_key": "similarity_group_id",
        "configuration": asdict(config),
        "device": args.device,
        "fold_training": summaries,
        "observed_oof_metrics": pooled,
        "per_fold": per_fold,
        "diagnostics": diagnostics,
        "fixed_ensemble_weight": {"rf": 0.75, "gine": 0.25},
        "limitations": [
            "CV fold 0 is dominated by a 727-molecule similarity component",
            "The 75/25 ensemble is a prespecified diagnostic, not tuned here",
            "Inner early stopping is grouped by frozen similarity components",
            "Calibration/threshold/validation/test potency was never parsed",
            "Retrospective source cohort is not fresh external confirmation",
        ],
    }
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    rf._write_csv(targets["oof"], oof_rows)
    rf._write_csv(targets["groups"], group_rows)
    targets["json"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    targets["matched"].write_text(json.dumps(matched, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "gine": pooled, "matched_comparison": {
            name: scores["pooled"] for name, scores in matched.items()
        },
        "files": {name: str(path) for name, path in targets.items()},
    }, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
