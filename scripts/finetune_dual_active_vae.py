"""M5.4: fine-tune the frozen FIT-only VAE300 on 400 measured FIT dual-actives.

Only FIT potency fields are read, only for selecting dual-active fine-tune
structures. The M4 predictor/calibration/cutoff are never touched. Output is
unscored prior-sampled chemistry, not verified inhibition or synthesis.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import generate_similarity_brics as brics
from scripts import run_similarity_rf_cv as rf
from scripts import train_fit_smiles_vae as vae

POLICY = "M5.4-fit-dual-active-only-finetuned-VAE300-v1"
PARENT_POLICY = vae.POLICY
EXPECTED_DUAL_ACTIVE = 400


@dataclass(frozen=True)
class FineTuneConfig:
    seed: int = 715
    epochs: int = 20
    learning_rate: float = 0.0001
    batch_size: int = 32
    beta: float = 0.1
    grad_clip: float = 5.0

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be nonnegative integer")
        for key in ("epochs", "batch_size"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive integer")
        if not 0 < self.learning_rate <= 0.01 or not math.isfinite(self.learning_rate):
            raise ValueError("Invalid learning rate")
        if not 0 < self.beta <= 1 or not math.isfinite(self.beta):
            raise ValueError("Invalid beta")
        if not self.grad_clip > 0 or not math.isfinite(self.grad_clip):
            raise ValueError("Invalid gradient clipping threshold")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha_of_lines(items: list[str]) -> str:
    return vae.sha_bytes("\n".join(items).encode("utf-8"))


def paths_for(prefix: Path) -> dict[str, Path]:
    return {
        "json": prefix.with_suffix(".json"),
        "candidates": prefix.with_name(prefix.name + "_candidates.csv"),
    }


def load_parent_report(
    parent_report: Path, parent_checkpoint: Path, origin: dict,
    *, fit_smiles: list[str],
) -> dict:
    """Validate the exact 300-epoch parent provenance before loading weights."""
    report = json.loads(parent_report.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise TypeError("Parent VAE report must be a JSON object")
    check(report.get("status") == "M5_2_VAE_FIT_ONLY_TRAINED" and
          report.get("policy") == PARENT_POLICY and
          report.get("potency_labels_parsed") is False and
          report.get("m4_predictor_modified") is False,
          "Parent must be an original label-free FIT-only VAE")
    check(report.get("origin") == origin, "Parent training provenance changed")
    check(report.get("checkpoint_sha256") == rf.sha256_file(parent_checkpoint),
          "Parent VAE checkpoint SHA-256 mismatch")
    trained = report.get("training_stats", {})
    check(trained.get("fit_structures") == 5210 and
          trained.get("trained_structures") == 5210 and
          trained.get("excluded_long_smiles") == 0 and
          trained.get("smiles_training_sha256") == sha_of_lines(fit_smiles),
          "Parent VAE FIT-only data inventory differs")
    arch = report.get("architecture", {})
    check(arch.get("epochs") == 300 and arch.get("seed") == 714 and
          arch.get("max_length") == 192,
          "Expected the specified 300-epoch unconditional VAE parent")
    vocab = report.get("vocab", [])
    check(isinstance(vocab, list) and len(vocab) > 3 and
          tuple(vocab[:3]) == vae.SPECIAL and len(set(vocab)) == len(vocab),
          "Parent VAE vocabulary invalid")
    return report


def load_parent_checkpoint(parent_checkpoint: Path, parent_report: dict) -> tuple:
    """Load only a trusted, hash-verified checkpoint; never change its vocabulary."""
    payload = torch.load(parent_checkpoint, map_location="cpu", weights_only=True)
    check(payload.get("policy") == PARENT_POLICY and
          payload.get("status") == "M5_2_VAE_FIT_ONLY_TRAINED" and
          payload.get("origin") == parent_report["origin"] and
          payload.get("architecture") == parent_report["architecture"] and
          list(payload.get("vocab", [])) == parent_report["vocab"],
          "Parent checkpoint and training report disagree")
    architecture = vae.VAEConfig(**payload["architecture"])
    vocab = tuple(payload["vocab"])
    model = vae.SmilesVAE(len(vocab), architecture)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, vocab


def fine_tune_model(
    model: vae.SmilesVAE, vocab: tuple[str, ...], seed_smiles: list[str],
    config: FineTuneConfig, *, device: torch.device,
) -> list[dict]:
    """Fixed-epoch training; the selected epoch is not chosen using screening scores."""
    check(bool(seed_smiles) and len(seed_smiles) == len(set(seed_smiles)),
          "Fine-tuning examples must have unique SMILES")
    tokens, lengths = vae.tokenize(seed_smiles, vocab, model.config.max_length)
    loader_seed = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        TensorDataset(tokens, lengths), batch_size=config.batch_size,
        shuffle=True, generator=loader_seed, num_workers=0,
    )
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = total_ce = total_kl = seen = 0.0
        for batch, sizes in loader:
            batch, sizes = batch.to(device), sizes.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model(batch, sizes)
            loss, ce, kl = vae.vae_batch_loss(
                logits, batch[:, 1:], mu, logvar, config.beta,
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite dual-active VAE fine-tuning loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            n = len(batch)
            total_loss += float(loss.detach().cpu()) * n
            total_ce += ce * n
            total_kl += kl * n
            seen += n
        entry = {
            "epoch": epoch, "loss_per_molecule": total_loss / seen,
            "cross_entropy_per_molecule": total_ce / seen,
            "kl_per_molecule": total_kl / seen, "beta": config.beta,
        }
        history.append(entry)
        print(f"M5.4 dual-active VAE epoch {epoch}/{config.epochs}: "
              f"loss={entry['loss_per_molecule']:.4f}", flush=True)
    model.eval()
    return history


def augment_generation(
    rows: list[dict], seed_smiles: list[str], *, expected_n: int,
) -> dict:
    """Add seed-neighbor diagnostics, preserve prior-sampling and novelty flags."""
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True,
    )
    seed_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in seed_smiles]
    seen: set[str] = set()
    similarities = []
    for row in rows:
        smiles = row["canonical_isomeric_smiles"]
        check(smiles not in seen, "Duplicate generated candidate")
        seen.add(smiles)
        similarity = max(DataStructs.BulkTanimotoSimilarity(
            gen.GetFingerprint(Chem.MolFromSmiles(smiles)), seed_fps,
        ))
        row["candidate_id"] = "VAEFT1-" + vae.sha_bytes(smiles.encode())[:24]
        row["generation_method"] = "SMILES_VAE_dual_active_finetuned_prior"
        row["max_tanimoto_to_dual_active_fit"] = round(float(similarity), 6)
        similarities.append(similarity)
    check(len(rows) <= expected_n, "Generated more than requested")
    ordered = sorted(similarities)
    if not ordered:
        return {"count": 0, "median": None, "max": None}
    n = len(ordered)
    median = (ordered[n // 2] if n % 2 else
              (ordered[n // 2 - 1] + ordered[n // 2]) / 2)
    return {
        "count": n, "median": float(median), "max": float(ordered[-1]),
        "high_similarity_to_seed_ge_0_8": sum(value >= .8 for value in similarities),
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    base = Path("reports/milestones")
    p.add_argument("--mode", choices=("preflight", "finetune", "generate"),
                   default="preflight")
    p.add_argument("--dataset", type=Path,
                   default=Path("data/interim/M2_1_scaffold_split_molecules.csv"))
    p.add_argument("--manifest", type=Path,
                   default=Path("data/interim/M4_0_similarity_080_candidate_manifest.csv"))
    p.add_argument("--fit-cv", type=Path,
                   default=base / "M4_1_similarity_080_integrity_fit_cv_folds.csv")
    p.add_argument("--freeze", type=Path,
                   default=base / "M4_3_similarity_080_FROZEN.json")
    p.add_argument("--screening-freeze", type=Path,
                   default=base / "M4_11_similarity_080_SCREENING_FROZEN.json")
    p.add_argument("--parent-checkpoint", type=Path,
                   default=Path("artifacts/models/M5_2c_similarity_080_SMILES_VAE_300ep.pt"))
    p.add_argument("--parent-report", type=Path,
                   default=base / "M5_2c_similarity_080_SMILES_VAE_300ep_training.json")
    p.add_argument("--checkpoint", type=Path,
                   default=Path("artifacts/models/M5_4_similarity_080_DualActive_VAE_finetuned.pt"))
    p.add_argument("--train-report", type=Path,
                   default=base / "M5_4_similarity_080_DualActive_VAE_finetune.json")
    p.add_argument("--out-prefix", type=Path,
                   default=base / "M5_4_similarity_080_DualActive_VAE_candidates")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--learning-rate", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=715)
    p.add_argument("--requested", type=int, default=1000)
    p.add_argument("--attempts", type=int, default=30000)
    p.add_argument("--sample-batch-size", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    frozen = brics.validate_receipts(
        args.screening_freeze, args.dataset, args.manifest,
        args.fit_cv, args.freeze,
    )
    fit_smiles, all_known = vae.smiles_inventory(args.dataset, frozen)
    origin = {
        "dataset_sha256": rf.EXPECTED_DATASET,
        "manifest_sha256": rf.EXPECTED_MANIFEST,
        "fit_cv_sha256": rf.EXPECTED_FOLDS,
        "screening_freeze_sha256": rf.sha256_file(args.screening_freeze),
        "fit_smiles_sha256": sha_of_lines(fit_smiles),
        "train_smiles_sha256": sha_of_lines(fit_smiles),
    }
    parent = load_parent_report(args.parent_report, args.parent_checkpoint, origin,
                                fit_smiles=fit_smiles)
    parent_meta = {
        "parent_checkpoint_sha256": rf.sha256_file(args.parent_checkpoint),
        "parent_report_sha256": rf.sha256_file(args.parent_report),
    }
    config = FineTuneConfig(seed=args.seed, epochs=args.epochs,
                            learning_rate=args.learning_rate)
    if args.mode == "preflight":
        print(json.dumps({
            "status": "M5_4_DUAL_ACTIVE_PREFLIGHT_PASSED",
            "fit_structures": len(fit_smiles),
            "expected_fit_dual_active": EXPECTED_DUAL_ACTIVE,
            "pretrained_epochs": parent["architecture"]["epochs"],
            "parent_checkpoint_sha256": parent_meta["parent_checkpoint_sha256"],
            "potency_labels_parsed": False,
            "m4_predictor_modified": False,
            "finetune": asdict(config),
        }, indent=2, sort_keys=True))
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu")
    device = torch.device(args.device)

    if args.mode == "finetune":
        if args.checkpoint.exists() or args.train_report.exists():
            raise FileExistsError("Fine-tuning refuses to overwrite a checkpoint/report")
        seeds, _, _ = brics.extract_seeds(args.dataset, frozen)
        check(len(seeds) == EXPECTED_DUAL_ACTIVE, "Expected 400 FIT dual-active seeds")
        ids = [sid for sid, _ in seeds]
        smiles = [s for _, s in seeds]
        model, vocab = load_parent_checkpoint(args.parent_checkpoint, parent)
        history = fine_tune_model(model, vocab, smiles, config, device=device)
        payload = {
            "policy": POLICY, "status": "M5_4_DUAL_ACTIVE_VAE_FINETUNED",
            "parent": parent_meta, "origin": origin,
            "base_architecture": parent["architecture"],
            "vocab": vocab, "finetune": asdict(config),
            "seed_count": len(seeds),
            "seed_ids_sha256": sha_of_lines(ids),
            "seed_smiles_sha256": sha_of_lines(smiles),
            "seed_smiles": tuple(smiles),
            "state_dict": {k: v.detach().cpu().clone()
                           for k, v in model.state_dict().items()},
        }
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, args.checkpoint)
        report = {
            "status": payload["status"], "policy": POLICY,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": rf.sha256_file(args.checkpoint),
            "origin": origin, "parent": parent_meta,
            "base_architecture": parent["architecture"],
            "vocab": list(vocab), "finetune": asdict(config),
            "seed_count": len(seeds),
            "seed_ids_sha256": payload["seed_ids_sha256"],
            "seed_smiles_sha256": payload["seed_smiles_sha256"],
            "epochs": history, "potency_roles_read": ["fit"],
            "non_fit_potency_read": False,
            "m4_predictor_modified": False,
            "model_predictions_calculated": False,
            "warnings": [
                "This is activity-focused training, not proof of inhibitory potency.",
                "All 400 seed structures were present during RF/GINE fitting: screening is not external validation.",
                "Fine-tuning can memorize dual-active FIT scaffolds; inspect nearest-neighbor similarities.",
                "Fixed epoch count; no reserved labels used to select a checkpoint.",
            ],
        }
        args.train_report.parent.mkdir(parents=True, exist_ok=True)
        args.train_report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        print(json.dumps({
            "status": report["status"], "seed_count": len(seeds),
            "parent_checkpoint_sha256": parent_meta["parent_checkpoint_sha256"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "final_epoch": history[-1],
        }, indent=2, sort_keys=True))
        return 0

    # Generation does not parse potency labels: use hashed FIT-only seed inventory.
    report = json.loads(args.train_report.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise TypeError("Fine-tuning report must be a JSON object")
    check(report.get("status") == "M5_4_DUAL_ACTIVE_VAE_FINETUNED" and
          report.get("policy") == POLICY and
          report.get("origin") == origin and
          report.get("parent") == parent_meta and
          report.get("seed_count") == EXPECTED_DUAL_ACTIVE and
          report.get("potency_roles_read") == ["fit"] and
          report.get("non_fit_potency_read") is False and
          report.get("checkpoint_sha256") == rf.sha256_file(args.checkpoint),
          "Dual-active fine-tuning report/provenance mismatch")
    paths = paths_for(args.out_prefix)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Refusing to overwrite existing dual-active VAE outputs")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    check(ckpt.get("status") == report["status"] and
          ckpt.get("policy") == POLICY and
          ckpt.get("parent") == parent_meta and
          ckpt.get("origin") == origin and
          ckpt.get("seed_count") == EXPECTED_DUAL_ACTIVE and
          ckpt.get("seed_ids_sha256") == report["seed_ids_sha256"] and
          ckpt.get("seed_smiles_sha256") == report["seed_smiles_sha256"] and
          list(ckpt.get("vocab", [])) == report["vocab"] and
          ckpt.get("base_architecture") == report["base_architecture"] and
          ckpt.get("finetune") == report["finetune"],
          "Fine-tuned checkpoint does not match its report")
    model = vae.SmilesVAE(
        len(ckpt["vocab"]), vae.VAEConfig(**ckpt["base_architecture"]),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    sampling = vae.SamplingConfig(
        seed=714, requested=args.requested, attempts=args.attempts,
        batch_size=args.sample_batch_size, temperature=args.temperature,
    )
    rows, counts = vae.generate_library(
        model, tuple(ckpt["vocab"]), all_known, fit_smiles,
        sampling, brics.GenerationConfig(), device=device,
        width=model.config.max_length,
    )
    check(bool(rows), "No new molecules passed the generator filters")
    # Seed structures travel with the checkpoint, so generation reads NO labels.
    seed_smiles = list(ckpt.get("seed_smiles", []))
    check(len(seed_smiles) == EXPECTED_DUAL_ACTIVE and
          len(set(seed_smiles)) == EXPECTED_DUAL_ACTIVE and
          set(seed_smiles).issubset(set(fit_smiles)) and
          sha_of_lines(seed_smiles) == report["seed_smiles_sha256"],
          "FIT dual-active seed fingerprint reference changed")
    nearest = augment_generation(rows, seed_smiles, expected_n=sampling.requested)
    vae.write_csv(paths["candidates"], rows)
    generation = {
        "status": ("M5_4_DUAL_ACTIVE_VAE_CANDIDATES_GENERATED_NOT_SCORED"
                   if len(rows) == sampling.requested else
                   "M5_4_DUAL_ACTIVE_VAE_PARTIAL_GENERATION_NOT_SCORED"),
        "policy": POLICY,
        "generation_method": "SMILES_VAE_dual_active_finetuned_prior",
        "sampling_config": asdict(sampling),
        "chemistry_filters": asdict(brics.GenerationConfig()),
        "source_dataset_sha256": rf.EXPECTED_DATASET,
        "similarity_manifest_sha256": rf.EXPECTED_MANIFEST,
        "screening_freeze_sha256": origin["screening_freeze_sha256"],
        "finetune_checkpoint_sha256": rf.sha256_file(args.checkpoint),
        "finetune_report_sha256": rf.sha256_file(args.train_report),
        "parent_checkpoint_sha256": parent_meta["parent_checkpoint_sha256"],
        "candidate_csv_sha256": rf.sha256_file(paths["candidates"]),
        "counts": counts,
        "nearest_dual_active_fit": nearest,
        "rdkit_version": rdBase.rdkitVersion,
        "potency_roles_read": [],
        "source_finetune_potency_roles_read": ["fit"],
        "non_fit_potency_read": False,
        "model_predictions_calculated": False,
        "novelty_reference_roles": ["fit", "calibration", "threshold",
                                    "validation", "test"],
        "warnings": [
            "All candidates are hypothetical; not experimentally validated.",
            "Generator is fine-tuned on dual-active FIT labels, which overlap with predictor training molecules.",
            "Exact novelty excludes 10,866 curated molecules, not all known chemistry.",
            "High seed similarity may reflect memorization; low similarity may be OOD for the predictor.",
            "M4 prediction, calibration, ranking and decision cutoff remain unchanged.",
        ],
    }
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(
        json.dumps(generation, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "status": generation["status"], "counts": counts,
        "nearest_dual_active_fit": nearest,
        "outputs": {k: str(v) for k, v in paths.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
