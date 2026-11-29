"""M5.2: label-free SMILES VAE baseline trained only on M4 frozen FIT structures.

No M4 model fitting/scoring, no activity label reads (even from FIT), and no
validation/test potency evaluation. The VAE learns a character-level molecular
language distribution; validity, novelty, activity and synthesis are NOT guaranteed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from scripts import generate_similarity_brics as brics
from scripts import run_similarity_rf_cv as m4rf

POLICY = "M5.2-fit-only-label-free-char-smiles-vae-prior-sampling-v1"
PAD, BOS, EOS = 0, 1, 2
SPECIAL = ("<PAD>", "<BOS>", "<EOS>")


@dataclass(frozen=True)
class VAEConfig:
    seed: int = 714
    max_length: int = 192  # Includes BOS and EOS. No truncation of SMILES.
    embedding_dim: int = 64
    hidden_dim: int = 128
    latent_dim: int = 32
    batch_size: int = 128
    epochs: int = 40
    learning_rate: float = 0.001
    beta_max: float = 0.1
    beta_warmup_epochs: int = 10
    grad_clip: float = 5.0

    def __post_init__(self) -> None:
        for field in ("max_length", "embedding_dim", "hidden_dim", "latent_dim",
                      "batch_size", "epochs", "beta_warmup_epochs"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.max_length < 8:
            raise ValueError("max_length must be at least 8")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.beta_max) or not 0 < self.beta_max <= 1:
            raise ValueError("beta_max must be in (0, 1]")
        if not math.isfinite(self.grad_clip) or self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")


@dataclass(frozen=True)
class SamplingConfig:
    seed: int = 714
    requested: int = 1000
    attempts: int = 30000
    batch_size: int = 256
    temperature: float = 0.8

    def __post_init__(self) -> None:
        for name in ("requested", "attempts", "batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive integer")
        if self.attempts < self.requested:
            raise ValueError("attempts must be >= requested")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be nonnegative integer")
        if not math.isfinite(self.temperature) or not 0 < self.temperature <= 2:
            raise ValueError("temperature must be in (0,2]")


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def smiles_inventory(dataset: Path, frozen: dict[str, dict]) -> tuple[list[str], set[str]]:
    """Read structure/mask/scaffold only. Never index or parse any potency field."""
    m4rf.require_sha(dataset, m4rf.EXPECTED_DATASET, "Frozen source dataset")
    fit: list[tuple[str, str]] = []
    all_known: set[str] = set()
    observed_ids: set[str] = set()
    with dataset.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        expected = {"m18c_structure_id", "canonical_isomeric_smiles",
                    "scaffold_group_id", "egfr_mask", "her2_mask"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError("Required structural source columns missing")
        for row in reader:
            sid = row["m18c_structure_id"]
            if not sid or sid in observed_ids or sid not in frozen:
                raise ValueError("Unexpected or duplicated curated molecule ID")
            observed_ids.add(sid)
            info = frozen[sid]
            if (row["scaffold_group_id"] != info["scaffold"]
                    or row["egfr_mask"] != str(info["egfr_mask"])
                    or row["her2_mask"] != str(info["her2_mask"])):
                raise ValueError("Frozen scaffold/mask differs from source")
            mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
            if mol is None:
                raise ValueError(f"Invalid curated molecular structure: {sid}")
            canonical = brics.canon(mol)
            all_known.add(canonical)
            if info["role"] == "fit":
                fit.append((sid, canonical))
            # Deliberately do not inspect egfr_pic50 or her2_pic50.
    if observed_ids != set(frozen) or len(observed_ids) != brics.EXPECTED_ALL:
        raise ValueError("Frozen source molecule inventory changed")
    if len(fit) != brics.EXPECTED_FIT:
        raise ValueError("Frozen FIT molecule count changed")
    if len(all_known) != brics.EXPECTED_ALL:
        raise ValueError("Duplicate standardized molecular structures")
    return [smiles for _, smiles in sorted(fit)], all_known


def vocabulary(smiles: list[str]) -> tuple[str, ...]:
    if not smiles or any(not isinstance(s, str) or not s or not s.isascii() for s in smiles):
        raise ValueError("Require nonempty ASCII molecular strings")
    return (*SPECIAL, *sorted(set("".join(smiles))))


def training_subset(smiles: list[str], limit: int) -> tuple[list[str], int]:
    eligible = [s for s in smiles if len(s) + 2 <= limit]
    excluded = len(smiles) - len(eligible)
    if not eligible or len(eligible) < 0.85 * len(smiles):
        raise ValueError("Too many FIT molecules exceed max_length; increase limit before training")
    return eligible, excluded


def tokenize(smiles: list[str], vocab: tuple[str, ...], width: int) -> tuple[torch.Tensor, torch.Tensor]:
    if tuple(vocab[:3]) != SPECIAL or len(set(vocab)) != len(vocab):
        raise ValueError("Vocabulary special symbols or uniqueness invalid")
    lookup = {token: i for i, token in enumerate(vocab)}
    matrix = np.full((len(smiles), width), PAD, dtype=np.int64)
    lengths = np.empty(len(smiles), dtype=np.int64)
    for i, s in enumerate(smiles):
        if len(s) + 2 > width:
            raise ValueError("Tokenizer refuses to truncate molecular SMILES")
        tokens = [BOS, *(lookup[c] for c in s), EOS]
        matrix[i, :len(tokens)] = tokens
        lengths[i] = len(tokens)
    return torch.from_numpy(matrix), torch.from_numpy(lengths)


class SmilesVAE(nn.Module):
    def __init__(self, vocab_size: int, config: VAEConfig) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=PAD)
        self.encoder = nn.GRU(config.embedding_dim, config.hidden_dim,
                              batch_first=True, bidirectional=True)
        self.mu = nn.Linear(2 * config.hidden_dim, config.latent_dim)
        self.logvar = nn.Linear(2 * config.hidden_dim, config.latent_dim)
        self.decoder_init = nn.Linear(config.latent_dim, config.hidden_dim)
        self.decoder = nn.GRU(config.embedding_dim + config.latent_dim,
                              config.hidden_dim, batch_first=True)
        self.head = nn.Linear(config.hidden_dim, vocab_size)

    def encode(self, tokens: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.detach().cpu(), batch_first=True, enforce_sorted=False,
        )
        _, h = self.encoder(packed)
        encoded = torch.cat([h[-2], h[-1]], dim=-1)
        return self.mu(encoded), self.logvar(encoded)

    def decode_teacher(self, source_tokens: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(source_tokens)
        repeated = z.unsqueeze(1).expand(-1, source_tokens.shape[1], -1)
        initial = torch.tanh(self.decoder_init(z)).unsqueeze(0)
        output, _ = self.decoder(torch.cat([embedded, repeated], dim=-1), initial)
        return self.head(output)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(tokens, lengths)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode_teacher(tokens[:, :-1], z), mu, logvar

    @torch.inference_mode()
    def sample(self, *, n: int, width: int, temperature: float,
               device: torch.device, generator: torch.Generator | None = None
               ) -> list[list[int]]:
        if n < 1 or width < 4:
            raise ValueError("Invalid sample size or width")
        # CPU RNG for reproducible sampling across device types; GPU operations
        # may still have platform-dependent minor numerical differences.
        z = torch.randn((n, self.config.latent_dim), generator=generator).to(device)
        hidden = torch.tanh(self.decoder_init(z)).unsqueeze(0)
        token = torch.full((n,), BOS, dtype=torch.long, device=device)
        sequences: list[list[int]] = [[] for _ in range(n)]
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for _ in range(width - 1):
            inp = torch.cat([self.embedding(token), z], dim=-1).unsqueeze(1)
            output, hidden = self.decoder(inp, hidden)
            logits = self.head(output[:, 0, :]) / temperature
            logits[:, PAD] = -1e9
            logits[:, BOS] = -1e9
            probs = torch.softmax(logits, dim=-1)
            # Move probabilities to CPU, then use a local RNG to draw tokens.
            sample = torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(1)
            next_token = sample.to(device)
            active = (~done).cpu().tolist()
            for i, (was_active, idx) in enumerate(zip(active, sample.tolist(), strict=True)):
                if was_active:
                    sequences[i].append(idx)
            done |= next_token == EOS
            token = torch.where(done, torch.full_like(next_token, EOS), next_token)
            if bool(done.all().item()):
                break
        return sequences


def vae_batch_loss(logits: torch.Tensor, truth: torch.Tensor, mu: torch.Tensor,
                   logvar: torch.Tensor, beta: float
                   ) -> tuple[torch.Tensor, float, float]:
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), truth.reshape(-1),
                         ignore_index=PAD, reduction="sum") / truth.shape[0]
    kl = (-0.5 * (1 + logvar - mu.square() - torch.exp(logvar)).sum(dim=-1)).mean()
    loss = ce + beta * kl
    return loss, float(ce.detach()), float(kl.detach())


def train_vae(smiles: list[str], config: VAEConfig, *, device: torch.device
              ) -> tuple[SmilesVAE, tuple[str, ...], list[dict], dict]:
    selected, excluded = training_subset(smiles, config.max_length)
    vocab = vocabulary(selected)
    tokens, lengths = tokenize(selected, vocab, config.max_length)
    train_rng = torch.Generator().manual_seed(config.seed)
    dataloader = DataLoader(TensorDataset(tokens, lengths), batch_size=config.batch_size,
                            shuffle=True, generator=train_rng, num_workers=0)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model = SmilesVAE(len(vocab), config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    history: list[dict] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_accum, ce_accum, kl_accum, seen = 0.0, 0.0, 0.0, 0
        beta = config.beta_max * min(1.0, epoch / config.beta_warmup_epochs)
        for batch, batch_len in dataloader:
            batch, batch_len = batch.to(device), batch_len.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model(batch, batch_len)
            loss, ce, kl = vae_batch_loss(logits, batch[:, 1:], mu, logvar, beta)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite SMILES VAE training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            optimizer.step()
            size = len(batch)
            loss_accum += float(loss.detach()) * size
            ce_accum += ce * size
            kl_accum += kl * size
            seen += size
        row = {"epoch": epoch, "beta": beta,
               "loss_per_molecule": loss_accum / seen,
               "cross_entropy_per_molecule": ce_accum / seen,
               "kl_per_molecule": kl_accum / seen}
        history.append(row)
        print(f"M5.2 VAE epoch {epoch}/{config.epochs} "
              f"loss={row['loss_per_molecule']:.3f} beta={beta:.3f}", flush=True)
    return model.eval(), vocab, history, {
        "fit_structures": len(smiles), "trained_structures": len(selected),
        "excluded_long_smiles": excluded,
        "length_max_fit": max(map(len, smiles)),
        "length_max_trained": max(map(len, selected)),
        "smiles_training_sha256": sha_bytes("\n".join(selected).encode()),
    }


def decode_sample(token_ids: list[int], vocab: tuple[str, ...]) -> str | None:
    if not token_ids or token_ids[-1] != EOS:
        return None  # Incomplete decoder output is not treated as a molecule.
    if any(i < 3 or i >= len(vocab) for i in token_ids[:-1]):
        return None
    return "".join(vocab[i] for i in token_ids[:-1])


def generate_library(model: SmilesVAE, vocab: tuple[str, ...], all_known: set[str],
                     fit_smiles: list[str], config: SamplingConfig,
                     chemistry_config: brics.GenerationConfig, *, device: torch.device,
                     width: int) -> tuple[list[dict], dict]:
    """Sample prior only; apply M5.0's identical chemistry/novelty constraints."""
    maker = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True,
    )
    fit_fps = [maker.GetFingerprint(Chem.MolFromSmiles(s)) for s in fit_smiles]
    seen: set[str] = set()
    rows: list[dict] = []
    counts: Counter[str] = Counter()
    rng = torch.Generator().manual_seed(config.seed)
    RDLogger.DisableLog("rdApp.error")
    try:
        while counts["attempts"] < config.attempts and len(rows) < config.requested:
            n = min(config.batch_size, config.attempts - counts["attempts"])
            token_lists = model.sample(n=n, width=width,
                                       temperature=config.temperature,
                                       device=device, generator=rng)
            batch_num = counts["attempts"] // config.batch_size
            for ids in token_lists:
                counts["attempts"] += 1
                smiles = decode_sample(ids, vocab)
                if smiles is None:
                    counts["incomplete_or_invalid_tokens"] += 1
                    continue
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    counts["invalid_rdkit"] += 1
                    continue
                try:
                    canon = brics.canon(mol)
                except (ValueError, RuntimeError):
                    counts["invalid_rdkit"] += 1
                    continue
                if canon in all_known:
                    counts["known_curated"] += 1
                    continue
                if canon in seen:
                    counts["duplicate_generated"] += 1
                    continue
                props = brics.quality(mol, chemistry_config)
                if props is None:
                    counts["failed_property_filter"] += 1
                    continue
                fp = maker.GetFingerprint(Chem.MolFromSmiles(canon))
                nearest = max(DataStructs.BulkTanimotoSimilarity(fp, fit_fps))
                rows.append({
                    "candidate_id": "VAE1-" + hashlib.sha256(canon.encode()).hexdigest()[:24],
                    "canonical_isomeric_smiles": canon,
                    "generation_round": batch_num,
                    "max_tanimoto_to_fit": round(float(nearest), 6),
                    "passes_exact_novelty": 1,
                    "model_scored": 0,
                    "generation_method": "SMILES_VAE_prior",
                    **props,
                })
                seen.add(canon)
                if len(rows) >= config.requested:
                    break
    finally:
        RDLogger.EnableLog("rdApp.error")
    counts["accepted"] = len(rows)
    return rows, dict(counts)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No generated molecules survived filtering")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("reports/milestones")
    parser.add_argument("--mode", choices=("preflight", "train", "generate"),
                        default="preflight")
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/interim/M2_1_scaffold_split_molecules.csv"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/interim/M4_0_similarity_080_candidate_manifest.csv"))
    parser.add_argument("--fit-cv", type=Path,
                        default=base / "M4_1_similarity_080_integrity_fit_cv_folds.csv")
    parser.add_argument("--freeze", type=Path,
                        default=base / "M4_3_similarity_080_FROZEN.json")
    parser.add_argument("--screening-freeze", type=Path,
                        default=base / "M4_11_similarity_080_SCREENING_FROZEN.json")
    parser.add_argument("--train-report", type=Path,
                        default=base / "M5_2_similarity_080_SMILES_VAE_training.json")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("artifacts/models/M5_2_similarity_080_SMILES_VAE_fit_only.pt"))
    parser.add_argument("--out-prefix", type=Path,
                        default=base / "M5_2_similarity_080_SMILES_VAE_candidates")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=714)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--requested", type=int, default=1000)
    parser.add_argument("--attempts", type=int, default=30000)
    parser.add_argument("--sample-batch-size", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata = brics.validate_receipts(args.screening_freeze, args.dataset,
                                       args.manifest, args.fit_cv, args.freeze)
    training_smiles, known = smiles_inventory(args.dataset, metadata)
    config = VAEConfig(seed=args.seed, epochs=args.epochs,
                       max_length=args.max_length, batch_size=args.batch_size)
    selected, excluded = training_subset(training_smiles, config.max_length)
    origin = {
        "dataset_sha256": m4rf.EXPECTED_DATASET,
        "manifest_sha256": m4rf.EXPECTED_MANIFEST,
        "fit_cv_sha256": m4rf.EXPECTED_FOLDS,
        "screening_freeze_sha256": m4rf.sha256_file(args.screening_freeze),
        "fit_smiles_sha256": sha_bytes("\n".join(training_smiles).encode()),
        "train_smiles_sha256": sha_bytes("\n".join(selected).encode()),
    }
    if args.mode == "preflight":
        print(json.dumps({
            "status": "M5_2_VAE_PREFLIGHT_PASSED", "fit_structures": len(training_smiles),
            "eligible_within_max_length": len(selected), "excluded_long_smiles": excluded,
            "known_curated_smiles": len(known), "policy": POLICY,
            "potency_labels_parsed": False, "model_predictions_calculated": False,
        }, indent=2, sort_keys=True))
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu")
    device = torch.device(args.device)

    if args.mode == "train":
        if args.checkpoint.exists() or args.train_report.exists():
            raise FileExistsError("Refusing to overwrite M5.2 training checkpoint/report")
        model, vocab, history, training_stats = train_vae(training_smiles, config,
                                                           device=device)
        payload = {
            "policy": POLICY, "status": "M5_2_VAE_FIT_ONLY_TRAINED",
            "architecture": asdict(config), "vocab": vocab,
            "origin": origin, "training_stats": training_stats,
            "state_dict": {k: v.detach().cpu().clone()
                           for k, v in model.state_dict().items()},
        }
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, args.checkpoint)
        report = {
            "status": "M5_2_VAE_FIT_ONLY_TRAINED", "policy": POLICY,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": m4rf.sha256_file(args.checkpoint),
            "origin": origin, "architecture": asdict(config),
            "vocab": list(vocab), "training_stats": training_stats,
            "epochs": history, "potency_labels_parsed": False,
            "m4_predictor_modified": False,
            "warnings": [
                "Character SMILES VAE can emit chemically invalid or unsynthesizable structures.",
                "Training uses only M4 FIT structures; no potency labels are parsed.",
                "Training loss does not establish generation quality or biological activity.",
            ],
        }
        args.train_report.parent.mkdir(parents=True, exist_ok=True)
        args.train_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
        print(json.dumps({"status": report["status"],
                          "checkpoint": str(args.checkpoint),
                          "checkpoint_sha256": report["checkpoint_sha256"],
                          "training_stats": training_stats,
                          "final_epoch": history[-1]}, indent=2, sort_keys=True))
        return 0

    # Generation: verify unchanged provenance and train artifact; never retrain.
    report = json.loads(args.train_report.read_text(encoding="utf-8"))
    if (report.get("status") != "M5_2_VAE_FIT_ONLY_TRAINED"
            or report.get("policy") != POLICY
            or report.get("origin") != origin
            or report.get("checkpoint_sha256") != m4rf.sha256_file(args.checkpoint)
            or report.get("potency_labels_parsed") is not False):
        raise ValueError("VAE training report/checkpoint provenance mismatch")
    paths = {"json": args.out_prefix.with_suffix(".json"),
             "candidates": args.out_prefix.with_name(args.out_prefix.name + "_candidates.csv")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Refusing to overwrite existing VAE candidate outputs")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (ckpt.get("origin") != origin or ckpt.get("policy") != POLICY
            or ckpt.get("status") != report["status"]
            or ckpt.get("architecture") != report["architecture"]
            or list(ckpt.get("vocab", [])) != report["vocab"]):
        raise ValueError("VAE checkpoint metadata does not match report")
    trained_cfg = VAEConfig(**ckpt["architecture"])
    # Sampling settings can change without altering the trained model, but
    # should be frozen/prespecified before looking at screening results.
    sampling = SamplingConfig(seed=args.seed, requested=args.requested,
                              attempts=args.attempts, batch_size=args.sample_batch_size,
                              temperature=args.temperature)
    model = SmilesVAE(len(ckpt["vocab"]), trained_cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    molecule_rows, stats = generate_library(
        model, tuple(ckpt["vocab"]), known, training_smiles, sampling,
        brics.GenerationConfig(), device=device, width=trained_cfg.max_length,
    )
    if not molecule_rows:
        raise ValueError("No VAE molecules passed chemistry filters; no outputs written")
    write_csv(paths["candidates"], molecule_rows)
    generation_report = {
        "status": ("M5_2_VAE_CANDIDATES_GENERATED_NOT_SCORED"
                   if len(molecule_rows) == sampling.requested
                   else "M5_2_VAE_PARTIAL_GENERATION_NOT_SCORED"),
        "policy": POLICY, "generation_method": "SMILES_VAE_prior",
        "sampling_config": asdict(sampling),
        "chemistry_filters": asdict(brics.GenerationConfig()),
        "source_dataset_sha256": m4rf.EXPECTED_DATASET,
        "similarity_manifest_sha256": m4rf.EXPECTED_MANIFEST,
        "screening_freeze_sha256": origin["screening_freeze_sha256"],
        "vae_checkpoint_sha256": m4rf.sha256_file(args.checkpoint),
        "vae_train_report_sha256": m4rf.sha256_file(args.train_report),
        "candidate_csv_sha256": m4rf.sha256_file(paths["candidates"]),
        "candidate_csv": str(paths["candidates"]),
        "counts": stats,
        "rdkit_version": rdBase.rdkitVersion,
        "potency_roles_read": [],
        "novelty_reference_roles": ["fit", "calibration", "threshold", "validation", "test"],
        "model_predictions_calculated": False,
        "warnings": [
            "Pure prior sampling from a character SMILES VAE may have low validity/novelty.",
            "Exact novelty is only against 10,866 curated structures.",
            "The same M5.0 descriptor filters are used, not toxicity/synthesis criteria.",
            "No target potency, calibration or model predictions used during VAE training/generation.",
            "A separate M5.3 scorer must validate VAE candidates before applying M4 models.",
        ],
    }
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(generation_report, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    print(json.dumps({"status": generation_report["status"],
                      "counts": stats, "outputs": {k: str(v) for k, v in paths.items()},
                      "checkpoint_sha256": generation_report["vae_checkpoint_sha256"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
