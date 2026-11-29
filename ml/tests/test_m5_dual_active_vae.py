"""Focused M5.4 synthetic chemistry and provenance tests; no real FIT labels."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from rdkit import Chem

from scripts import finetune_dual_active_vae as ft
from scripts import train_fit_smiles_vae as vae


def small_parent():
    cfg = vae.VAEConfig(seed=714, max_length=32, embedding_dim=12,
                        hidden_dim=16, latent_dim=6, batch_size=2,
                        epochs=300, beta_warmup_epochs=1)
    vocab = vae.vocabulary(["CCO", "CCN", "CCC", "CC(=O)O"])
    return vae.SmilesVAE(len(vocab), cfg), vocab


def test_default_finetune_configuration():
    cfg = ft.FineTuneConfig()
    assert (cfg.epochs, cfg.batch_size, cfg.learning_rate, cfg.beta) == (20, 32, .0001, .1)


@pytest.mark.parametrize("changes", [
    {"epochs": 0}, {"batch_size": 0}, {"seed": -1}, {"beta": 0},
    {"learning_rate": 0}, {"grad_clip": float("nan")},
])
def test_reject_invalid_config(changes):
    with pytest.raises(ValueError):
        ft.FineTuneConfig(**changes)


def test_hash_identifiers_deterministic():
    assert ft.sha_of_lines(["CCO", "CCN"]) == vae.sha_bytes(b"CCO\nCCN")
    assert ft.sha_of_lines(["CCO", "CCN"]) != ft.sha_of_lines(["CCN", "CCO"])


def test_finetune_changes_weights_and_reports_loss():
    model, vocab = small_parent()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    history = ft.fine_tune_model(
        model, vocab, ["CCO", "CCN", "CCC", "CC(=O)O"],
        ft.FineTuneConfig(epochs=2, batch_size=2), device=torch.device("cpu"),
    )
    assert len(history) == 2
    assert all(h["cross_entropy_per_molecule"] > 0 for h in history)
    assert all(h["kl_per_molecule"] >= 0 for h in history)
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_finetune_refuses_duplicates_and_missing_vocab_tokens():
    model, vocab = small_parent()
    with pytest.raises(ValueError, match="unique"):
        ft.fine_tune_model(model, vocab, ["CCO", "CCO"], ft.FineTuneConfig(epochs=1),
                           device=torch.device("cpu"))
    with pytest.raises(KeyError):
        ft.fine_tune_model(model, vocab, ["CCl"], ft.FineTuneConfig(epochs=1),
                           device=torch.device("cpu"))


def test_load_parent_requires_matching_original_report(tmp_path: Path, monkeypatch):
    cfg = asdict(small_parent()[0].config)
    cfg["max_length"] = 192
    origin = {"dataset_sha256": "frozen", "fit_smiles_sha256": "hash"}
    parent = tmp_path / "parent.json"
    report = {
        "status": "M5_2_VAE_FIT_ONLY_TRAINED", "policy": vae.POLICY,
        "potency_labels_parsed": False, "m4_predictor_modified": False,
        "origin": origin, "checkpoint_sha256": "checked",
        "training_stats": {"fit_structures": 5210, "trained_structures": 5210,
                           "excluded_long_smiles": 0, "smiles_training_sha256":
                           ft.sha_of_lines(["CCO"])},
        "architecture": cfg,
        "vocab": list(small_parent()[1]),
    }
    parent.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(ft.rf, "sha256_file", lambda path: "checked")
    assert ft.load_parent_report(parent, tmp_path / "ckpt.pt", origin,
                                 fit_smiles=["CCO"])["architecture"]["epochs"] == 300
    report["architecture"]["epochs"] = 40
    parent.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="300-epoch"):
        ft.load_parent_report(parent, tmp_path / "ckpt.pt", origin,
                              fit_smiles=["CCO"])


def test_parent_checkpoint_roundtrip(tmp_path: Path):
    model, vocab = small_parent()
    report = {"origin": {"dataset": "toy"}, "architecture": asdict(model.config),
              "vocab": list(vocab)}
    p = tmp_path / "parent.pt"
    torch.save({"policy": vae.POLICY, "status": "M5_2_VAE_FIT_ONLY_TRAINED",
                "origin": report["origin"], "architecture": report["architecture"],
                "vocab": vocab, "state_dict": model.state_dict()}, p)
    result, loaded_vocab = ft.load_parent_checkpoint(p, report)
    assert loaded_vocab == vocab
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, result.state_dict()[name])


def test_generate_augmentation_changes_provenance_and_provides_nearest_seed():
    rows = [{"canonical_isomeric_smiles": "CCCCCCCCCCO",
             "candidate_id": "VAE1-old", "generation_method": "SMILES_VAE_prior"}]
    stats = ft.augment_generation(rows, ["CCO", "CCN"], expected_n=2)
    assert rows[0]["candidate_id"].startswith("VAEFT1-")
    assert rows[0]["generation_method"] == "SMILES_VAE_dual_active_finetuned_prior"
    assert 0 <= rows[0]["max_tanimoto_to_dual_active_fit"] <= 1
    assert stats["count"] == 1
    assert stats["max"] <= 1


def test_augmented_candidates_detect_duplicates():
    rows = [{"canonical_isomeric_smiles": "CCO"},
            {"canonical_isomeric_smiles": "CCO"}]
    with pytest.raises(ValueError, match="Duplicate"):
        ft.augment_generation(rows, ["CCC"], expected_n=2)


def test_preflight_flags_and_separate_artifacts():
    args = ft.parser().parse_args(["--mode", "preflight"])
    assert args.mode == "preflight"
    assert "300ep" in str(args.parent_checkpoint)
    assert args.train_report != args.parent_report
    assert ft.paths_for(Path("reports/finetuned"))["candidates"].name == (
        "finetuned_candidates.csv"
    )


def test_test_chemistry_structures_parse():
    assert Chem.MolFromSmiles("CCO") is not None
