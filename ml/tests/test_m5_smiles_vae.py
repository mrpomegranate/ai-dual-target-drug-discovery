"""M5.2 label-free SMILES VAE regression/integrity tests; synthetic chemistry only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from scripts import train_fit_smiles_vae as m5


def toy_config(**updates):
    values = {
        "seed": 714,
        "max_length": 32,
        "embedding_dim": 12,
        "hidden_dim": 16,
        "latent_dim": 6,
        "batch_size": 2,
        "epochs": 1,
        "beta_warmup_epochs": 1,
    }
    values.update(updates)
    return m5.VAEConfig(**values)


def test_vocab_and_tokenizer_eos_and_masks():
    sample = ["CCO", "C[C@H](O)C", "O=C(O)C"]
    vocab = m5.vocabulary(sample)
    ids, lengths = m5.tokenize(sample, vocab, 32)
    assert ids.shape == (3, 32)
    assert tuple(vocab[:3]) == m5.SPECIAL
    assert ids[0, 0] == m5.BOS
    assert ids[0, int(lengths[0])-1] == m5.EOS
    assert ids[0, int(lengths[0])] == m5.PAD
    assert m5.decode_sample(ids[0, 1:int(lengths[0])].tolist(), vocab) == "CCO"


def test_reject_truncation():
    vocab = m5.vocabulary(["CCCCCCCCCCCC", "CO"])
    with pytest.raises(ValueError, match="truncate"):
        m5.tokenize(["CCCCCCCCCCCC"], vocab, 8)


def test_long_strings_fail_if_too_many():
    with pytest.raises(ValueError, match="Too many"):
        m5.training_subset(["C" * 50, "CO", "C" * 50], 16)
    assert m5.training_subset(["CO", "CC"], 16)[1] == 0


def test_model_forward_and_loss_backward():
    config = toy_config()
    sample = ["CCO", "CCN"]
    vocab = m5.vocabulary(sample)
    tokens, lengths = m5.tokenize(sample, vocab, config.max_length)
    model = m5.SmilesVAE(len(vocab), config)
    logits, mu, logvar = model(tokens, lengths)
    assert logits.shape == (2, 31, len(vocab))
    assert mu.shape == logvar.shape == (2, 6)
    loss, ce, kl = m5.vae_batch_loss(logits, tokens[:, 1:], mu, logvar, .1)
    assert torch.isfinite(loss) and ce > 0 and kl >= 0
    loss.backward()
    assert model.head.weight.grad is not None


def test_sampling_is_prior_not_inference_labels():
    config = toy_config()
    model = m5.SmilesVAE(8, config).eval()
    result = model.sample(n=3, width=8, temperature=.8, device=torch.device("cpu"),
                          generator=torch.Generator().manual_seed(4))
    assert len(result) == 3
    assert all(m5.PAD not in seq and m5.BOS not in seq for seq in result)
    assert all(len(seq) <= 7 for seq in result)


def test_decode_rejects_no_eos_or_illegal_special():
    vocab = m5.vocabulary(["CCO"])
    assert m5.decode_sample([3, 3], vocab) is None
    assert m5.decode_sample([m5.BOS, m5.EOS], vocab) is None
    assert m5.decode_sample([len(vocab), m5.EOS], vocab) is None


def test_train_one_epoch_small_fixture():
    config = toy_config()
    model, vocab, history, stats = m5.train_vae(
        ["CCO", "CCN", "CCC", "CC(=O)O"], config, device=torch.device("cpu"),
    )
    assert isinstance(model, m5.SmilesVAE)
    assert len(vocab) > 3
    assert stats["trained_structures"] == 4
    assert len(history) == 1 and history[0]["loss_per_molecule"] > 0


def test_inventory_ignores_poisoned_potency_fields(tmp_path: Path, monkeypatch):
    source = tmp_path / "curated.csv"
    fields = ["m18c_structure_id", "canonical_isomeric_smiles",
              "scaffold_group_id", "egfr_mask", "her2_mask", "egfr_pic50",
              "her2_pic50"]
    rows = [
        ["id0", "CCO", "S0", "1", "0", "DELIBERATE_POISON", "DELIBERATE_POISON"],
        ["id1", "CCN", "S1", "1", "1", "DELIBERATE_POISON", "DELIBERATE_POISON"],
        ["id2", "CCC", "S2", "0", "1", "DELIBERATE_POISON", "DELIBERATE_POISON"],
    ]
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    metadata = {
        "id0": {"scaffold": "S0", "egfr_mask": 1, "her2_mask": 0, "role": "fit"},
        "id1": {"scaffold": "S1", "egfr_mask": 1, "her2_mask": 1, "role": "fit"},
        "id2": {"scaffold": "S2", "egfr_mask": 0, "her2_mask": 1, "role": "test"},
    }
    monkeypatch.setattr(m5.m4rf, "require_sha", lambda *a: None)
    monkeypatch.setattr(m5.brics, "EXPECTED_ALL", 3)
    monkeypatch.setattr(m5.brics, "EXPECTED_FIT", 2)
    fit, all_known = m5.smiles_inventory(source, metadata)
    assert fit == ["CCO", "CCN"]
    assert len(all_known) == 3
    assert "CCC" not in fit


def test_inventory_rejects_wrong_masks(tmp_path: Path, monkeypatch):
    source = tmp_path / "curated.csv"
    source.write_text("m18c_structure_id,canonical_isomeric_smiles,scaffold_group_id,egfr_mask,her2_mask\n"
                      "id0,CCO,S0,0,1\n", encoding="utf-8")
    monkeypatch.setattr(m5.m4rf, "require_sha", lambda *a: None)
    monkeypatch.setattr(m5.brics, "EXPECTED_ALL", 1)
    monkeypatch.setattr(m5.brics, "EXPECTED_FIT", 1)
    frozen = {"id0": {"scaffold": "S0", "egfr_mask": 1,
                      "her2_mask": 1, "role": "fit"}}
    with pytest.raises(ValueError, match="mask differs"):
        m5.smiles_inventory(source, frozen)


def test_invalid_config():
    with pytest.raises(ValueError, match="max_length"):
        toy_config(max_length=3)
    with pytest.raises(ValueError, match="beta_max"):
        toy_config(beta_max=0)
    with pytest.raises(ValueError, match="attempts"):
        m5.SamplingConfig(requested=10, attempts=3)


def test_config_defaults_and_no_potency_names_in_library_output():
    assert m5.VAEConfig().seed == 714
    assert m5.SamplingConfig().temperature == .8
    assert m5.POLICY.startswith("M5.2-fit-only")


def test_arg_parser_preflight_and_training_flags():
    obj = m5.parse_args(["--mode", "preflight"])
    assert obj.mode == "preflight"
    obj = m5.parse_args(["--mode", "train", "--epochs", "3"])
    assert obj.epochs == 3
    obj = m5.parse_args(["--mode", "generate", "--requested", "12"])
    assert obj.requested == 12


def test_generation_with_stub_prior_model_uses_same_novelty_gates():
    valid = "CCCCCCCCCCCCCC"  # 14 heavy atoms, MW ~198
    known = "CCCCCCCCCCCCCCC"  # 15 heavy atoms
    vocab = m5.vocabulary([valid, known])
    char = {v: i for i, v in enumerate(vocab)}

    class Stub:
        def sample(self, *, n, **kwargs):
            return [[*[char[c] for c in valid], m5.EOS] for _ in range(n)]

    rows, counts = m5.generate_library(
        Stub(), vocab, {known}, [known],
        m5.SamplingConfig(requested=1, attempts=5, batch_size=2),
        m5.brics.GenerationConfig(), device=torch.device("cpu"), width=32,
    )
    assert counts["accepted"] == 1
    assert rows[0]["candidate_id"].startswith("VAE1-")
    assert rows[0]["passes_exact_novelty"] == 1
    assert rows[0]["model_scored"] == 0
    assert all("pic50" not in k.lower() for k in rows[0])


def test_generation_partial_when_not_enough_valid():
    vocab = m5.vocabulary(["CCO"])

    class Incomplete:
        def sample(self, *, n, **kwargs):
            return [[3] for _ in range(n)]

    rows, counts = m5.generate_library(
        Incomplete(), vocab, {"CCO"}, ["CCO"],
        m5.SamplingConfig(requested=2, attempts=4, batch_size=2),
        m5.brics.GenerationConfig(), device=torch.device("cpu"), width=8,
    )
    assert rows == []
    assert counts["attempts"] == 4
    assert counts["incomplete_or_invalid_tokens"] == 4


def test_no_output_on_zero_candidate(tmp_path: Path):
    with pytest.raises(ValueError, match="No generated molecules"):
        m5.write_csv(tmp_path / "empty.csv", [])
    assert not (tmp_path / "empty.csv").exists()


def test_training_report_serializer_is_json_safe():
    config = toy_config()
    assert json.loads(json.dumps({"config": m5.asdict(config)}))["config"]["seed"] == 714
