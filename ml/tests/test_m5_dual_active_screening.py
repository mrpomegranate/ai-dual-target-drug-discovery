"""Synthetic evidence for M5.5 provenance boundaries and frozen scoring."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from scripts import score_dual_active_vae as m5


def row(smiles: str, *, sim: str = "0.55", seed_sim: str = "0.43") -> dict:
    mol = Chem.MolFromSmiles(smiles)
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return {
        "candidate_id": "VAEFT1-" + hashlib.sha256(canon.encode()).hexdigest()[:24],
        "canonical_isomeric_smiles": canon,
        "generation_round": "3",
        "max_tanimoto_to_fit": sim,
        "max_tanimoto_to_dual_active_fit": seed_sim,
        "passes_exact_novelty": "1", "model_scored": "0",
        "generation_method": "SMILES_VAE_dual_active_finetuned_prior",
        "mw": "240", "clogp": "1.4", "tpsa": "55.0",
        "hbd": "1", "hba": "3", "rotatable": "2",
        "heavy_atoms": "16", "unassigned_stereocenters": "0",
    }


@pytest.fixture
def data(tmp_path: Path):
    paths = {}
    for key in ("screening", "parent_ckpt", "parent_report", "ft_ckpt", "ft_report", "cand"):
        paths[key] = tmp_path / key
        paths[key].write_bytes((key + " test bytes").encode())
    origin = {
        "dataset_sha256": m5.rf.EXPECTED_DATASET,
        "manifest_sha256": m5.rf.EXPECTED_MANIFEST,
        "fit_cv_sha256": m5.rf.EXPECTED_FOLDS,
        "screening_freeze_sha256": m5.rf.sha256_file(paths["screening"]),
    }
    parent = {
        "status": "M5_2_VAE_FIT_ONLY_TRAINED", "policy": m5.vae.POLICY,
        "potency_labels_parsed": False, "m4_predictor_modified": False,
        "architecture": {"epochs": 300}, "origin": origin,
        "training_stats": {"trained_structures": 5210},
        "vocab": ["<PAD>", "<BOS>", "<EOS>", "C"],
        "checkpoint_sha256": m5.rf.sha256_file(paths["parent_ckpt"]),
    }
    paths["parent_report"].write_text(json.dumps(parent), encoding="utf-8")
    parent_meta = {
        "parent_checkpoint_sha256": m5.rf.sha256_file(paths["parent_ckpt"]),
        "parent_report_sha256": m5.rf.sha256_file(paths["parent_report"]),
    }
    training = {
        "status": "M5_4_DUAL_ACTIVE_VAE_FINETUNED", "policy": m5.ft.POLICY,
        "seed_count": 400, "seed_ids_sha256": "idhash",
        "seed_smiles_sha256": "smileshash", "potency_roles_read": ["fit"],
        "non_fit_potency_read": False, "m4_predictor_modified": False,
        "model_predictions_calculated": False, "origin": origin, "parent": parent_meta,
        "checkpoint_sha256": m5.rf.sha256_file(paths["ft_ckpt"]),
        "base_architecture": parent["architecture"], "vocab": parent["vocab"],
        "finetune": {"epochs": 20, "seed": 715, "batch_size": 32,
                     "learning_rate": 0.0001, "beta": 0.1},
    }
    paths["ft_report"].write_text(json.dumps(training), encoding="utf-8")
    rows = [row("CCO"), row("CC(=O)O", seed_sim="0.82", sim="0.93")]
    with paths["cand"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    generation = {
        "status": "M5_4_DUAL_ACTIVE_VAE_CANDIDATES_GENERATED_NOT_SCORED",
        "policy": m5.ft.POLICY,
        "generation_method": "SMILES_VAE_dual_active_finetuned_prior",
        "source_dataset_sha256": m5.rf.EXPECTED_DATASET,
        "similarity_manifest_sha256": m5.rf.EXPECTED_MANIFEST,
        "screening_freeze_sha256": m5.rf.sha256_file(paths["screening"]),
        "finetune_checkpoint_sha256": m5.rf.sha256_file(paths["ft_ckpt"]),
        "finetune_report_sha256": m5.rf.sha256_file(paths["ft_report"]),
        "parent_checkpoint_sha256": m5.rf.sha256_file(paths["parent_ckpt"]),
        "candidate_csv_sha256": m5.rf.sha256_file(paths["cand"]),
        "potency_roles_read": [], "source_finetune_potency_roles_read": ["fit"],
        "non_fit_potency_read": False,
        "model_predictions_calculated": False,
        "novelty_reference_roles": m5.EXPECTED_ROLES,
        "sampling_config": {"seed": 714, "requested": 2, "attempts": 30000,
                            "batch_size": 256, "temperature": 0.8},
        "counts": {"accepted": 2},
        "nearest_dual_active_fit": {"count": 2,
            "high_similarity_to_seed_ge_0_8": 1},
    }
    return paths, training, generation, parent, rows


def check_provenance(data):
    paths, training, generation, parent, _ = data
    return m5.validate_finetune_provenance(
        generation, training, parent,
        candidates_path=paths["cand"],
        checkpoint_path=paths["ft_ckpt"], training_path=paths["ft_report"],
        parent_checkpoint_path=paths["parent_ckpt"],
        parent_report_path=paths["parent_report"],
        screening_freeze_path=paths["screening"],
    )


def test_expected_provenance(data):
    assert check_provenance(data) == 2


def test_300_epoch_allowed(data):
    data[1]["finetune"]["epochs"] = 300
    assert check_provenance(data) == 2


def test_bad_epoch_not_allowed(data):
    data[1]["finetune"]["epochs"] = 500
    with pytest.raises(ValueError, match="recipe"):
        check_provenance(data)


def test_cannot_read_reserved_label(data):
    data[1]["potency_roles_read"] = ["fit", "calibration"]
    with pytest.raises(ValueError, match="FIT"):
        check_provenance(data)


def test_cannot_read_label_in_generation(data):
    data[2]["potency_roles_read"] = ["fit"]
    with pytest.raises(ValueError, match="reserved labels"):
        check_provenance(data)


def test_parent_must_be_300_epoch_unconditional(data):
    data[3]["architecture"]["epochs"] = 100
    with pytest.raises(ValueError, match="300-epoch"):
        check_provenance(data)


def test_tampered_candidate_bytes_rejected(data):
    data[0]["cand"].write_bytes(data[0]["cand"].read_bytes() + b" ")
    with pytest.raises(ValueError, match="candidate bytes"):
        check_provenance(data)


def test_changed_checkpoint_rejected(data):
    data[0]["ft_ckpt"].write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="Fine-tuned model"):
        check_provenance(data)


def test_changed_parent_checkpoint_rejected(data):
    data[0]["parent_ckpt"].write_bytes(b"different")
    with pytest.raises(ValueError, match="Parent checkpoint"):
        check_provenance(data)


def test_generator_method_protected(data):
    data[2]["generation_method"] = "BRICS"
    with pytest.raises(ValueError, match="generation"):
        check_provenance(data)


def test_candidate_rows_valid(data):
    paths, _, generation, _, rows = data
    assert m5.validate_ft_candidates(paths["cand"], 2, generation["nearest_dual_active_fit"]) == rows


def rewrite(data, rows):
    paths = data[0]
    with paths["cand"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_candidate_without_correct_id_fails(data):
    rows = [dict(r) for r in data[4]]
    rows[0]["candidate_id"] = "VAE1-incorrect"
    rewrite(data, rows)
    with pytest.raises(ValueError, match="identity"):
        m5.validate_ft_candidates(data[0]["cand"], 2, data[2]["nearest_dual_active_fit"])


def test_candidate_with_labels_fails(data):
    rows = [{**r, "egfr_pic50": "7.2"} for r in data[4]]
    rewrite(data, rows)
    with pytest.raises(ValueError, match="target labels"):
        m5.validate_ft_candidates(data[0]["cand"], 2, data[2]["nearest_dual_active_fit"])


def test_candidate_with_fake_predictions_fails(data):
    rows = [{**r, "pat_symmetric_lower_bound_utility": "99"} for r in data[4]]
    rewrite(data, rows)
    with pytest.raises(ValueError, match="target labels or predictions"):
        m5.validate_ft_candidates(data[0]["cand"], 2, data[2]["nearest_dual_active_fit"])


def test_similarity_bound_fails(data):
    rows = [dict(r) for r in data[4]]
    rows[0]["max_tanimoto_to_dual_active_fit"] = "0.96"
    rewrite(data, rows)
    with pytest.raises(ValueError, match="Seed similarity"):
        m5.validate_ft_candidates(data[0]["cand"], 2, data[2]["nearest_dual_active_fit"])


def test_similarity_stratification():
    rows = [
        {"max_tanimoto_to_dual_active_fit": 0.21,
         "pat_flag_frozen_cutoff": 0, "pat_symmetric_lower_bound_utility": -1.0,
         "egfr_ensemble_pred": 6.0, "her2_ensemble_pred": 6.1},
        {"max_tanimoto_to_dual_active_fit": 0.92,
         "pat_flag_frozen_cutoff": 1, "pat_symmetric_lower_bound_utility": 0.3,
         "egfr_ensemble_pred": 7.2, "her2_ensemble_pred": 6.9},
    ]
    result = m5.similarity_strata(rows)
    assert result["seed_similarity_lt_0_4"]["n"] == 1
    assert result["seed_similarity_ge_0_8"]["pat_cutoff_flags"] == 1


def test_frozen_scoring_reused_without_labels():
    candidates = [row("CCO")]
    scored = m5.scorer.score_rows(
        candidates, np.array([[7.0, 6.4]]), np.array([[6.0, 6.2]]),
        np.array([[0.5, 0.4]]),
        {"egfr": {"lower_bound_normalized_quantile": 1.4216,
                  "two_sided_half_width": 1.4082},
         "her2": {"lower_bound_normalized_quantile": 1.3958,
                  "two_sided_half_width": 1.135}},
        cutoff=-1.3333364463775563,
    )
    m5.vae_scorer.add_predicted_ic50(scored)
    assert scored[0]["egfr_ensemble_pred"] == pytest.approx(6.9)
    assert scored[0]["her2_ensemble_pred"] == pytest.approx(6.38)
    assert scored[0]["egfr_estimated_ic50_nM"] == pytest.approx(10 ** (9 - 6.9))
    assert "egfr_pic50" not in scored[0]
