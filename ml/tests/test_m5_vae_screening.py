"""M5.3 VAE provenance, label-free screening and pIC50->IC50 conversion tests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from scripts import score_similarity_vae as m5


def fake_row(smi: str) -> dict:
    mol = Chem.MolFromSmiles(smi)
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return {
        "candidate_id": "VAE1-" + hashlib.sha256(smiles.encode()).hexdigest()[:24],
        "canonical_isomeric_smiles": smiles,
        "generation_round": "1", "max_tanimoto_to_fit": "0.25",
        "passes_exact_novelty": "1", "model_scored": "0",
        "generation_method": "SMILES_VAE_prior", "mw": "240",
        "clogp": "1.4", "tpsa": "55.0", "hbd": "1", "hba": "3",
        "rotatable": "2", "heavy_atoms": "16", "unassigned_stereocenters": "0",
    }


@pytest.fixture
def fixture(tmp_path: Path):
    screening = tmp_path / "M4_frozen.json"
    screening.write_text("M4 test bytes", encoding="utf-8")
    checkpoint = tmp_path / "vae.pt"
    checkpoint.write_bytes(b"TEST ONLY VAE CHECKPOINT")
    train_report = tmp_path / "train.json"
    training = {
        "status": "M5_2_VAE_FIT_ONLY_TRAINED", "policy": m5.vae.POLICY,
        "checkpoint_sha256": m5.rf.sha256_file(checkpoint),
        "potency_labels_parsed": False, "m4_predictor_modified": False,
        "origin": {
            "dataset_sha256": m5.rf.EXPECTED_DATASET,
            "manifest_sha256": m5.rf.EXPECTED_MANIFEST,
            "fit_cv_sha256": m5.rf.EXPECTED_FOLDS,
            "screening_freeze_sha256": m5.rf.sha256_file(screening),
        },
        "training_stats": {"trained_structures": 5210, "excluded_long_smiles": 0},
    }
    train_report.write_text(json.dumps(training), encoding="utf-8")
    rows = [fake_row("CCO"), fake_row("CC(=O)O")]
    candidate_path = tmp_path / "cand.csv"
    with candidate_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    generation = {
        "status": "M5_2_VAE_CANDIDATES_GENERATED_NOT_SCORED",
        "policy": m5.vae.POLICY, "generation_method": "SMILES_VAE_prior",
        "source_dataset_sha256": m5.rf.EXPECTED_DATASET,
        "similarity_manifest_sha256": m5.rf.EXPECTED_MANIFEST,
        "screening_freeze_sha256": m5.rf.sha256_file(screening),
        "candidate_csv_sha256": m5.rf.sha256_file(candidate_path),
        "vae_checkpoint_sha256": m5.rf.sha256_file(checkpoint),
        "vae_train_report_sha256": m5.rf.sha256_file(train_report),
        "potency_roles_read": [], "model_predictions_calculated": False,
        "novelty_reference_roles": m5.EXPECTED_ROLES,
        "sampling_config": {"requested": 2, "seed": 714, "temperature": 0.8},
        "counts": {"accepted": 2},
    }
    return {
        "report": generation, "training": training, "rows": rows,
        "candidates_path": candidate_path, "checkpoint_path": checkpoint,
        "training_path": train_report, "screening_freeze": screening,
    }


def validate(f):
    return m5.validate_vae_provenance(
        f["report"], f["training"], candidates_path=f["candidates_path"],
        checkpoint_path=f["checkpoint_path"], training_path=f["training_path"],
        screening_freeze=f["screening_freeze"],
    )


def rewrite(f, rows):
    with f["candidates_path"].open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    f["report"]["candidate_csv_sha256"] = m5.rf.sha256_file(f["candidates_path"])


def test_valid_provenance(fixture):
    assert validate(fixture) == 2
    assert m5.validate_vae_candidates(fixture["candidates_path"], 2) == fixture["rows"]


def test_candidate_hash_mutation_fails(fixture):
    fixture["candidates_path"].write_bytes(fixture["candidates_path"].read_bytes() + b"\r\n")
    with pytest.raises(ValueError, match="provenance hash"):
        validate(fixture)


def test_checkpoint_mutation_fails(fixture):
    fixture["checkpoint_path"].write_bytes(b"BAD CHECKPOINT")
    with pytest.raises(ValueError, match="checkpoint/training"):
        validate(fixture)


def test_training_report_hash_mutation_fails(fixture):
    fixture["training_path"].write_bytes(b"a different report")
    with pytest.raises(ValueError, match="checkpoint/training"):
        validate(fixture)


def test_training_uses_only_fit_structures(fixture):
    fixture["training"]["training_stats"]["trained_structures"] = 400
    with pytest.raises(ValueError, match="inventory"):
        validate(fixture)


def test_training_may_not_parse_potency(fixture):
    fixture["training"]["potency_labels_parsed"] = True
    with pytest.raises(ValueError, match="label-free"):
        validate(fixture)


def test_generation_may_not_read_potency(fixture):
    fixture["report"]["potency_roles_read"] = ["fit"]
    with pytest.raises(ValueError, match="roles"):
        validate(fixture)


def test_generated_may_not_already_be_scored(fixture):
    fixture["report"]["model_predictions_calculated"] = True
    with pytest.raises(ValueError, match="inference status"):
        validate(fixture)


def test_screening_freeze_mutation_fails(fixture):
    fixture["screening_freeze"].write_bytes(b"other M4")
    with pytest.raises(ValueError, match="frozen M4"):
        validate(fixture)


def test_partial_status_ok(fixture):
    fixture["report"]["status"] = "M5_2_VAE_PARTIAL_GENERATION_NOT_SCORED"
    fixture["report"]["sampling_config"]["requested"] = 10
    assert validate(fixture) == 2


def test_full_count_inconsistency_fails(fixture):
    fixture["report"]["sampling_config"]["requested"] = 10
    with pytest.raises(ValueError, match="full/partial"):
        validate(fixture)


def test_duplicate_candidate_fails(fixture):
    rows = [fixture["rows"][0], fixture["rows"][0]]
    rewrite(fixture, rows)
    with pytest.raises(ValueError, match="Duplicate"):
        m5.validate_vae_candidates(fixture["candidates_path"], 2)


def test_unexpected_generator_fails(fixture):
    fixture["report"]["generation_method"] = "BRICS"
    with pytest.raises(ValueError, match="generator"):
        validate(fixture)


def test_noncanonical_smiles_fails(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["canonical_isomeric_smiles"] = "OCC"
    rewrite(fixture, rows)
    with pytest.raises(ValueError, match="hash differs"):
        m5.validate_vae_candidates(fixture["candidates_path"], 2)


def test_potency_column_fails(fixture):
    rows = [{**r, "egfr_pic50": "6.8"} for r in fixture["rows"]]
    rewrite(fixture, rows)
    with pytest.raises(ValueError, match="experimental potency"):
        m5.validate_vae_candidates(fixture["candidates_path"], 2)


def test_unscored_flag_required(fixture):
    rows = [dict(r) for r in fixture["rows"]]
    rows[0]["model_scored"] = "1"
    rewrite(fixture, rows)
    with pytest.raises(ValueError, match="scored"):
        m5.validate_vae_candidates(fixture["candidates_path"], 2)


def test_ic50_conversion_and_both_targets():
    rows = [
        {"egfr_ensemble_pred": 7.0, "her2_ensemble_pred": 6.0},
        {"egfr_ensemble_pred": 6.1, "her2_ensemble_pred": 6.2},
    ]
    m5.add_predicted_ic50(rows)
    assert rows[0]["egfr_estimated_ic50_nM"] == pytest.approx(100.0)
    assert rows[0]["her2_estimated_ic50_nM"] == pytest.approx(1000.0)
    assert rows[0]["both_ensemble_predictions_pic50_over_6"] == 0
    assert rows[1]["both_ensemble_predictions_pic50_over_6"] == 1


def test_score_rows_unchanged_frozen_pat_utility():
    candidate = fake_row("CCO")
    scored = m5.m5score.score_rows(
        [candidate], np.array([[7.0, 6.4]]),
        np.array([[6.0, 6.2]]), np.array([[0.5, 0.4]]),
        {"egfr": {"lower_bound_normalized_quantile": 1.4216,
                  "two_sided_half_width": 1.4082},
         "her2": {"lower_bound_normalized_quantile": 1.3958,
                  "two_sided_half_width": 1.1350}},
        cutoff=-1.3333364463775563,
    )
    assert scored[0]["egfr_ensemble_pred"] == pytest.approx(6.9)
    assert scored[0]["her2_ensemble_pred"] == pytest.approx(6.38)
    assert scored[0]["pat_symmetric_lower_bound_utility"] == pytest.approx(
        min(6.9 - 1.4216 * 0.5, 6.38 - 1.3958 * 0.4) - 6.0
    )
    assert "egfr_pic50" not in scored[0] and "her2_pic50" not in scored[0]
    m5.add_predicted_ic50(scored)
    assert math.isfinite(scored[0]["her2_estimated_ic50_nM"])
