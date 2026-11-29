"""Isolated no-label tests for M5.6 generator evidence comparison."""

from __future__ import annotations

import csv
import hashlib
from copy import deepcopy

import pytest

from scripts import compare_m5_generators as m5


def fake_row(smiles="CCO", *, fit_sim="0.5", utility="-1.0", flag="1"):
    return {
        "candidate_id": "VAEFT1-" + hashlib.sha256(smiles.encode()).hexdigest()[:24],
        "canonical_isomeric_smiles": smiles,
        "egfr_ensemble_pred": "6.7", "her2_ensemble_pred": "6.3",
        "pat_symmetric_lower_bound_utility": utility,
        "pat_flag_frozen_cutoff": flag,
        "max_tanimoto_to_fit": fit_sim,
        "max_tanimoto_to_dual_active_fit": "0.42",
        "chemical_review_flags": "", "stereochemistry_review_needed": "0",
        "predicted_activity_is_experimental": "0", "passes_exact_novelty": "1",
        "model_scored": "1",
    }


def fake_report():
    return {
        "status": "M5_5_DUAL_ACTIVE_VAE_INFERENCE_ONLY_SCREEN_COMPLETE",
        "model": "M4.11_RF90_GINE10_unchanged",
        "any_experimental_potency_parsed": False,
        "non_fit_potency_parsed": False,
        "any_model_training_recalibration_or_threshold_selection": False,
        "provenance": {
            "dataset_sha256": m5.DATASET_HASH, "manifest_sha256": m5.MANIFEST_HASH,
            "fit_cv_sha256": m5.FOLD_HASH,
            "m4_screening_freeze_sha256": m5.SCREEN_HASH,
            "model_sha256": m5.MODEL_HASHES,
        },
        "frozen_pat_utility_cutoff": m5.CUTOFF,
        "ensemble_weights": {"rf": 0.9, "gine": 0.1},
        "candidate_count": 1,
        "summary": {"scored": 1, "flagged_at_frozen_cutoff": 1},
    }


def write_file(tmp_path, rows):
    p = tmp_path / "rows.csv"
    with p.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return p


def test_validate_report_success():
    m5.validate_report(fake_report(), name="dual20",
                       expected_status="M5_5_DUAL_ACTIVE_VAE_INFERENCE_ONLY_SCREEN_COMPLETE",
                       expected_screening_hash=m5.SCREEN_HASH)


def test_validate_report_modified_model_hash_rejected():
    report = fake_report()
    report["provenance"]["model_sha256"] = {**m5.MODEL_HASHES, "gine": "bad"}
    with pytest.raises(ValueError, match="checkpoint"):
        m5.validate_report(report, name="dual20", expected_status=report["status"],
                           expected_screening_hash=m5.SCREEN_HASH)


def test_validate_report_labels_rejected():
    report = fake_report()
    report["any_experimental_potency_parsed"] = True
    with pytest.raises(ValueError, match="guardrails"):
        m5.validate_report(report, name="dual20", expected_status=report["status"],
                           expected_screening_hash=m5.SCREEN_HASH)


def test_validate_report_cutoff_rejected():
    report = fake_report()
    report["frozen_pat_utility_cutoff"] = 0
    with pytest.raises(ValueError, match="cutoff"):
        m5.validate_report(report, name="dual20", expected_status=report["status"],
                           expected_screening_hash=m5.SCREEN_HASH)


def test_load_scored_success(tmp_path):
    row = fake_row()
    p = write_file(tmp_path, [row])
    report = fake_report()
    report["scored_csv_sha256"] = m5.sha256(p)
    assert len(m5.load_scored(p, report=report, name="dual20", prefix="VAEFT1-")) == 1


def test_load_scored_rejects_changed_csv(tmp_path):
    p = write_file(tmp_path, [fake_row()])
    report = fake_report()
    report["scored_csv_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA"):
        m5.load_scored(p, report=report, name="dual20", prefix="VAEFT1-")


def test_load_scored_rejects_labels(tmp_path):
    row = fake_row()
    row["egfr_pic50"] = "7.0"
    p = write_file(tmp_path, [row])
    report = fake_report()
    report["scored_csv_sha256"] = m5.sha256(p)
    with pytest.raises(ValueError, match="experimental"):
        m5.load_scored(p, report=report, name="dual20", prefix="VAEFT1-")


def test_load_scored_rejects_modified_flag(tmp_path):
    row = fake_row(flag="0")
    p = write_file(tmp_path, [row])
    report = fake_report()
    report["scored_csv_sha256"] = m5.sha256(p)
    with pytest.raises(ValueError, match="cutoff"):
        m5.load_scored(p, report=report, name="dual20", prefix="VAEFT1-")


def test_summary():
    out = m5.compare_summary([fake_row()], "dual20")
    assert out["pat_flagged"] == 1
    assert out["both_pic50_above_6"] == 1
    assert out["fit_similarity_low"] == 1
    assert out["median_egfr_pic50"] == 6.7


def test_standardized_preserves_reference_composition():
    labels = ["seed_similarity_lt_0_4", "seed_similarity_0_4_to_lt_0_6",
              "seed_similarity_0_6_to_lt_0_8", "seed_similarity_ge_0_8"]
    ref_n = [485, 344, 164, 7]
    ref_f = [99, 311, 162, 7]
    cmp_n = [263, 400, 299, 38]
    cmp_f = [58, 358, 288, 37]
    ref = {"summary": {"seed_similarity_strata": dict(zip(labels,
        [{"n": n, "pat_cutoff_flags": f} for n, f in zip(ref_n, ref_f)]))}}
    cmp = {"summary": {"seed_similarity_strata": dict(zip(labels,
        [{"n": n, "pat_cutoff_flags": f} for n, f in zip(cmp_n, cmp_f)]))}}
    result = m5.standardize_flags(ref, cmp)
    assert result["observed_reference_passes"] == 579
    assert result["observed_comparison_passes"] == 741
    assert result["comparison_passes_at_reference_similarity_mix"] == pytest.approx(579.62051956)


def test_eligibility_rejects_alerts_stereo_and_near_fit():
    assert m5.eligibility(fake_row())
    a = fake_row()
    a["chemical_review_flags"] = "nitro"
    assert not m5.eligibility(a)
    b = fake_row()
    b["stereochemistry_review_needed"] = "1"
    assert not m5.eligibility(b)
    c = fake_row(fit_sim="0.9")
    assert not m5.eligibility(c)


def test_select_provisional_obeys_quota_and_global_duplicate():
    molecules = ["CCO", "CCN", "CCC", "CCCl"]
    libraries = {name: [fake_row(molecules[i])] for i, name in enumerate(m5.LIBRARIES)}
    selected, audit = m5.select_provisional(libraries, per_library=1,
                                             max_pair_tanimoto=0.99)
    assert len(selected) == 4
    assert {r["library"] for r in selected} == set(m5.LIBRARIES)
    assert all(v["selected"] == 1 for v in audit.values())


def test_select_provisional_no_duplicate_between_libraries():
    libraries = {name: [deepcopy(fake_row())] for name in m5.LIBRARIES}
    selected, _ = m5.select_provisional(libraries, per_library=1,
                                         max_pair_tanimoto=0.99)
    assert len(selected) == 1
