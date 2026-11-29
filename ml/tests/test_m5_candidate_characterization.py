"""M5.8 synthetic unit tests; no source data, biological labels or network."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from scripts import characterize_m5_shortlist as m5
from scripts import check_m5_pubchem_identity as pubchem


def fake_rows() -> list[dict[str, str]]:
    values = [("brics", "CCO", "BRICS1-"),
              ("vae300", "CCN", "VAE1-"),
              ("dual20", "c1ccccc1", "VAEFT1-"),
              ("dual300", "CC(N)=O", "VAEFT1-")]
    result = []
    for library, smiles, prefix in values:
        mol = Chem.MolFromSmiles(smiles)
        result.append({
            "library": library,
            "candidate_id": prefix + hashlib.sha256(smiles.encode()).hexdigest()[:24],
            "canonical_isomeric_smiles": smiles,
            "egfr_predicted_pic50": "7.0", "her2_predicted_pic50": "6.5",
            "egfr_estimated_ic50_nM": "100", "her2_estimated_ic50_nM": str(10 ** 2.5),
            "pat_utility": "-0.8", "max_tanimoto_to_fit": "0.32",
            "murcko_scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
            "research_only_unvalidated": "1",
        })
    return result


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_clean_shortlist(tmp_path):
    path = tmp_path / "short.csv"
    write_csv(path, fake_rows())
    candidates = m5.read_shortlist(path, expected=4)
    assert len(candidates) == 4
    assert {c.row["library"] for c in candidates} == set(m5.LIBRARY_NAMES)


def test_reject_experimental_label_column(tmp_path):
    path = tmp_path / "short.csv"
    rows = fake_rows()
    for r in rows:
        r["egfr_pic50"] = "6.7"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Experimental label"):
        m5.read_shortlist(path, expected=4)


def test_reject_changed_candidate_hash(tmp_path):
    path = tmp_path / "short.csv"
    rows = fake_rows()
    rows[0]["candidate_id"] += "A"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="digest"):
        m5.read_shortlist(path, expected=4)


def test_reject_bad_ic50_conversion(tmp_path):
    path = tmp_path / "short.csv"
    rows = fake_rows()
    rows[0]["her2_estimated_ic50_nM"] = "900"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="conversion"):
        m5.read_shortlist(path, expected=4)


def test_reject_above_policy_tanimoto(tmp_path):
    path = tmp_path / "short.csv"
    rows = fake_rows()
    rows[0]["max_tanimoto_to_fit"] = "0.8"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="similarity"):
        m5.read_shortlist(path, expected=4)


def test_reject_below_frozen_pat_cutoff(tmp_path):
    path = tmp_path / "short.csv"
    rows = fake_rows()
    rows[0]["pat_utility"] = "-2"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="cutoff"):
        m5.read_shortlist(path, expected=4)


def test_reject_duplicate_chemistry(tmp_path):
    path = tmp_path / "short.csv"
    rows = fake_rows()
    rows[1]["canonical_isomeric_smiles"] = rows[0]["canonical_isomeric_smiles"]
    rows[1]["candidate_id"] = "VAE1-" + hashlib.sha256(b"CCO").hexdigest()[:24]
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Duplicate"):
        m5.read_shortlist(path, expected=4)


def test_score_and_alert_columns(tmp_path):
    path = tmp_path / "short.csv"
    write_csv(path, fake_rows())
    rows, molecules = m5.characterize(m5.read_shortlist(path, expected=4), include_3d=False)
    assert len(rows) == 4 and not molecules
    assert all(r["conformer_status"] == "not_run" for r in rows)
    assert all(0 <= r["qed"] <= 1 for r in rows)
    assert all(r["lipinski_ro5_violations"] >= 0 for r in rows)
    assert all(r["pubchem_identity_status"] == "NOT_CHECKED_REQUIRES_OPT_IN" for r in rows)
    assert [r["shortlist_index"] for r in rows] == [1, 2, 3, 4]


def test_motif_flag_not_toxicity_claim():
    candidate = m5.Candidate(fake_rows()[0], Chem.MolFromSmiles("CCO"))
    details = m5.descriptor_row(
        candidate, pains=m5.make_filter_catalog("PAINS"),
        brenk=m5.make_filter_catalog("BRENK"), sa_scorer=m5.load_sa_scorer(),
    )
    assert details["pains_alert_count"] >= 0
    assert details["brenk_alert_count"] >= 0
    assert "n_o_acyl" not in details["additional_review_motifs"]


def test_mmff_3d_ligand_only():
    features, ligand = m5.conformer_characterization(Chem.MolFromSmiles("CCO"),
                                                     seed=714, n_confs=3)
    assert features["conformer_status"] == "mmff_converged"
    assert features["mmff_converged"] > 0
    assert math.isfinite(features["best_mmff94_kcal_mol"])
    assert ligand is not None and ligand.GetNumConformers() == 1
    assert ligand.GetConformer().Is3D()


def test_no_fake_3d_energy_when_embedding_fails(monkeypatch):
    monkeypatch.setattr(m5.AllChem, "EmbedMultipleConfs", lambda *a, **k: [])
    features, ligand = m5.conformer_characterization(Chem.MolFromSmiles("CCO"), seed=714)
    assert features["best_mmff94_kcal_mol"] is None
    assert features["conformer_status"] == "embedding_failed" and ligand is None


def test_curated_novelty_uses_smiles_only(tmp_path):
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("canonical_isomeric_smiles,egfr_pic50\nCCO,6.8\n", encoding="utf-8")
    shortlist = [m5.Candidate(r, Chem.MolFromSmiles(r["canonical_isomeric_smiles"]))
                 for r in fake_rows()]
    result = m5.check_curated_novelty(dataset, shortlist)
    assert result[shortlist[0].row["candidate_id"]] is False
    assert result[shortlist[1].row["candidate_id"]] is True


def test_verify_provenance_gates_hashes(tmp_path, monkeypatch):
    shortlist = tmp_path / "short.csv"
    write_csv(shortlist, fake_rows())
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"status": "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN",
                                 "source_dataset_sha256": "test-data", "utility_cutoff": m5.PAT_CUTOFF}))
    monkeypatch.setattr(m5, "M4_SCREENING_HASH", m5.sha256(freeze))
    monkeypatch.setattr(m5, "DATASET_HASH", "test-data")
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps({
        "status": "M5_6_GENERATOR_COMPARISON_AND_PROVISIONAL_SHORTLIST_COMPLETE",
        "shortlist_count": 20, "shortlist_is_provisional": True,
        "output_hashes": {"shortlist": m5.sha256(shortlist)},
        "source_provenance": {"m4_screening_freeze_sha256": m5.sha256(freeze)},
        "shortlist_policy": {"per_generator_quota": 5,
                             "max_pairwise_tanimoto": 0.65, "require_frozen_PAT_cutoff": True},
    }))
    assert m5.verify_provenance(shortlist, comparison, freeze)["shortlist_sha256"]
    shortlist.write_text(shortlist.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA"):
        m5.verify_provenance(shortlist, comparison, freeze)


def test_save_outputs_is_non_overwriting(tmp_path):
    shortlist = tmp_path / "short.csv"
    write_csv(shortlist, fake_rows())
    rows, molecules = m5.characterize(m5.read_shortlist(shortlist, expected=4), include_3d=False)
    out = m5.output_paths(tmp_path / "m58")
    report = m5.write_outputs(rows, molecules, out, input_provenance={"check": "synthetic"},
                              conformer_budget=8, source_checked=False)
    assert report["summary"]["candidates"] == 4
    assert report["summary"]["curated_exact_novelty_verified"] is False
    assert out["sdf"].exists() and out["json"].exists()
    with pytest.raises(ValueError, match="overwrite"):
        m5.write_outputs(rows, molecules, out, input_provenance={},
                         conformer_budget=8, source_checked=False)


def test_pubchem_requires_explicit_opt_in(tmp_path, monkeypatch, capsys):
    path = tmp_path / "short.csv"
    write_csv(path, fake_rows())
    monkeypatch.setattr(pubchem, "lookup", lambda *a, **k: pytest.fail("Network was called"))
    assert pubchem.main(["--shortlist", str(path)]) == 0
    assert "OPT_IN_REQUIRED_NO_NETWORK_REQUESTS" in capsys.readouterr().out


def test_pubchem_fails_closed_on_network_error(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("network unavailable")
    monkeypatch.setattr(pubchem.request, "urlopen", fail)
    # Unexpected transport errors are not interpreted as proof of absence.
    result = pubchem.lookup("CCO")
    assert result["identity_status"] == "lookup_failed"
    assert result["pubchem_cids"] == ""
