"""M5.8: evidence-gated, non-ranking characterization of frozen M5.6 top-20.

Only SMILES and prior model *predictions* are read. No biochemical measurements,
ML checkpoint loading, retraining, recalibration or shortlist reselection.
The 3D stage prepares isolated-ligand conformers; it is NOT receptor docking.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, DataStructs, RDConfig, rdBase
from rdkit.Chem import (
    QED,
    AllChem,
    Crippen,
    Descriptors,
    FilterCatalog,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.Scaffolds import MurckoScaffold

BASE = Path("reports/milestones")
M4_SCREENING_HASH = "1bb07ecd30bc3f9ba7ac9239e7a46dd8fe26480a0548d7c64fd326bd55c5744a"
DATASET_HASH = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
PAT_CUTOFF = -1.3333364463775563
LIBRARY_NAMES = ("brics", "vae300", "dual20", "dual300")
REQUIRED = {
    "library", "candidate_id", "canonical_isomeric_smiles", "egfr_predicted_pic50",
    "her2_predicted_pic50", "egfr_estimated_ic50_nM", "her2_estimated_ic50_nM",
    "pat_utility", "max_tanimoto_to_fit", "murcko_scaffold",
    "research_only_unvalidated",
}
FORBIDDEN = {
    "egfr_pic50", "her2_pic50", "egfr_observed", "her2_observed",
    "egfr_true", "her2_true", "experimental_pic50", "observed_dual_active",
}
# Additional review motifs, not claims of toxicity or chemical impossibility.
REVIEW_MOTIFS = {
    "alpha_beta_unsaturated_amide": Chem.MolFromSmarts("[C;!R]=[C;!R]-[C](=O)[N]"),
    "n_o_acyl": Chem.MolFromSmarts("[N]-[O]-[C](=[O])"),
    "epoxide": Chem.MolFromSmarts("[OX2;r3]1[CX4;r3][CX4;r3]1"),
    "nitro": Chem.MolFromSmarts("[N+](=O)[O-]"),
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return obj


def safe_float(value: str, *, name: str) -> float:
    ans = float(value)
    require(math.isfinite(ans), f"Nonfinite {name}")
    return ans


@dataclass(frozen=True)
class Candidate:
    row: dict[str, str]
    mol: Chem.Mol


def read_shortlist(path: Path, *, expected: int = 20) -> list[Candidate]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or [])
        require(REQUIRED <= fields, f"M5.6 shortlist missing columns: {REQUIRED - fields}")
        require(not FORBIDDEN.intersection(fields), "Experimental label columns are forbidden")
        rows = list(reader)
    require(len(rows) == expected, f"Expected {expected} candidates, found {len(rows)}")
    ids: set[str] = set()
    smiles: set[str] = set()
    groups = Counter()
    result = []
    for row in rows:
        name = row["library"]
        require(name in LIBRARY_NAMES, f"Unexpected generator library: {name}")
        groups[name] += 1
        candidate_id = row["candidate_id"]
        smi = row["canonical_isomeric_smiles"]
        prefix = "BRICS1-" if name == "brics" else "VAE1-" if name == "vae300" else "VAEFT1-"
        require(candidate_id == prefix + hashlib.sha256(smi.encode("utf-8")).hexdigest()[:24],
                f"Candidate ID digest mismatch: {candidate_id}")
        require(candidate_id not in ids and smi not in smiles, "Duplicate shortlisted molecule")
        ids.add(candidate_id)
        smiles.add(smi)
        mol = Chem.MolFromSmiles(smi)
        require(mol is not None and mol.GetNumHeavyAtoms() > 0, "Invalid shortlisted SMILES")
        require(Chem.MolToSmiles(mol, isomericSmiles=True) == smi,
                f"SMILES is not RDKit canonical isomeric SMILES: {candidate_id}")
        # RDKit versions/scaffold-export policies can differ only in retained stereo.
        # Compare scaffold connectivity while preserving the source string untouched.
        calc_scaffold = Chem.MolFromSmiles(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        given_scaffold = Chem.MolFromSmiles(row["murcko_scaffold"])
        require(calc_scaffold is not None and given_scaffold is not None,
                f"Unparseable Murcko scaffold: {candidate_id}")
        Chem.RemoveStereochemistry(calc_scaffold)
        Chem.RemoveStereochemistry(given_scaffold)
        require(Chem.MolToSmiles(calc_scaffold) == Chem.MolToSmiles(given_scaffold),
                f"Murcko scaffold connectivity differs: {candidate_id}")
        require(row["research_only_unvalidated"] in {"1", "True", "true"},
                "Input must be research-only computational predictions")
        egfr = safe_float(row["egfr_predicted_pic50"], name="EGFR prediction")
        her2 = safe_float(row["her2_predicted_pic50"], name="HER2 prediction")
        for target, pred in (("egfr", egfr), ("her2", her2)):
            claimed = safe_float(row[f"{target}_estimated_ic50_nM"], name="IC50")
            require(claimed > 0 and math.isclose(claimed, 10 ** (9 - pred), rel_tol=1e-9),
                    f"Inconsistent predicted pIC50 to IC50 conversion: {candidate_id}")
        require(safe_float(row["pat_utility"], name="PAT utility") >= PAT_CUTOFF,
                "M5.6 shortlist unexpectedly below original frozen cutoff")
        sim = safe_float(row["max_tanimoto_to_fit"], name="FIT similarity")
        require(0 <= sim < 0.8, "Shortlist includes out-of-policy FIT-similarity candidate")
        result.append(Candidate(row=row, mol=mol))
    require(set(groups) == set(LIBRARY_NAMES), "One or more generator libraries absent")
    require(all(n == expected // 4 for n in groups.values()), "Expected generator-balanced shortlist")
    return result


def verify_provenance(shortlist: Path, comparison: Path, freeze: Path,
                      dataset: Path | None = None) -> dict:
    frozen = read_json(freeze)
    require(sha256(freeze) == M4_SCREENING_HASH, "M4.11 frozen screening receipt SHA differs")
    require(frozen.get("status") == "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN",
            "M4.11 screening status not frozen")
    require(frozen.get("source_dataset_sha256") == DATASET_HASH,
            "M4.11 source data digest changed")
    require(math.isclose(float(frozen.get("utility_cutoff")), PAT_CUTOFF, abs_tol=1e-12),
            "Frozen PAT threshold changed")
    report = read_json(comparison)
    require(report.get("status") == "M5_6_GENERATOR_COMPARISON_AND_PROVISIONAL_SHORTLIST_COMPLETE",
            "M5.6 comparison incomplete")
    require(report.get("shortlist_count") == 20 and report.get("shortlist_is_provisional") is True,
            "Unexpected M5.6 shortlist status")
    require(report.get("output_hashes", {}).get("shortlist") == sha256(shortlist),
            "M5.6 shortlist SHA differs from original comparison")
    require(report.get("source_provenance", {}).get("m4_screening_freeze_sha256") == sha256(freeze),
            "M5.6 report tied to different frozen screening receipt")
    policy = report.get("shortlist_policy", {})
    require(policy.get("per_generator_quota") == 5 and
            math.isclose(float(policy.get("max_pairwise_tanimoto")), 0.65, abs_tol=1e-12) and
            policy.get("require_frozen_PAT_cutoff") is True,
            "M5.6 shortlist policy differs")
    if dataset is not None:
        require(sha256(dataset) == DATASET_HASH, "Curated molecular source SHA differs")
    return {
        "m4_screening_sha256": sha256(freeze),
        "m5_comparison_sha256": sha256(comparison),
        "shortlist_sha256": sha256(shortlist),
        "curated_dataset_sha256": sha256(dataset) if dataset else None,
    }


def check_curated_novelty(dataset: Path, candidates: list[Candidate]) -> dict[str, bool]:
    """Read only SMILES, never experimental activity, from frozen M2.1 dataset."""
    with dataset.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        require("canonical_isomeric_smiles" in (reader.fieldnames or []), "No source SMILES column")
        curated = {r["canonical_isomeric_smiles"] for r in reader}
    return {c.row["candidate_id"]: c.row["canonical_isomeric_smiles"] not in curated
            for c in candidates}


def make_filter_catalog(which: str) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    c = FilterCatalog.FilterCatalogParams.FilterCatalogs
    if which == "PAINS":
        for key in (c.PAINS_A, c.PAINS_B, c.PAINS_C):
            params.AddCatalog(key)
    elif which == "BRENK":
        params.AddCatalog(c.BRENK)
    else:
        raise ValueError(f"Unexpected catalog: {which}")
    return FilterCatalog.FilterCatalog(params)


def load_sa_scorer():
    """RDKit Contrib's Ertl/Schuffenhauer SA score; do not substitute fake values."""
    path = Path(RDConfig.RDContribDir) / "SA_Score"
    if not path.is_dir():
        return None
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    try:
        import sascorer  # type: ignore[import-not-found]
    except ImportError:
        return None
    return sascorer.calculateScore


def descriptor_row(candidate: Candidate, *, pains, brenk, sa_scorer) -> dict:
    mol = candidate.mol
    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    rotors = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    p = [str(e.GetDescription()) for e in pains.GetMatches(mol)]
    b = [str(e.GetDescription()) for e in brenk.GetMatches(mol)]
    motifs = sorted(name for name, patt in REVIEW_MOTIFS.items()
                    if patt is not None and mol.HasSubstructMatch(patt))
    violations = sum((mw > 500, logp > 5, hbd > 5, hba > 10))
    unresolved = sum(label == "?" for _, label in Chem.FindMolChiralCenters(
        mol, includeUnassigned=True))
    return {
        "mw_g_mol": round(mw, 3),
        "clogp": round(logp, 3),
        "tpsa_a2": round(tpsa, 3),
        "hbd": hbd, "hba": hba, "rotatable_bonds": rotors,
        "fraction_csp3": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 4),
        "qed": round(float(QED.qed(mol)), 4),
        "lipinski_ro5_violations": violations,
        "veber_like_flag": int(rotors > 10 or tpsa > 140),
        "sa_score": round(float(sa_scorer(mol)), 4) if sa_scorer else None,
        "sa_score_available": bool(sa_scorer),
        "pains_alert_count": len(p), "pains_alerts": "; ".join(p),
        "brenk_alert_count": len(b), "brenk_alerts": "; ".join(b),
        "additional_review_motifs": "; ".join(motifs),
        "unassigned_stereocenters": unresolved,
    }


def conformer_characterization(mol: Chem.Mol, *, seed: int,
                               n_confs: int = 8, max_iters: int = 1000
                               ) -> tuple[dict, Chem.Mol | None]:
    """Isolated-ligand ETKDGv3 + MMFF94, not target-bound energy or docking."""
    require(n_confs >= 1 and max_iters >= 1, "Invalid conformer budget")
    ligand = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.pruneRmsThresh = 0.5
    try:
        conformers = list(AllChem.EmbedMultipleConfs(ligand, numConfs=n_confs, params=params))
    except (RuntimeError, ValueError):
        conformers = []
    if not conformers:
        return {"conformer_status": "embedding_failed", "conformers_embedded": 0,
                "mmff_converged": 0, "best_mmff94_kcal_mol": None,
                "mmff94_conformer_energy_span": None}, None
    if not AllChem.MMFFHasAllMoleculeParams(ligand):
        return {"conformer_status": "mmff_parameters_unavailable", "conformers_embedded": len(conformers),
                "mmff_converged": 0, "best_mmff94_kcal_mol": None,
                "mmff94_conformer_energy_span": None}, None
    try:
        status_energy = AllChem.MMFFOptimizeMoleculeConfs(
            ligand, numThreads=1, maxIters=max_iters, mmffVariant="MMFF94"
        )
    except (RuntimeError, ValueError):
        return {"conformer_status": "mmff_optimization_failed", "conformers_embedded": len(conformers),
                "mmff_converged": 0, "best_mmff94_kcal_mol": None,
                "mmff94_conformer_energy_span": None}, None
    valid = [(i, float(energy)) for i, (status, energy) in enumerate(status_energy)
             if status == 0 and math.isfinite(float(energy))]
    if not valid:
        return {"conformer_status": "no_converged_mmff_conformer", "conformers_embedded": len(conformers),
                "mmff_converged": 0, "best_mmff94_kcal_mol": None,
                "mmff94_conformer_energy_span": None}, None
    best_idx, energy_min = min(valid, key=lambda p: p[1])
    energy_max = max(value for _, value in valid)
    selected = Chem.Mol(ligand)
    best_conf = Chem.Conformer(ligand.GetConformers()[best_idx])
    selected.RemoveAllConformers()
    selected.AddConformer(best_conf, assignId=True)
    return {
        "conformer_status": "mmff_converged", "conformers_embedded": len(conformers),
        "mmff_converged": len(valid), "best_mmff94_kcal_mol": round(energy_min, 3),
        "mmff94_conformer_energy_span": round(energy_max - energy_min, 3),
    }, selected


def characterize(candidates: list[Candidate], *, conformers: int = 8,
                 seed: int = 714, include_3d: bool = True,
                 curated_novelty: dict[str, bool] | None = None) -> tuple[list[dict], list[Chem.Mol]]:
    pains = make_filter_catalog("PAINS")
    brenk = make_filter_catalog("BRENK")
    scorer = load_sa_scorer()
    results = []
    conformer_sdfs: list[Chem.Mol] = []
    fps = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    mol_fps = [fps.GetFingerprint(c.mol) for c in candidates]
    for i, c in enumerate(candidates):
        cid = c.row["candidate_id"]
        others = [DataStructs.TanimotoSimilarity(mol_fps[i], mol_fps[j])
                  for j in range(len(candidates)) if i != j]
        row = {**c.row,
               "shortlist_index": i + 1,
               "max_similarity_to_other_shortlisted": round(max(others), 6) if others else None,
               "exact_novelty_against_curated_rechecked": (
                   int(curated_novelty[cid]) if curated_novelty is not None else None),
               "pubchem_identity_status": "NOT_CHECKED_REQUIRES_OPT_IN",
               **descriptor_row(c, pains=pains, brenk=brenk, sa_scorer=scorer)}
        if include_3d:
            summary, selected = conformer_characterization(
                c.mol, seed=seed + i, n_confs=conformers)
            if selected is not None:
                selected.SetProp("_Name", cid)
                selected.SetProp("generator", c.row["library"])
                selected.SetProp("structure_only", "true")
                conformer_sdfs.append(selected)
        else:
            summary = {"conformer_status": "not_run", "conformers_embedded": 0,
                       "mmff_converged": 0, "best_mmff94_kcal_mol": None,
                       "mmff94_conformer_energy_span": None}
        row.update(summary)
        # No composite ranking: all twenty remain in original M5.6 order.
        results.append(row)
    return results, conformer_sdfs


def output_paths(prefix: Path) -> dict[str, Path]:
    return {"json": prefix.with_suffix(".json"),
            "csv": prefix.with_name(prefix.name + "_candidate_characterization.csv"),
            "sdf": prefix.with_name(prefix.name + "_lowest_conformers.sdf")}


def write_outputs(records: list[dict], structures: list[Chem.Mol], paths: dict[str, Path],
                  *, input_provenance: dict, conformer_budget: int, source_checked: bool) -> dict:
    require(records, "No candidate rows")
    require(not any(p.exists() for p in paths.values()), "M5.8 refuses to overwrite prior evidence")
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(records[0])
    with paths["csv"].open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    with Chem.SDWriter(str(paths["sdf"])) as writer:
        for mol in structures:
            writer.write(mol)
    by_generator = {}
    for library in LIBRARY_NAMES:
        subset = [r for r in records if r["library"] == library]
        by_generator[library] = {
            "n": len(subset),
            "median_sa_score": (round(statistics.median(r["sa_score"] for r in subset), 4)
                                if subset and all(r["sa_score_available"] for r in subset)
                                else None),
            "median_qed": round(statistics.median(r["qed"] for r in subset), 4)
                          if subset else None,
            "ro5_any": sum(r["lipinski_ro5_violations"] > 0 for r in subset),
            "brenk_hit": sum(r["brenk_alert_count"] > 0 for r in subset),
            "pains_hit": sum(r["pains_alert_count"] > 0 for r in subset),
            "conformer_mmff_converged": sum(r["conformer_status"] == "mmff_converged"
                                             for r in subset),
        }
    stats = {
        "candidates": len(records),
        "by_generator": by_generator,
        "generator_counts": dict(Counter(r["library"] for r in records)),
        "lipinski_ro5_any": sum(r["lipinski_ro5_violations"] > 0 for r in records),
        "veber_like_flag": sum(r["veber_like_flag"] for r in records),
        "pains_hit": sum(r["pains_alert_count"] > 0 for r in records),
        "brenk_hit": sum(r["brenk_alert_count"] > 0 for r in records),
        "n_o_acyl_motif": sum("n_o_acyl" in r["additional_review_motifs"] for r in records),
        "alpha_beta_unsaturated_amide_motif": sum("alpha_beta_unsaturated_amide" in r["additional_review_motifs"] for r in records),
        "sa_score_available": all(r["sa_score_available"] for r in records),
        "median_sa_score": round(statistics.median(r["sa_score"] for r in records), 4)
            if all(r["sa_score_available"] for r in records) else None,
        "median_qed": round(statistics.median(r["qed"] for r in records), 4),
        "mmff_converged_ligands": sum(r["conformer_status"] == "mmff_converged" for r in records),
        "curated_exact_novelty_verified": source_checked,
        "curated_exact_matches": sum(r["exact_novelty_against_curated_rechecked"] == 0
                                     for r in records) if source_checked else None,
        "pubchem_identity_checked": False,
    }
    report = {
        "status": ("M5_8_STRUCTURAL_CHARACTERIZATION_COMPLETE_NOT_DOCKING"
                   if source_checked else "M5_8_PREVIEW_NOT_PROVENANCE_VERIFIED"),
        "scientific_scope": "local RDKit ligand-only diagnostics, not assays or target docking",
        "input_provenance": input_provenance,
        "parameters": {"conformer_budget": conformer_budget, "seed": 714,
                       "MMFF_variant": "MMFF94", "geometry": "ETKDGv3",
                       "MMFF_max_iters": 1000},
        "rdkit_version": rdBase.rdkitVersion,
        "no_model_training_or_reranking": True,
        "experimental_potency_parsed": False,
        "summary": stats,
        "output_hashes": {"csv": sha256(paths["csv"]), "sdf": sha256(paths["sdf"])},
        "outputs": {k: str(v) for k, v in paths.items()},
        "limitations": [
            "RO5, Veber-like and QED are molecular-property heuristics, not exposure or efficacy assays.",
            "PAINS/Brenk catalogs and custom SMARTS are review flags, not established toxicities.",
            "Ertl/Schuffenhauer SA score is an approximate synthetic-complexity proxy, not route feasibility.",
            "ETKDG/MMFF94 characterize isolated ligands; energies are not target binding energies.",
            "MMFF94 energies are not comparable across distinct molecular compositions.",
            "Exact curated source novelty differs from PubChem/publication/patent novelty.",
            "External PubChem identity was not checked in this local stage.",
            "All IC50 fields here are predictions inherited from M5.6, not observed experimental potency.",
            "M4 chemical-shift generalization and EGFR interval undercoverage remain unresolved.",
        ],
    }
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                               encoding="utf-8")
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shortlist", type=Path,
                   default=BASE / "M5_6_similarity_080_four_generator_comparison_provisional_diverse_shortlist.csv")
    p.add_argument("--comparison-report", type=Path,
                   default=BASE / "M5_6_similarity_080_four_generator_comparison.json")
    p.add_argument("--screening-freeze", type=Path,
                   default=BASE / "M4_11_similarity_080_SCREENING_FROZEN.json")
    p.add_argument("--dataset", type=Path, default=Path("data/interim/M2_1_scaffold_split_molecules.csv"))
    p.add_argument("--out-prefix", type=Path, default=BASE / "M5_8_similarity_080_shortlist_characterization")
    p.add_argument("--conformers", type=int, default=8)
    p.add_argument("--seed", type=int, default=714)
    p.add_argument("--preflight", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require(args.seed == 714 and args.conformers >= 1,
            "Freeze M5.8 seed=714 and positive conformer budget")
    provenance = verify_provenance(args.shortlist, args.comparison_report,
                                   args.screening_freeze, args.dataset)
    candidates = read_shortlist(args.shortlist)
    if args.preflight:
        print(json.dumps({"status": "M5_8_PREFLIGHT_PASSED", "candidates": len(candidates),
                          "dataset_sha256": provenance["curated_dataset_sha256"],
                          "shortlist_sha256": provenance["shortlist_sha256"],
                          "potency_labels_parsed": False,
                          "model_predictions_calculated": False}, indent=2, sort_keys=True))
        return 0
    paths = output_paths(args.out_prefix)
    require(not any(p.exists() for p in paths.values()), "M5.8 outputs exist; refusing overwrite")
    novelty = check_curated_novelty(args.dataset, candidates)
    records, conformer_mols = characterize(candidates, conformers=args.conformers,
                                            seed=args.seed, curated_novelty=novelty)
    report = write_outputs(records, conformer_mols, paths, input_provenance=provenance,
                           conformer_budget=args.conformers, source_checked=True)
    print(json.dumps({"status": report["status"], "summary": report["summary"],
                      "outputs": report["outputs"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
