"""M5.6: read-only, provenance-checked four-generator comparison and provisional shortlist.

No M4 model loading, training, calibration, threshold selection, or potency-label IO.
The shortlist is a research-only chemical-diversity diagnostic, not a drug claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

BASE = Path("reports/milestones")
SCREEN_HASH = "1bb07ecd30bc3f9ba7ac9239e7a46dd8fe26480a0548d7c64fd326bd55c5744a"
DATASET_HASH = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
MANIFEST_HASH = "ef46d254295a4289fd28d2d43476ec0799c94292e27e98c3a3d227fa9ea57327"
FOLD_HASH = "596db97e01eb5a994470919946f614125c7fb62723545e49247aa61a0b18be86"
MODEL_HASHES = {
    "gine": "1b080a02ac3f7f8a57a58291ed2b5cdf689397327079307b82a49aa1d5124369",
    "rf_egfr": "66b59d1661bf45197461ddd8994b886ef82671a4d5ea91edfb7e626482e49455",
    "rf_her2": "d36e157cbb2513a6900d99176e44d5ebd6c6a57157dec1ec8406a364679100d6",
}
CUTOFF = -1.3333364463775563
LIBRARIES = {
    "brics": ("M5_1_similarity_080_BRICS_screened", "M5_1_BRICS_INFERENCE_ONLY_SCREEN_COMPLETE", "BRICS1-"),
    "vae300": ("M5_3_similarity_080_VAE300_screened", "M5_3_VAE_INFERENCE_ONLY_SCREEN_COMPLETE", "VAE1-"),
    "dual20": ("M5_5_similarity_080_DualActive_VAE20_screened", "M5_5_DUAL_ACTIVE_VAE_INFERENCE_ONLY_SCREEN_COMPLETE", "VAEFT1-"),
    "dual300": ("M5_5_similarity_080_DualActive_VAE300_screened", "M5_5_DUAL_ACTIVE_VAE_INFERENCE_ONLY_SCREEN_COMPLETE", "VAEFT1-"),
}
FORBIDDEN = {
    "egfr_pic50", "her2_pic50", "egfr_label", "her2_label",
    "egfr_observed", "her2_observed", "egfr_true", "her2_true",
    "experimental_pic50", "observed_dual_active",
}
REQUIRED = {
    "candidate_id", "canonical_isomeric_smiles", "egfr_ensemble_pred",
    "her2_ensemble_pred", "pat_symmetric_lower_bound_utility",
    "pat_flag_frozen_cutoff", "max_tanimoto_to_fit", "chemical_review_flags",
    "stereochemistry_review_needed", "predicted_activity_is_experimental",
    "passes_exact_novelty", "model_scored",
}
SEED_BANDS = (
    "seed_similarity_lt_0_4", "seed_similarity_0_4_to_lt_0_6",
    "seed_similarity_0_6_to_lt_0_8", "seed_similarity_ge_0_8",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_object(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return obj


def number(value: str | float) -> float:
    result = float(value)
    require(math.isfinite(result), "Nonfinite scoring value")
    return result


def validate_report(report: dict, *, name: str, expected_status: str,
                    expected_screening_hash: str) -> None:
    require(report.get("status") == expected_status, f"{name}: wrong status")
    require(report.get("model") == "M4.11_RF90_GINE10_unchanged", f"{name}: model mismatch")
    require(report.get("any_experimental_potency_parsed") is False
            and report.get("non_fit_potency_parsed") is False
            and report.get("any_model_training_recalibration_or_threshold_selection") is False,
            f"{name}: scoring-only guardrails missing")
    require(report.get("provenance", {}).get("dataset_sha256") == DATASET_HASH
            and report["provenance"].get("manifest_sha256") == MANIFEST_HASH
            and report["provenance"].get("fit_cv_sha256") == FOLD_HASH
            and report["provenance"].get("m4_screening_freeze_sha256") == expected_screening_hash,
            f"{name}: frozen evidence mismatch")
    require(report["provenance"].get("model_sha256") == MODEL_HASHES,
            f"{name}: model checkpoint mismatch")
    require(abs(number(report.get("frozen_pat_utility_cutoff")) - CUTOFF) < 1e-12,
            f"{name}: frozen cutoff mismatch")
    require(report.get("ensemble_weights") == {"rf": 0.9, "gine": 0.1},
            f"{name}: ensemble weights mismatch")
    require(isinstance(report.get("candidate_count"), int) and report["candidate_count"] > 0,
            f"{name}: invalid candidate count")


def load_scored(path: Path, *, report: dict, name: str, prefix: str) -> list[dict]:
    require(sha256(path) == report.get("scored_csv_sha256"), f"{name}: scored CSV SHA mismatch")
    rows: list[dict] = []
    ids: set[str] = set()
    smiles_seen: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        require(REQUIRED <= columns, f"{name}: missing scored columns: {REQUIRED - columns}")
        require(not columns.intersection(FORBIDDEN), f"{name}: experimental potency column present")
        for row in reader:
            cid = row["candidate_id"]
            smiles = row["canonical_isomeric_smiles"]
            require(cid.startswith(prefix) and cid == prefix + hashlib.sha256(smiles.encode()).hexdigest()[:24],
                    f"{name}: candidate ID/SMILES hash mismatch")
            require(cid not in ids and smiles not in smiles_seen,
                    f"{name}: duplicate candidate identity")
            ids.add(cid)
            smiles_seen.add(smiles)
            require(row["predicted_activity_is_experimental"] in {"0", "False", "false"}
                    and row["passes_exact_novelty"] == "1"
                    and row["model_scored"] == "1",
                    f"{name}: input is not verified prediction-only novel molecules")
            for key in ("egfr_ensemble_pred", "her2_ensemble_pred", "pat_symmetric_lower_bound_utility"):
                number(row[key])
            similarity = number(row["max_tanimoto_to_fit"])
            require(0 <= similarity <= 1, f"{name}: similarity outside [0,1]")
            flag = int(row["pat_flag_frozen_cutoff"])
            require(flag in (0, 1) and flag == int(number(row["pat_symmetric_lower_bound_utility"]) >= CUTOFF),
                    f"{name}: cutoff flag differs from frozen rule")
            require(int(row["stereochemistry_review_needed"]) in (0, 1),
                    f"{name}: stereochemistry review flag invalid")
            if name.startswith("dual"):
                require("max_tanimoto_to_dual_active_fit" in columns,
                        f"{name}: missing dual-active seed similarity")
                seed_similarity = number(row["max_tanimoto_to_dual_active_fit"])
                require(0 <= seed_similarity <= 1, f"{name}: invalid seed similarity")
            rows.append(row)
    require(len(rows) == report["candidate_count"] == report["summary"]["scored"],
            f"{name}: candidate count mismatch")
    require(sum(int(row["pat_flag_frozen_cutoff"]) for row in rows)
            == report["summary"]["flagged_at_frozen_cutoff"],
            f"{name}: cutoff count mismatch")
    return rows


def compare_summary(rows: list[dict], name: str) -> dict:
    def median(key: str) -> float:
        return float(statistics.median(number(r[key]) for r in rows))
    counts = Counter("low" if number(r["max_tanimoto_to_fit"]) < 0.6 else
                     "moderate" if number(r["max_tanimoto_to_fit"]) < 0.8 else "high"
                     for r in rows)
    return {
        "library": name, "n": len(rows),
        "median_egfr_pic50": median("egfr_ensemble_pred"),
        "median_her2_pic50": median("her2_ensemble_pred"),
        "median_predicted_egfr_ic50_nM": float(statistics.median(
            10 ** (9 - number(r["egfr_ensemble_pred"])) for r in rows)),
        "median_predicted_her2_ic50_nM": float(statistics.median(
            10 ** (9 - number(r["her2_ensemble_pred"])) for r in rows)),
        "both_pic50_above_6": sum(number(r["egfr_ensemble_pred"]) > 6
                                  and number(r["her2_ensemble_pred"]) > 6 for r in rows),
        "pat_flagged": sum(int(r["pat_flag_frozen_cutoff"]) for r in rows),
        "median_pat_utility": median("pat_symmetric_lower_bound_utility"),
        "median_max_similarity_to_fit": median("max_tanimoto_to_fit"),
        "fit_similarity_low": counts["low"],
        "fit_similarity_moderate": counts["moderate"],
        "fit_similarity_high": counts["high"],
        "chemical_review": sum(bool(r["chemical_review_flags"].strip()) for r in rows),
        "stereochemistry_review": sum(int(r["stereochemistry_review_needed"]) for r in rows),
    }


def standardize_flags(reference: dict, comparison: dict) -> dict:
    """Reweight comparison within-band pass rates to reference band mix; descriptive."""
    ref_strata = reference["summary"]["seed_similarity_strata"]
    cmp_strata = comparison["summary"]["seed_similarity_strata"]
    n_reference = sum(ref_strata[k]["n"] for k in SEED_BANDS)
    require(n_reference > 0, "Reference similarity strata are empty")
    results: list[dict] = []
    expected = 0.0
    for key in SEED_BANDS:
        ref, cmp = ref_strata[key], cmp_strata[key]
        require(cmp["n"] > 0, f"Comparison similarity stratum {key} empty")
        rate = cmp["pat_cutoff_flags"] / cmp["n"]
        expected += ref["n"] * rate
        results.append({
            "band": key, "reference_n": ref["n"], "comparison_n": cmp["n"],
            "reference_pass_rate": ref["pat_cutoff_flags"] / ref["n"],
            "comparison_pass_rate": rate,
        })
    return {
        "reference": "dual20", "comparison": "dual300",
        "reference_total": n_reference,
        "observed_reference_passes": sum(ref_strata[k]["pat_cutoff_flags"] for k in SEED_BANDS),
        "observed_comparison_passes": sum(cmp_strata[k]["pat_cutoff_flags"] for k in SEED_BANDS),
        "comparison_passes_at_reference_similarity_mix": expected,
        "strata": results,
        "interpretation": "Descriptive standardization only; not causal or independent model validation",
    }


def eligibility(row: dict) -> bool:
    return (int(row["pat_flag_frozen_cutoff"]) == 1
            and not row["chemical_review_flags"].strip()
            and int(row["stereochemistry_review_needed"]) == 0
            and number(row["max_tanimoto_to_fit"]) < 0.8)


def select_provisional(libraries: dict[str, list[dict]], *, per_library: int = 5,
                       max_pair_tanimoto: float = 0.65) -> tuple[list[dict], dict]:
    """Fixed generator-balanced, conservative alerts-aware diversity policy."""
    require(1 <= per_library <= 20 and 0 < max_pair_tanimoto < 1, "Invalid diversity settings")
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                      includeChirality=True)
    selected: list[dict] = []
    used_smiles: set[str] = set()
    used_scaffolds: set[str] = set()
    selected_fps = []
    audit: dict = {}
    for name in LIBRARIES:  # Fixed order; quota prevents dominance by a generator.
        eligible = [r for r in libraries[name] if eligibility(r)]
        eligible.sort(key=lambda r: (-number(r["pat_symmetric_lower_bound_utility"]),
                                    r["candidate_id"]))
        accepted = 0
        for row in eligible:
            if accepted == per_library:
                break
            smiles = row["canonical_isomeric_smiles"]
            if smiles in used_smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            require(mol is not None, "Previously scored SMILES became invalid")
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
            if scaffold and scaffold in used_scaffolds:
                continue
            fp = fpgen.GetFingerprint(mol)
            if selected_fps and max(DataStructs.BulkTanimotoSimilarity(fp, selected_fps)) > max_pair_tanimoto:
                continue
            out = {
                "library": name, "candidate_id": row["candidate_id"],
                "canonical_isomeric_smiles": smiles,
                "egfr_predicted_pic50": number(row["egfr_ensemble_pred"]),
                "her2_predicted_pic50": number(row["her2_ensemble_pred"]),
                "egfr_estimated_ic50_nM": 10 ** (9-number(row["egfr_ensemble_pred"])),
                "her2_estimated_ic50_nM": 10 ** (9-number(row["her2_ensemble_pred"])),
                "pat_utility": number(row["pat_symmetric_lower_bound_utility"]),
                "max_tanimoto_to_fit": number(row["max_tanimoto_to_fit"]),
                "similarity_to_dual_active_seed": row.get("max_tanimoto_to_dual_active_fit", ""),
                "murcko_scaffold": scaffold,
                "low_similarity_to_fit_warning": int(number(row["max_tanimoto_to_fit"]) < 0.6),
                "research_only_unvalidated": 1,
            }
            selected.append(out)
            accepted += 1
            selected_fps.append(fp)
            used_smiles.add(smiles)
            if scaffold:
                used_scaffolds.add(scaffold)
        audit[name] = {"eligible_before_diversity": len(eligible), "selected": accepted,
                       "target": per_library}
    return selected, audit


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paths(prefix: Path) -> dict[str, Path]:
    return {
        "json": prefix.with_suffix(".json"),
        "summary": prefix.with_name(prefix.name + "_generator_summary.csv"),
        "overlap": prefix.with_name(prefix.name + "_exact_overlap.csv"),
        "shortlist": prefix.with_name(prefix.name + "_provisional_diverse_shortlist.csv"),
    }


def run(args: argparse.Namespace) -> dict:
    freeze_path = args.screening_freeze
    require(sha256(freeze_path) == SCREEN_HASH, "M4.11 screening freeze bytes changed")
    frozen = load_object(freeze_path)
    require(frozen.get("status") == "M4_11_EXPLORATORY_SCREENING_PIPELINE_FROZEN",
            "M4.11 screening freeze status differs")
    libraries: dict[str, list[dict]] = {}
    reports: dict[str, dict] = {}
    input_hashes: dict = {"m4_screening_freeze_sha256": SCREEN_HASH}
    for name, (stem, status, prefix) in LIBRARIES.items():
        report_path = args.report_dir / (stem + ".json")
        scored_path = args.report_dir / (stem + "_scored_candidates.csv")
        report = load_object(report_path)
        validate_report(report, name=name, expected_status=status,
                        expected_screening_hash=SCREEN_HASH)
        rows = load_scored(scored_path, report=report, name=name, prefix=prefix)
        libraries[name] = rows
        reports[name] = report
        input_hashes[name] = {"report_sha256": sha256(report_path),
                              "scored_csv_sha256": sha256(scored_path)}
    smiles_sets = {k: {r["canonical_isomeric_smiles"] for r in v}
                   for k, v in libraries.items()}
    overlaps = []
    names = list(LIBRARIES)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            overlaps.append({"library_a": a, "library_b": b,
                             "identical_smiles_overlap": len(smiles_sets[a] & smiles_sets[b])})
    summary = [compare_summary(libraries[k], k) for k in names]
    standardized = standardize_flags(reports["dual20"], reports["dual300"])
    result = {
        "status": "M5_6_PREFLIGHT_PASSED" if args.preflight else
                  "M5_6_GENERATOR_COMPARISON_AND_PROVISIONAL_SHORTLIST_COMPLETE",
        "research_only": True,
        "retraining_or_recalibration_performed": False,
        "experimental_labels_read": False,
        "source_provenance": input_hashes,
        "counts": {"library_records": sum(map(len, libraries.values())),
                   "unique_smiles_across_libraries": len(set.union(*smiles_sets.values()))},
        "summary": summary,
        "exact_overlap": overlaps,
        "dual20_vs_dual300_seed_similarity_standardization": standardized,
        "limitations": [
            "All generator activity metrics are predictions from the same frozen model, not assays",
            "Low FIT similarity increases risk of extrapolation; high similarity may reflect near memorization",
            "Generator training populations differ: BRICS dual-active seeds vs VAE all FIT vs fine-tuned FIT dual-active",
            "Generator-band standardization is descriptive only, not causal; bands include few dual20 near-neighbors",
            "PAT had no top-K precision advantage in M4 exploratory validation",
            "M4 EGFR nominal 90% intervals covered only 84.6% on exploratory validation",
            "Heuristic SMARTS alerts and simple molecular filters are not toxicity or synthesizeability tests",
        ],
    }
    if args.preflight:
        return result
    out = paths(args.out_prefix)
    require(not any(p.exists() for p in out.values()), "M5.6 refuses to overwrite evidence")
    shortlist, audit = select_provisional(libraries, per_library=args.per_library,
                                          max_pair_tanimoto=args.max_pair_tanimoto)
    result["shortlist_policy"] = {
        "per_generator_quota": args.per_library,
        "max_pairwise_tanimoto": args.max_pair_tanimoto,
        "exclude_chemical_review_flags": True,
        "exclude_unresolved_stereochemistry": True,
        "require_frozen_PAT_cutoff": True,
        "exclude_max_fit_similarity_gte_0_8": True,
        "require_unique_nonempty_Murcko_scaffold": True,
        "generator_order": names,
        "no_threshold_tuning_on_generated_scores": True,
    }
    result["shortlist_audit"] = audit
    result["shortlist_count"] = len(shortlist)
    result["shortlist_is_provisional"] = True
    write_csv(out["summary"], summary, list(summary[0]))
    write_csv(out["overlap"], overlaps, list(overlaps[0]))
    fields = ["library", "candidate_id", "canonical_isomeric_smiles", "egfr_predicted_pic50",
              "her2_predicted_pic50", "egfr_estimated_ic50_nM", "her2_estimated_ic50_nM",
              "pat_utility", "max_tanimoto_to_fit", "similarity_to_dual_active_seed",
              "murcko_scaffold", "low_similarity_to_fit_warning", "research_only_unvalidated"]
    write_csv(out["shortlist"], shortlist, fields)
    result["output_hashes"] = {name: sha256(path) for name, path in out.items()
                               if name != "json"}
    result["outputs"] = {name: str(path) for name, path in out.items()}
    out["json"].parent.mkdir(parents=True, exist_ok=True)
    out["json"].write_text(json.dumps(result, indent=2, sort_keys=True,
                                      allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=BASE)
    parser.add_argument("--screening-freeze", type=Path,
                        default=BASE / "M4_11_similarity_080_SCREENING_FROZEN.json")
    parser.add_argument("--out-prefix", type=Path,
                        default=BASE / "M5_6_similarity_080_four_generator_comparison")
    parser.add_argument("--per-library", type=int, default=5)
    parser.add_argument("--max-pair-tanimoto", type=float, default=0.65)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps({k: result[k] for k in (
        "status", "counts", "summary", "dual20_vs_dual300_seed_similarity_standardization"
    ) if k in result} | ({"shortlist_count": result["shortlist_count"],
                          "outputs": result["outputs"]} if not args.preflight else {}),
        indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
