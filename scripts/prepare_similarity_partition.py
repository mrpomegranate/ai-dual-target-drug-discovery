"""M4.0: auditable similarity-grouped partitions of the frozen M2.1 molecules.

This module reads molecular identity, SMILES, scaffold IDs and target *masks*.
It deliberately NEVER reads pIC50 or dual-activity labels to assign groups.
It does NOT replace the M2.1 split, model loader or one-time test protocol.

Grouping: Union-Find connected components over (1) identical original
Bemis-Murcko scaffold groups and (2) pairs with Morgan Tanimoto >= threshold.
This is stricter than simple Butina clusters: any cross-component pair must
have similarity strictly below threshold. It may produce a giant component;
that outcome is audited, never silently overridden.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

EXPECTED_M2_SHA256 = "83a64d02e45ccd9a6310947efcd5cdef9bddc9603edcd55e1d207eb1cafc18b8"
EXPECTED_M2_COUNT = 10866
REQUIRED = {
    "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id",
    "egfr_mask", "her2_mask",
}
OUTER_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}
INNER_FRACTIONS = {"fit": 0.6, "calibration": 0.2, "threshold": 0.2}
POLICY = "M4.0-morgan2-2048-chiral-scaffold-union-tanimoto-components-v1"


@dataclass(frozen=True)
class Molecule:
    sid: str
    smiles: str
    scaffold: str
    egfr: int
    her2: int


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        x, y = self.find(x), self.find(y)
        if x == y:
            return
        if self.size[x] < self.size[y]:
            x, y = y, x
        self.parent[y] = x
        self.size[x] += self.size[y]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_molecules(path: Path, expected_sha256: str | None = EXPECTED_M2_SHA256,
                   expected_n: int | None = EXPECTED_M2_COUNT) -> tuple[Molecule, ...]:
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise ValueError("Unexpected curated dataset SHA-256: abort, do not reassign silently")
    records = []
    seen_ids = set()
    seen_smiles = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing fields: {sorted(REQUIRED - set(reader.fieldnames or []))}")
        for row in reader:
            # Deliberately never access row["egfr_pic50"] / row["her2_pic50"].
            sid, smiles, scaffold = (row[k].strip() for k in (
                "m18c_structure_id", "canonical_isomeric_smiles", "scaffold_group_id"))
            if not sid or not smiles or not scaffold or sid in seen_ids or smiles in seen_smiles:
                raise ValueError(f"Missing or duplicate molecule identity: {sid}")
            e, h = row["egfr_mask"], row["her2_mask"]
            if e not in {"0", "1"} or h not in {"0", "1"} or e == h == "0":
                raise ValueError(f"Invalid target masks: {sid}")
            seen_ids.add(sid)
            seen_smiles.add(smiles)
            records.append(Molecule(sid, smiles, scaffold, int(e), int(h)))
    if expected_n is not None and len(records) != expected_n:
        raise ValueError(f"Expected {expected_n} curated molecules; found {len(records)}")
    return tuple(records)


def fingerprints(records: tuple[Molecule, ...]):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                  includeChirality=True)
    fps = []
    for r in records:
        mol = Chem.MolFromSmiles(r.smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES: {r.sid}")
        fps.append(gen.GetFingerprint(mol))
    return fps


def components(records: tuple[Molecule, ...], fps, threshold: float):
    if not 0 < threshold <= 1:
        raise ValueError("Similarity threshold must be in (0, 1]")
    uf = UnionFind(len(records))
    first_scaffold: dict[str, int] = {}
    for i, r in enumerate(records):
        prior = first_scaffold.setdefault(r.scaffold, i)
        uf.union(prior, i)
    similarity_edges = 0
    for i, fp in enumerate(fps):
        for j, similarity in enumerate(DataStructs.BulkTanimotoSimilarity(fp, fps[i + 1:]), i + 1):
            if similarity >= threshold:
                uf.union(i, j)
                similarity_edges += 1
    buckets = defaultdict(list)
    for i, r in enumerate(records):
        buckets[uf.find(i)].append(i)
    # Stable IDs independent of union-find root or CSV input row order.
    result = {}
    for members in buckets.values():
        signature = "\n".join(sorted(records[i].sid for i in members))
        cid = "SIM-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:20]
        for i in members:
            result[records[i].sid] = cid
    if len(set(result.values())) != len(buckets):
        raise ValueError("Unexpected component hash collision")
    return result, similarity_edges


def group_stats(records: tuple[Molecule, ...], by_id: dict[str, str]):
    stats = defaultdict(lambda: Counter({"n": 0, "egfr": 0, "her2": 0, "paired": 0}))
    for row in records:
        c = stats[by_id[row.sid]]
        c["n"] += 1
        c["egfr"] += row.egfr
        c["her2"] += row.her2
        c["paired"] += row.egfr * row.her2
    return dict(stats)


def assign_balanced(groups: dict[str, Counter], fractions: dict[str, float], seed: int):
    if not groups or abs(sum(fractions.values()) - 1) > 1e-10:
        raise ValueError("Need groups and fractions summing to one")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda x: groups[x]["n"], reverse=True)
    stats = ("n", "egfr", "her2", "paired")
    totals = {key: sum(g[key] for g in groups.values()) for key in stats}
    targets = {role: {key: totals[key] * frac for key in stats}
               for role, frac in fractions.items()}
    current = {role: Counter() for role in fractions}
    # Counts and *mask availability* only; NEVER potency/activity values.
    weights = {"n": 4., "egfr": 1., "her2": 1., "paired": 1.}
    mapping = {}
    for gid in keys:
        def cost(role, gid=gid):
            return sum(weights[k] * (
                (current[role][k] + groups[gid][k] - targets[role][k]) ** 2
                - (current[role][k] - targets[role][k]) ** 2
            ) / max(targets[role][k], 1) for k in stats)
        best_role = min(fractions, key=lambda role: (cost(role), list(fractions).index(role)))
        current[best_role].update(groups[gid])
        mapping[gid] = best_role
    if any(current[role]["n"] == 0 for role in fractions):
        raise ValueError("At least one role is empty: cluster topology is infeasible")
    return mapping, current


def create_partition(records, by_id, seed: int):
    all_groups = group_stats(records, by_id)
    outer_map, outer_counts = assign_balanced(all_groups, OUTER_FRACTIONS, seed)
    train_groups = {g: c for g, c in all_groups.items() if outer_map[g] == "train"}
    inner_map, inner_counts = assign_balanced(train_groups, INNER_FRACTIONS, seed + 1)
    assigned = {}
    for r in records:
        group = by_id[r.sid]
        assigned[r.sid] = (outer_map[group], inner_map[group] if outer_map[group] == "train" else "")
    # Verify all original scaffold groups and all similarity components are role-disjoint.
    seen_scaffolds = {}
    seen_components = {}
    for r in records:
        role = assigned[r.sid]
        for index, key in ((seen_scaffolds, r.scaffold), (seen_components, by_id[r.sid])):
            if key in index and index[key] != role:
                raise AssertionError(f"Partition leakage for {key}: {index[key]} vs {role}")
            index[key] = role
    return assigned, outer_counts, inner_counts


def cross_partition_similarity(records, fps, assigned):
    """Independent O(n^2) max-cross-role fingerprint audit; finite-memory streaming."""
    groups = [(assigned[r.sid][1] or assigned[r.sid][0]) for r in records]
    max_sim = -1.0
    for i, fp in enumerate(fps):
        for j, value in enumerate(DataStructs.BulkTanimotoSimilarity(fp, fps[i + 1:]), i + 1):
            if groups[i] != groups[j] and value > max_sim:
                max_sim = value
    return max_sim


def dump_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/interim/M2_1_scaffold_split_molecules.csv"))
    parser.add_argument("--threshold", type=float, required=True,
                        help="Predeclared Tanimoto cutoff. Any pair >= cutoff must remain together.")
    parser.add_argument("--seed", type=int, default=714)
    parser.add_argument("--max-largest-fraction", type=float, default=0.20,
                        help="Refuse split when a giant component exceeds this fraction.")
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--split", action="store_true",
                        help="Create outer+inner role manifests after chemistry-only feasibility audit.")
    parser.add_argument("--verify-pairs", action="store_true",
                        help="Independently rescan all pairs and verify cross-role similarity < cutoff.")
    args = parser.parse_args(argv)
    records = read_molecules(args.dataset)
    fps = fingerprints(records)
    component_ids, n_edges = components(records, fps, args.threshold)
    groups = group_stats(records, component_ids)
    sizes = sorted((g["n"] for g in groups.values()), reverse=True)
    share = sizes[0] / len(records)
    result = {
        "policy": POLICY, "status": "feasibility_only_not_frozen",
        "dataset_sha256": file_sha256(args.dataset),
        "rdkit_version": rdBase.rdkitVersion,
        "molecules": len(records), "original_scaffolds": len({r.scaffold for r in records}),
        "similarity_groups": len(groups), "tanimoto_threshold": args.threshold,
        "similarity_edges_above_cutoff": n_edges,
        "largest_group_molecules": sizes[0], "largest_group_fraction": share,
        "top_10_component_sizes": sizes[:10],
        "uses_potency_for_grouping_or_assignment": False,
        "old_m3_test_is_consumed": True,
    }
    if args.split:
        if share > args.max_largest_fraction:
            dump_json(args.out_prefix.with_suffix(".json"), result | {"status":"refused_giant_component"})
            raise ValueError("Giant similarity component: inspect audit and choose a chemistry-based cutoff before freezing")
        assigned, outer_stats, inner_stats = create_partition(records, component_ids, args.seed)
        if args.verify_pairs:
            max_similarity = cross_partition_similarity(records, fps, assigned)
            if max_similarity >= args.threshold:
                raise AssertionError("Cross-role similarity leakage detected")
            result["maximum_cross_role_tanimoto"] = max_similarity
            result["cross_role_tanimoto_below_cutoff"] = True
        manifest = args.out_prefix.with_suffix(".csv")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "m18c_structure_id", "original_scaffold_group_id", "similarity_group_id",
                "outer_role", "development_role", "egfr_mask", "her2_mask",
            ], lineterminator="\n")
            writer.writeheader()
            for r in sorted(records, key=lambda x: x.sid):
                outer, inner = assigned[r.sid]
                writer.writerow({
                    "m18c_structure_id": r.sid, "original_scaffold_group_id": r.scaffold,
                    "similarity_group_id": component_ids[r.sid], "outer_role": outer,
                    "development_role": inner, "egfr_mask": r.egfr, "her2_mask": r.her2,
                })
        result.update(status="candidate_needs_review_and_freeze", seed=args.seed,
                      manifest_sha256=file_sha256(manifest),
                      outer_counts={k:dict(v) for k,v in outer_stats.items()},
                      inner_train_counts={k:dict(v) for k,v in inner_stats.items()})
    dump_json(args.out_prefix.with_suffix(".json"), result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
