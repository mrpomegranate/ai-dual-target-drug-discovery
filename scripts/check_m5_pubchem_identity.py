"""OPTIONAL opt-in public-database identity lookup for M5.8 generated structures.

This tool sends generated SMILES to PubChem over the internet. It is deliberately
separate from the offline, provenance-gated RDKit characterization. Do NOT run
without verifying sharing/IP permissions. Absence is NOT proof of novelty.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib import error, parse, request

BASE = Path("reports/milestones")
URL = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastidentity/"
       "smiles/cids/JSON?identity_type=same_stereo_isotope")


def input_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"candidate_id", "canonical_isomeric_smiles"} <= set(reader.fieldnames or []):
            raise ValueError("Expected an M5.6 shortlist CSV with ID and canonical SMILES")
        rows = list(reader)
    if not rows or len({r["candidate_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated molecular identities")
    for row in rows:
        prefix = "BRICS1-" if row["candidate_id"].startswith("BRICS1-") else (
            "VAEFT1-" if row["candidate_id"].startswith("VAEFT1-") else "VAE1-")
        expected = prefix + hashlib.sha256(row["canonical_isomeric_smiles"].encode()).hexdigest()[:24]
        if row["candidate_id"] != expected:
            raise ValueError("Candidate ID/SMILES digest mismatch")
    return rows


def lookup(smiles: str, *, timeout_seconds: float = 20) -> dict:
    """Return structured evidence or an explicit network/HTTP failure."""
    data = parse.urlencode({"smiles": smiles}).encode("utf-8")
    req = request.Request(
        URL, data=data, method="POST",
        headers={"User-Agent": "AI-in-Cancer-M5.8-research/1.0",
                 "Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        cids = payload.get("IdentifierList", {}).get("CID", [])
        if not isinstance(cids, list):
            return {"identity_status": "invalid_provider_response", "pubchem_cids": "",
                    "http_status": 200, "detail": "CID field was not a list"}
        if cids:
            return {"identity_status": "pubchem_stereo_isotope_identity_match",
                    "pubchem_cids": ";".join(str(int(cid)) for cid in cids),
                    "http_status": 200, "detail": "Identity match; not proof of biological activity"}
        return {"identity_status": "no_identity_returned", "pubchem_cids": "",
                "http_status": 200, "detail": "Provider returned an empty CID list"}
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:350]
        if exc.code == 404 and ("NotFound" in body or "No CID" in body or "not found" in body.lower()):
            return {"identity_status": "no_identity_returned", "pubchem_cids": "",
                    "http_status": 404, "detail": "PubChem did not return a stereo/isotope identity"}
        return {"identity_status": "http_error", "pubchem_cids": "",
                "http_status": exc.code, "detail": body.replace("\n", " ")}
    except (OSError, TimeoutError, ValueError) as exc:
        return {"identity_status": "lookup_failed", "pubchem_cids": "",
                "http_status": "", "detail": type(exc).__name__}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shortlist", type=Path, default=BASE /
                   "M5_6_similarity_080_four_generator_comparison_provisional_diverse_shortlist.csv")
    p.add_argument("--out", type=Path, default=BASE / "M5_8_pubchem_identity_optional.csv")
    p.add_argument("--execute", action="store_true",
                   help="Explicitly authorize uploading generated SMILES to PubChem")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--delay-seconds", type=float, default=0.35)
    p.add_argument("--timeout-seconds", type=float, default=20)
    args = p.parse_args(argv)
    if not 1 <= args.limit <= 20 or args.delay_seconds < 0.25 or args.timeout_seconds <= 0:
        raise ValueError("M5.8 PubChem budget/delay/timeout are invalid")
    rows = input_rows(args.shortlist)
    if not args.execute:
        print(json.dumps({"status": "OPT_IN_REQUIRED_NO_NETWORK_REQUESTS",
                          "candidate_count": min(args.limit, len(rows)),
                          "provider": "PubChem PUG REST stereo/isotope identity",
                          "privacy": "Generated molecular structures would leave your computer",
                          "novelty_caveat": "No match is not proof that a compound is novel"}, indent=2))
        return 0
    if args.out.exists():
        raise FileExistsError("PubChem audit already exists; refusing overwrite")
    result = []
    for idx, row in enumerate(rows[:args.limit]):
        response = lookup(row["canonical_isomeric_smiles"], timeout_seconds=args.timeout_seconds)
        result.append({"candidate_id": row["candidate_id"],
                       "queried_at_utc": datetime.now(UTC).isoformat(),
                       "identity_type": "same_stereo_isotope", **response})
        if idx < min(args.limit, len(rows)) - 1:
            time.sleep(args.delay_seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(json.dumps({"status": "PUBCHEM_OPT_IN_IDENTITY_LOOKUPS_COMPLETE",
                      "file": str(args.out), "records": len(result),
                      "no_match_not_proof_of_novelty": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
