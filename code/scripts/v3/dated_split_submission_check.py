"""Pre-existing disagreement vs a newer submission, for the 123 outreach candidates.

Checks whether the pipeline's "before" submission already disagreed with other submissions at the test date,
or only with a newer submission. Supports "Experiments and Results", Setting 2: Real data, "Real pool" and
"Dated split".

The pipeline's as-of ("before") label is the bucket of the single most recent submission (SCV) dated on or
before the test date (clinvar_lookup.asof_bucket); the "after" label is the current ClinVar aggregate. So a
variant whose submitters already disagreed at the test date can register as a change. This script re-fetches
each candidate's VCV record and classifies the candidate by the SCVs on record:

  pre_existing : 2+ distinct buckets among SCVs dated on or before the test date (submitters already disagreed)
  new_after    : at most 1 bucket before the test date, and a different bucket submitted after it
  unexplained  : neither (e.g. revisions overwrote history, or no SCV dated before the test date)

Two date fields are reported:
  created   : ClinicalAssertion DateCreated, when the SCV entered ClinVar (what ClinVar showed at the date)
  evaluated : Classification DateLastEvaluated, the field the pipeline's anchor uses
Only SCVs created on or before the run date count as "after", so later ClinVar additions are excluded.
Caveat: a revised SCV keeps only its current classification, so earlier versions are not visible.

Usage: python scripts/v3/dated_split_submission_check.py"""
import json
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v3"))
from clinvar_lookup import SLEEP, _lenient_bucket, efetch_vcv  # noqa: E402

DB = Path("runs/RealDataArcticShift_e2e_step2.db")
CACHE = ROOT / "runs/revision/dated_split_submission_check_vcv"
OUT = ROOT / "eval/v3/revision/dated_split_submission_check.json"
OUT_CSV = ROOT / "eval/v3/revision/dated_split_submission_check.csv"
RESOLVED = ("confirmed", "resolved_unverified")


def d(s):
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d")
    except (TypeError, ValueError):
        return None


def scvs(xml_text):
    """[(created, evaluated, bucket)] for each germline SCV with a usable bucket."""
    out = []
    for ca in (el for el in ET.fromstring(xml_text).iter() if el.tag.endswith("ClinicalAssertion")):
        created = d(ca.get("DateCreated") or ca.get("SubmissionDate"))
        for cls in ca.iter():
            if cls.tag.endswith("Classification"):
                g = next(((ch.text or "").strip() for ch in cls.iter()
                          if ch.tag.endswith("GermlineClassification")), None)
                b = _lenient_bucket(g)
                if b:
                    out.append((created, d(cls.get("DateLastEvaluated")), b))
                break
    return out


def classify(rows, as_of, run_date, idx):
    before = {r[2] for r in rows if r[idx] and r[idx] <= as_of}
    after = {r[2] for r in rows if r[idx] and as_of < r[idx] and (r[0] is None or r[0] <= run_date)}
    if len(before) >= 2:
        return "pre_existing"
    if after - before:
        return "new_after"
    return "unexplained"


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    cand = con.execute("""SELECT b.post_id, b.clinvar_id, b.historical_bucket, b.current_bucket, b.as_of_date, b.ts
                          FROM pipeline_branch2 b JOIN raw_posts r ON r.id=b.post_id
                          WHERE r.source_set='real' AND b.clinvar_status IN (?,?)
                            AND b.historical_bucket IS NOT NULL AND b.current_bucket IS NOT NULL
                            AND b.historical_bucket != b.current_bucket""", RESOLVED).fetchall()
    print(f"{len(cand)} candidates", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid, vid, hist, cur, as_of, ts in cand:
        f = CACHE / f"{vid}.xml"
        if not f.exists():
            f.write_text(efetch_vcv(vid))
            time.sleep(SLEEP)
        s = scvs(f.read_text())
        a, run_date = d(as_of), d(ts) or datetime(2026, 7, 31)
        rows.append({"post_id": pid, "clinvar_id": vid, "from": hist, "to": cur, "as_of": as_of[:10],
                     "n_scv": len(s),
                     "created": classify(s, a, run_date, 0), "evaluated": classify(s, a, run_date, 1)})
    res = {"n": len(rows), "fetched": datetime.now().strftime("%Y-%m-%d"), "by_target": {}}
    for grp, sub in (("all", rows), ("to_CONFLICTING", [r for r in rows if r["to"] == "CONFLICTING"]),
                     ("not_to_CONFLICTING", [r for r in rows if r["to"] != "CONFLICTING"])):
        res["by_target"][grp] = {"n": len(sub), "created": dict(Counter(r["created"] for r in sub)),
                                 "evaluated": dict(Counter(r["evaluated"] for r in sub))}
    res["to_CONFLICTING_by_from"] = {
        fr: dict(Counter(r["created"] for r in rows if r["to"] == "CONFLICTING" and r["from"] == fr))
        for fr in sorted({r["from"] for r in rows if r["to"] == "CONFLICTING"})}
    OUT.write_text(json.dumps(res, indent=2))
    with OUT_CSV.open("w") as fh:
        fh.write(",".join(rows[0]) + "\n")
        for r in rows:
            fh.write(",".join(str(v) for v in r.values()) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
