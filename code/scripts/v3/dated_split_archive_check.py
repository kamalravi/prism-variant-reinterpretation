"""Archived-release check of the 123 outreach candidates.

Compares each candidate with ClinVar's archived monthly release at the test date.
Supports "Experiments and Results", Setting 2: Real data, "Dated split".

For each candidate, read ClinVar's aggregate classification at the test date from the NCBI monthly archive
(pub/clinvar/tab_delimited/archive/YYYY/variant_summary_YYYY-MM.txt.gz) and compare it with the current
aggregate the pipeline used (current_bucket). Release choice: the release of the test month when the test
date falls on or after day 10 (monthly releases appear in the first week), else the previous month's.

  real_change    : archived aggregate at the test date != current aggregate
  no_change      : archived aggregate == current aggregate (the pipeline's "change" came from comparing one
                   submission against the aggregate)
  not_in_release : variant absent from that release (not yet in ClinVar, or no mapped significance)

Files are streamed and filtered by VariationID; nothing large is kept. Results are cached per release.
Releases before mid-2017 have no VariationID column; for those the match is by AlleleID, mapped from the
newer releases ({VariationID: [ClinicalSignificance, AlleleID]} is cached per release).

Usage: python scripts/v3/dated_split_archive_check.py [--workers 3]
Output: eval/v3/revision/dated_split_archive_check.csv"""
import argparse
import csv
import gzip
import json
import sqlite3
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v3"))
from clinvar_lookup import _lenient_bucket  # noqa: E402

DB = Path("runs/RealDataArcticShift_e2e_step2.db")
CACHE = ROOT / "runs/revision/anchor_archive"
OUT = ROOT / "eval/v3/revision/dated_split_archive_check.json"
OUT_CSV = ROOT / "eval/v3/revision/dated_split_archive_check.csv"
BASE = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited"
RESOLVED = ("confirmed", "resolved_unverified")


def release_for(as_of):
    y, m = as_of.year, as_of.month
    if as_of.day < 10:
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return f"{y:04d}-{m:02d}"


def url_for(rel):
    y = int(rel[:4])
    # the archive root holds the most recent ~2 years; older ones sit in per-year folders
    return [f"{BASE}/archive/variant_summary_{rel}.txt.gz", f"{BASE}/archive/{y}/variant_summary_{rel}.txt.gz"]


def fetch_release(rel, ids, allele_of=None):
    f = CACHE / f"{rel}.json"
    if f.exists():
        return rel, json.loads(f.read_text())
    last = None
    for u in [u for _ in range(4) for u in url_for(rel)]:  # 4 rounds: NCBI returns transient 503s
        if last is not None and "404" not in str(last):
            time.sleep(30)
        try:
            found = {}
            with urllib.request.urlopen(u, timeout=120) as r, gzip.open(r, "rt", errors="replace") as g:
                head = next(g).lstrip("#").rstrip("\n").split("\t")
                ia, ic = head.index("AlleleID"), head.index("ClinicalSignificance")
                iv = head.index("VariationID") if "VariationID" in head else None
                if iv is None and allele_of is None:
                    return rel, None  # retried after the newer releases supply the AlleleID map
                vid_of = {allele_of[v]: v for v in ids if allele_of and v in allele_of}
                for line in g:
                    p = line.rstrip("\n").split("\t")
                    v = p[iv] if iv is not None and len(p) > iv else vid_of.get(p[ia])
                    if v in ids and v not in found:
                        found[v] = [p[ic], p[ia]]
            f.write_text(json.dumps(found))
            print(f"  {rel}: {len(found)}/{len(ids)} found", flush=True)
            return rel, found
        except Exception as e:  # noqa: BLE001 (404 on the first path is expected for older releases)
            last = e
    raise RuntimeError(f"{rel}: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    cand = con.execute("""SELECT b.post_id, b.clinvar_id, b.historical_bucket, b.current_bucket, b.as_of_date
                          FROM pipeline_branch2 b JOIN raw_posts r ON r.id=b.post_id
                          WHERE r.source_set='real' AND b.clinvar_status IN (?,?)
                            AND b.historical_bucket IS NOT NULL AND b.current_bucket IS NOT NULL
                            AND b.historical_bucket != b.current_bucket""", RESOLVED).fetchall()
    CACHE.mkdir(parents=True, exist_ok=True)
    need = {}
    for _, vid, _, _, as_of in cand:
        need.setdefault(release_for(datetime.strptime(as_of[:10], "%Y-%m-%d")), set()).add(str(vid))
    print(f"{len(cand)} candidates, {len(need)} releases", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        got = dict(ex.map(lambda kv: fetch_release(*kv), sorted(need.items())))
    allele_of = {v: x[1] for rel_map in got.values() if rel_map for v, x in rel_map.items()}
    for rel in [r for r, m in got.items() if m is None]:
        got[rel] = fetch_release(rel, need[rel], allele_of)[1]
    rows = []
    for pid, vid, hist, cur, as_of in cand:
        rel = release_for(datetime.strptime(as_of[:10], "%Y-%m-%d"))
        raw = (got[rel].get(str(vid)) or [None])[0]
        agg = _lenient_bucket(raw) if raw else None
        status = "not_in_release" if agg is None else ("no_change" if agg == cur else "real_change")
        rows.append({"post_id": pid, "clinvar_id": vid, "as_of": as_of[:10], "release": rel,
                     "pipeline_from": hist, "aggregate_then": agg or "", "aggregate_then_raw": raw or "",
                     "current": cur, "status": status})
    res = {"n": len(rows), "n_releases": len(need), "run": datetime.now().strftime("%Y-%m-%d"), "groups": {}}
    for name, sub in (("all", rows), ("to_CONFLICTING", [r for r in rows if r["current"] == "CONFLICTING"]),
                      ("not_to_CONFLICTING", [r for r in rows if r["current"] != "CONFLICTING"])):
        res["groups"][name] = {"n": len(sub), "status": dict(Counter(r["status"] for r in sub)),
                               "real_change_transitions": dict(Counter(
                                   f"{r['aggregate_then']} -> {r['current']}" for r in sub
                                   if r["status"] == "real_change"))}
    OUT.write_text(json.dumps(res, indent=2))
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
