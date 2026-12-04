#!/usr/bin/env python3
"""
build_b2_master_db.py  (v2 — variant-centric, full dated history)
=================================================================
ONE script, BOTH original ClinVar files in, ONE full-fledged master DB out.
No intermediate JSON, no stale-file risk. Reproducible from source.

WHAT CHANGED FROM v1 (per 2026-06-03 decisions, docs/v3/b2_control_design.md §7):
  * STAGE 1 now keeps the FULL dated submission history per variant (a sorted
    timeline of (date, bucket)), NOT just the earliest. We need the whole history
    so the runtime pipeline can date-bracket: pick the historical classification
    in effect AT/just-before a patient's reference date.
  * STAGE 4b changed: drop a variant ONLY IF it NEVER varied — i.e. every
    submission in its history AND its current aggregate are the SAME bucket. Any
    variant that differs at ANY timepoint is kept (a wiggle-and-return like
    VUS->P/LP->VUS is a real reclassification for someone tested mid-window).
    (v1 wrongly dropped these because earliest==current.)
  * STAGE 4e gap is now the TOTAL SPAN of the history (earliest submission ->
    current aggregate) >= 3 years, so the variant has a clinically meaningful
    timeline. (Runtime still computes the bracketed gap per reference date.)
  * Conflicting is kept in full downstream (NO dedup) — keep-all decision
    (Cong + Paru, 2026-06-03). This builder never dedups.
  * historical_bucket/date are reported as the EARLIEST point for reference; the
    authoritative field is `history` (the full timeline). Downstream picks the
    historical anchor by date.

INPUTS  (original ClinVar downloads, in data/external/clinvar/):
    submission_summary.txt.gz   — dated per-submission germline classifications
    variant_summary.txt.gz      — per-variant CURRENT aggregate + stars + Name

OUTPUT:
    eval/v3/b2_master_db.json   — each row carries:
        variation_id, gene, rsid, hgvs_c, hgvs_p, name,
        history (full sorted [{date,bucket}] timeline), n_history_points,
        historical_bucket+date (earliest, for reference),
        current_bucket+date, current_stars+review_status,
        span_years, finding (earliest->current, for reference).

Run locally (the .gz files are large and not in any sandbox).
macOS note: Python's gzip reads .gz fine (ignore the zcat/gzcat quirk).
"""
from __future__ import annotations
import gzip
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

# ---------------------------------------------------------------- config
SUBMISSION = "data/external/clinvar/submission_summary.txt.gz"
VARIANT    = "data/external/clinvar/variant_summary.txt.gz"
OUT        = pathlib.Path("eval/v3/b2_master_db.json")
MIN_SPAN_YEARS = 3          # total history span gate (earliest sub -> current)

# 4-bucket map — the ONLY classifications we accept (doc §6.3/§8). Exact-match.
BUCKET = {
    "Pathogenic": "P+LP",
    "Likely pathogenic": "P+LP",
    "Pathogenic/Likely pathogenic": "P+LP",
    "Benign": "B+LB",
    "Likely benign": "B+LB",
    "Benign/Likely benign": "B+LB",
    "Uncertain significance": "VUS",
    "Conflicting classifications of pathogenicity": "CONFLICTING",
}

# ReviewStatus -> stars (ClinVar standard)
STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no classifications from unflagged records": 0,
}

# ClinVar Name -> gene / c. / p.   TRANSCRIPT(GENE):c.XXX (p.YYY)
NAME_RE = re.compile(
    r'^[^()]*\(([A-Za-z0-9\-]+)\)\s*:\s*(c\.[^\s(]+)(?:\s*\((p\.[^)]+)\))?'
)


# ---------------------------------------------------------------- helpers
def stars_of(review_status: str) -> int:
    return STARS.get((review_status or "").strip().lower(), 0)


def passes_star_gate(bucket: str, review_status: str) -> bool:
    if bucket == "CONFLICTING":
        return True
    return stars_of(review_status) >= 2


def parse_name(name: str):
    m = NAME_RE.match((name or "").strip())
    if not m:
        return None
    return {"gene": m.group(1), "hgvs_c": m.group(2), "hgvs_p": m.group(3)}


def parse_date(s: str):
    s = (s or "").strip()
    if not s or s == "-":
        return None
    for fmt in ("%b %d, %Y", "%Y-%m-%d", "%b %Y", "%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


SUB_COL = {"VariationID": 0, "ClinicalSignificance": 1, "DateLastEvaluated": 2}


# ---------------------------------------------------------------- main
def main():
    for p in (SUBMISSION, VARIANT):
        if not pathlib.Path(p).exists():
            sys.exit(f"missing {p} — run locally where the ClinVar files exist")

    # =========================================================== STAGE 1
    # submission_summary -> FULL dated history per variant.
    # A1 filter folded in: keep a submission only if its classification is in the
    # 4 buckets AND it has a parseable date (undated can't anchor a timepoint).
    print("STAGE 1: parsing submission_summary (full dated history per variant)...")
    hist_points: dict[str, list[tuple]] = defaultdict(list)
    s_rows = s_kept = 0
    s_unmapped = Counter()
    s_undated = 0
    with gzip.open(SUBMISSION, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) <= SUB_COL["DateLastEvaluated"]:
                continue
            s_rows += 1
            sig = f[SUB_COL["ClinicalSignificance"]].strip()
            bucket = BUCKET.get(sig)
            if bucket is None:
                s_unmapped[sig] += 1
                continue
            dt = parse_date(f[SUB_COL["DateLastEvaluated"]])
            if dt is None:
                s_undated += 1
                continue
            vid = f[SUB_COL["VariationID"]].strip()
            s_kept += 1
            hist_points[vid].append((dt, bucket))

    for vid in hist_points:
        hist_points[vid] = sorted(set(hist_points[vid]), key=lambda x: x[0])
    print(f"  rows scanned: {s_rows:,}; kept (4-bucket+dated): {s_kept:,}; "
          f"dropped undated: {s_undated:,}; unmapped sigs: {sum(s_unmapped.values()):,}")
    print(f"  variants with >=1 dated historical submission: {len(hist_points):,}")

    # =========================================================== STAGE 2
    print("STAGE 2: parsing variant_summary (current aggregate side)...")
    cur: dict[str, dict] = {}
    v_unmapped = Counter()
    with gzip.open(VARIANT, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").lstrip("#").split("\t")
        col = {n.strip(): i for i, n in enumerate(header)}
        need = ["VariationID", "ClinicalSignificance", "ReviewStatus",
                "LastEvaluated", "RS# (dbSNP)", "Name"]
        for n in need:
            if n not in col:
                sys.exit(f"variant_summary missing column {n!r}; got {list(col)[:40]}")
        maxc = max(col[n] for n in need)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) <= maxc:
                continue
            vid = f[col["VariationID"]].strip()
            if vid not in hist_points:
                continue
            sig = f[col["ClinicalSignificance"]].strip()
            bucket = BUCKET.get(sig)
            if bucket is None:
                v_unmapped[sig] += 1
            cur[vid] = {
                "bucket": bucket,
                "sig": sig,
                "review_status": f[col["ReviewStatus"]].strip(),
                "last_evaluated": f[col["LastEvaluated"]].strip(),
                "rsid": f[col["RS# (dbSNP)"]].strip(),
                "name": f[col["Name"]].strip(),
            }
    print(f"  variants with a current aggregate (and a historical side): {len(cur):,}")

    # =========================================================== STAGE 3-5
    print("STAGE 3-5: join + finding filters + completeness filters...")
    master = []
    drop = Counter()
    for vid, points in hist_points.items():
        c = cur.get(vid)
        # STAGE 3: current aggregate must exist
        if c is None:
            drop["3_no_current_in_variant_summary"] += 1
            continue
        # STAGE 4a: current aggregate must be a clean 4-bucket value
        cbucket = c["bucket"]
        if cbucket is None:
            drop["4a_current_unmapped_bucket"] += 1
            continue

        hist_buckets = {b for (_, b) in points}
        earliest_date, earliest_bucket = points[0]

        # STAGE 4b: drop ONLY IF the variant NEVER varied (all history + current
        # are the same single bucket). Any difference anywhere => keep.
        if len(hist_buckets) == 1 and cbucket in hist_buckets:
            drop["4b_never_varied"] += 1
            continue

        # STAGE 4c: current star gate (>=2 or conflicting)
        if not passes_star_gate(cbucket, c["review_status"]):
            drop["4c_failed_star_gate"] += 1
            continue

        # STAGE 4d: current aggregate must have a parseable date
        cdate = parse_date(c["last_evaluated"])
        if cdate is None:
            drop["4d_missing_current_date"] += 1
            continue

        # STAGE 4e: total history span (earliest sub -> current) >= 3y
        span = (cdate - earliest_date).days / 365.25
        if span < MIN_SPAN_YEARS:
            drop["4e_span_under_3y"] += 1
            continue

        # STAGE 5: completeness (full-fledged DB: no '-')
        if not c["rsid"] or c["rsid"] == "-":
            drop["5a_no_rsid"] += 1
            continue
        parsed = parse_name(c["name"])
        if parsed is None:
            drop["5b_name_unparseable"] += 1
            continue
        if not parsed["gene"] or parsed["gene"] == "-":
            drop["5c_no_gene"] += 1
            continue
        if not parsed["hgvs_c"]:
            drop["5d_no_hgvs_c"] += 1
            continue

        # PASSED ALL STAGES
        history = [{"date": d.strftime("%Y-%m-%d"), "bucket": b} for (d, b) in points]
        master.append({
            "variation_id": vid,
            "gene": parsed["gene"],
            "rsid": c["rsid"],
            "hgvs_c": parsed["hgvs_c"],
            "hgvs_p": parsed["hgvs_p"],
            "name": c["name"],
            "history": history,                 # authoritative timeline
            "n_history_points": len(history),
            "historical_bucket": earliest_bucket,
            "historical_date": earliest_date.strftime("%Y-%m-%d"),
            "current_bucket": cbucket,
            "current_sig": c["sig"],
            "current_review_status": c["review_status"],
            "current_stars": 1 if cbucket == "CONFLICTING" else stars_of(c["review_status"]),
            "current_date": cdate.strftime("%Y-%m-%d"),
            "span_years": round(span, 1),
            "finding": f"{earliest_bucket} -> {cbucket}",   # earliest->current, reference only
        })

    # =========================================================== STAGE 6
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(master, indent=2))

    print("\n" + "=" * 60)
    print(f"MASTER DB: {len(master):,} variants  ->  {OUT}")
    print("=" * 60)

    print("\ndrop counts by STAGE (a row must pass every stage):")
    for reason, n in sorted(drop.items()):
        print(f"  {reason:34} {n:,}")

    print("\nfinding (earliest->current) breakdown in master DB:")
    for t, n in Counter(m["finding"] for m in master).most_common():
        print(f"  {t:24} {n:,}")

    print("\ncurrent-bucket breakdown:")
    for b, n in Counter(m["current_bucket"] for m in master).most_common():
        print(f"  {b:14} {n:,}  ({n/max(len(master),1)*100:.1f}%)")

    multi = sum(1 for m in master if m["n_history_points"] > 1)
    print(f"\nvariants with >1 historical submission point: {multi:,} / {len(master):,}")
    lc = Counter(min(m["n_history_points"], 5) for m in master)
    print("history-length distribution:")
    for k in sorted(lc):
        label = f"{k}" if k < 5 else "5+"
        print(f"  {label:>3} point(s): {lc[k]:,}")

    genes = Counter(m["gene"] for m in master)
    print(f"\ndistinct genes: {len(genes):,}  (top 10:)")
    for g, n in genes.most_common(10):
        print(f"  {g:12} {n:,}")

    print(f"\nrows with a protein change (hgvs_p present): "
          f"{sum(1 for m in master if m['hgvs_p']):,} / {len(master):,}")

    big = [(s, n) for s, n in v_unmapped.items() if n >= 50]
    if big:
        print("\ncurrent-aggregate unmapped sigs with n>=50 (review):")
        for s, n in sorted(big, key=lambda kv: -kv[1])[:10]:
            print(f"  {n:>7,}  {s!r}")


if __name__ == "__main__":
    main()
