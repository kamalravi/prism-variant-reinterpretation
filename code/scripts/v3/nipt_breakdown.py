"""NIPT (prenatal screening) breakdown of triage and Branch-2 outcomes.

Supports the extended version (arXiv:2611.07054).
Reproduces every NIPT number reported there from the run of record:
  - NIPT share of B2 posts (2,384 of 11,253)
  - B2 rate per category with and without r/NIPT (specialist genetics 6.30% vs 4.28%;
    general medical advice 0.10%), with 95% Wilson intervals
  - Branch-2 outcomes for NIPT B2 posts (share declined:not_actionable) and how many reach the
    123 outreach candidates (post IDs from dated_split_archive_check.csv)
  - NIPT posts in the 300-post dual-annotated pilot

Both DBs are opened read-only.
Usage: python scripts/v3/nipt_breakdown.py
"""
import csv
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v3"))
from gen_manuscript_tables import TAXONOMY, wilson  # noqa: E402

RUN_DB = Path("runs/RealDataArcticShift_e2e.db")
STEP2_DB = Path("runs/RealDataArcticShift_e2e_step2.db")
PILOT = ROOT / "data/evaluation/Evalcheckpoint1_gptmini/eval_batch1_300_gptmini_master.csv"
CANDIDATES = ROOT / "eval/v3/revision/dated_split_archive_check.csv"
OUT_JSON = ROOT / "eval/v3/revision/nipt_breakdown.json"
GROUP_OF = {s: g for g, subs in TAXONOMY for s in subs}


def ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def rate(b2, posts):
    lo, hi = wilson(b2, posts)
    return {"b2": b2, "posts": posts, "pct": round(100 * b2 / posts, 3), "ci95": [round(lo, 3), round(hi, 3)]}


def main():
    run = ro(RUN_DB)
    run_id = run.execute("SELECT run_id FROM pipeline_meta").fetchone()[0]
    per_sub = run.execute("""
        SELECT r.subreddit, COUNT(*), SUM(t.triage_branch='BRANCH_2')
        FROM pipeline_triage t JOIN raw_posts r ON t.post_id = r.id
        GROUP BY r.subreddit""").fetchall()
    tot = Counter()
    tot_no_nipt = Counter()
    for sub, posts, b2 in per_sub:
        g = GROUP_OF[sub]
        tot[(g, "posts")] += posts
        tot[(g, "b2")] += b2
        if sub != "NIPT":
            tot_no_nipt[(g, "posts")] += posts
            tot_no_nipt[(g, "b2")] += b2
    groups = [g for g, _ in TAXONOMY]
    nipt_posts, nipt_b2 = next((p, b) for s, p, b in per_sub if s == "NIPT")
    all_b2 = sum(b for _, _, b in per_sub)

    step2 = ro(STEP2_DB)
    findings = Counter(dict(step2.execute("""
        SELECT b.finding, COUNT(*) FROM pipeline_branch2 b JOIN raw_posts r ON b.post_id = r.id
        WHERE r.subreddit = 'NIPT' GROUP BY b.finding""").fetchall()))
    nipt_ids = {r[0] for r in step2.execute("SELECT id FROM raw_posts WHERE subreddit = 'NIPT'")}
    with open(CANDIDATES) as f:
        cand = [r["post_id"] for r in csv.DictReader(f)]
    with open(PILOT) as f:
        pilot_nipt = sum(r["subreddit"] == "NIPT" for r in csv.DictReader(f))

    n_b2 = sum(findings.values())
    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "nipt": {"posts": nipt_posts, "b2": nipt_b2, "share_of_all_b2_pct": round(100 * nipt_b2 / all_b2, 1),
                 "all_b2": all_b2},
        "b2_rate_by_category": {g: rate(tot[(g, "b2")], tot[(g, "posts")]) for g in groups},
        "b2_rate_by_category_without_nipt": {g: rate(tot_no_nipt[(g, "b2")], tot_no_nipt[(g, "posts")])
                                             for g in groups},
        "branch2_nipt": {
            "b2_posts": n_b2,
            "findings": dict(findings.most_common()),
            "not_actionable": findings["declined:not_actionable"],
            "not_actionable_pct": round(100 * findings["declined:not_actionable"] / n_b2, 1),
            "in_123_candidates": sum(p in nipt_ids for p in cand),
            "n_candidates": len(cand),
        },
        "pilot_nipt_posts": pilot_nipt,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
