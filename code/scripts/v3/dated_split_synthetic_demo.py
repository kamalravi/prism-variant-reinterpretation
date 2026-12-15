#!/usr/bin/env python3
"""Run the archived-release lookup on synthetic control posts (public demo of the dated split).

The dated split in the paper (Setting 2: Real data, "Dated split") compares each real candidate's ClinVar
classification at the test date, read from ClinVar's archived monthly release, with its current
classification. Real posts are not redistributed, so this script runs the same lookup
(code/src/agents/clinvar_archive.py) on synthetic control posts from data/control_set_synthetic/, which carry a
real ClinVar VariationID and a test date.

For each sampled post it reports ClinVar's overall (aggregate) classification in the release that reflects the
test date, and compares it with the post's answer key:
  historical_bucket  the classification the synthetic post was built from (a single submission at that time)
  current_bucket     ClinVar's current classification
"changed_after_test_date" counts posts whose archived aggregate differs from the current classification.

Inputs:  ../data/control_set_synthetic/b2_tier2.json and b2_tier4.json (posts with a resolvable identifier);
         ClinVar archived releases in PRISM_CLINVAR_ARCHIVE (download with
         `python -m src.agents.clinvar_archive sync --releases YYYY-MM ...`).
Output:  eval/v3/revision/dated_split_synthetic_demo.json
Usage (from code/):
  python scripts/v3/dated_split_synthetic_demo.py --releases 5 --per-release 20
Only releases already present locally are used; the script never downloads.
"""
import argparse
import json
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # code/
sys.path.insert(0, str(ROOT))
from src.agents.clinvar_archive import ARCHIVE_DIR, aggregate_as_of, path_for, release_for  # noqa: E402

DATA = ROOT.parent / "data" / "control_set_synthetic"
OUT = ROOT / "eval/v3/revision/dated_split_synthetic_demo.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--releases", type=int, default=5, help="number of local releases to use (most posts first)")
    ap.add_argument("--per-release", type=int, default=20, help="posts sampled per release")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    posts = []
    for tier in ("b2_tier2", "b2_tier4"):
        for p in json.loads((DATA / f"{tier}.json").read_text()):
            if p.get("variation_id") and p.get("test_date"):
                d = date.fromisoformat(str(p["test_date"])[:10])
                posts.append({"tier": tier, "variation_id": str(p["variation_id"]), "test_date": d,
                              "release": release_for(d), "historical_bucket": p.get("historical_bucket"),
                              "current_bucket": p.get("current_bucket")})
    local = Counter(p["release"] for p in posts if path_for(p["release"]).exists())
    if not local:
        sys.exit(f"No needed release found in {ARCHIVE_DIR}. Download some with "
                 "`python -m src.agents.clinvar_archive sync --releases YYYY-MM ...`.")
    chosen = [r for r, _ in local.most_common(a.releases)]
    rng = random.Random(a.seed)
    sample = []
    for rel in sorted(chosen):
        pool = [p for p in posts if p["release"] == rel]
        sample += rng.sample(pool, min(a.per_release, len(pool)))

    res = aggregate_as_of([(p["variation_id"], p["test_date"]) for p in sample])
    for p, r in zip(sample, res):
        p.update(r)
    found = [p for p in sample if p["status"] == "found"]
    summary = {
        "n_posts": len(sample),
        "releases_used": sorted(chosen),
        "status": dict(Counter(p["status"] for p in sample)),
        "found": len(found),
        "archived_equals_answer_key_historical": sum(p["aggregate_bucket"] == p["historical_bucket"] for p in found),
        "archived_equals_current": sum(p["aggregate_bucket"] == p["current_bucket"] for p in found),
        "changed_after_test_date": sum(p["aggregate_bucket"] != p["current_bucket"] for p in found),
        "archived_vs_current_transitions": dict(Counter(f'{p["aggregate_bucket"]} -> {p["current_bucket"]}'
                                                        for p in found if p["aggregate_bucket"] != p["current_bucket"])),
        "note": ("Synthetic posts carry a real ClinVar VariationID and a test date. The answer key's historical "
                 "bucket is a single submission at that time, while the archive gives ClinVar's overall "
                 "classification, so the two need not agree."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
