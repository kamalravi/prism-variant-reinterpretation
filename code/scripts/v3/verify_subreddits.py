#!/usr/bin/env python3
"""Confirm each proposed subreddit exists and is active, and measure breadth (distinct users vs posts).

Supports Section "The PRISM Corpus" and "Setting 2: Real data", "Concentrated in specialist communities".
Breadth separates broad communities from a few frequent posters. For each subreddit the script pulls up
to about 1000 most-recent submissions (Arctic Shift /api/posts/search, fields=author,created_utc) and
reports posts sampled, distinct authors, and the time span the sample covers (a volume proxy: 1000 posts
in days vs years). A near-zero result indicates a wrong or inactive name.

Usage: venv-prism/bin/python scripts/v3/verify_subreddits.py
"""
import json, pathlib, sys, time
from datetime import datetime, timezone
import requests

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = "https://arctic-shift.photon-reddit.com/api/posts/search"
H = {"User-Agent": "prism-genetics-research/0.1 (academic; subreddit-verification)"}

# proposed set of subreddits
PROPOSED = {
    "B2": ["genetics", "ClinicalGenetics", "GeneticCounseling", "genomics", "BRCA", "23andme",
           "AncestryDNA", "NIPT"],
    "B1": ["RareDiseases", "raredisease", "undiagnosed", "mysterioushealth", "DiagnoseMe", "AskDocs",
           "ChronicIllness", "phenotypes", "childrenshospital", "POTS", "dysautonomia", "MCAS",
           "Autoimmune", "askneurology", "askCardiology", "medical_advice"],
    "both": ["EhlersDanlos", "Marfans", "Oncology", "MuscularDystrophy", "mito", "MyastheniaGravis",
             "Myositis", "MultipleSclerosis", "Epilepsy"],
}


def sample(sub):
    for attempt in range(4):
        r = requests.get(BASE, params={"subreddit": sub, "fields": "author,created_utc",
                                        "limit": "auto", "sort": "desc"}, headers=H, timeout=40)
        if r.status_code == 200:
            return r.json().get("data", []) or []
        if r.status_code == 429:
            time.sleep(min(float(r.headers.get("X-RateLimit-Reset", 5)) or 5, 30)); continue
        return None     # 4xx -> treat as not found
    return None


def main():
    out = []
    for tag, subs in PROPOSED.items():
        for s in subs:
            rows = sample(s)
            if rows is None:
                out.append({"subreddit": s, "tag": tag, "ok": False, "note": "HTTP error / not found"})
                print(f"  r/{s:20} {tag:5} -> ERROR/not found", flush=True); time.sleep(0.5); continue
            n = len(rows)
            authors = {r.get("author") for r in rows if r.get("author") and r.get("author") != "[deleted]"}
            ts = [r.get("created_utc") for r in rows if r.get("created_utc")]
            span_days = None
            if len(ts) >= 2:
                try:
                    hi, lo = max(ts), min(ts)
                    span_days = round((float(hi) - float(lo)) / 86400, 1)
                except Exception:
                    pass
            ok = n >= 20
            out.append({"subreddit": s, "tag": tag, "ok": ok, "posts_sampled": n,
                        "distinct_authors": len(authors), "sample_span_days": span_days})
            flag = "" if ok else "  <-- LOW/EMPTY: verify name"
            print(f"  r/{s:20} {tag:5} posts={n:>4} users={len(authors):>4} span={span_days}d{flag}", flush=True)
            time.sleep(0.5)
    (ROOT / "eval/v3/subreddit_verification.json").write_text(json.dumps(out, indent=2))
    bad = [o for o in out if not o.get("ok")]
    print(f"\nwrote eval/v3/subreddit_verification.json — {len(out)} checked, {len(bad)} flagged: "
          f"{[o['subreddit'] for o in bad]}")


if __name__ == "__main__":
    main()
