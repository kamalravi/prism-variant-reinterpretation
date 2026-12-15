#!/usr/bin/env python3
"""Per-subreddit totals from Arctic Shift subreddit metadata (about one call each, no full pull).

Supports Section "The PRISM Corpus" and "Setting 2: Real data", "Concentrated in specialist communities".
Reports subscribers (community size), num_posts (true total posts), num_comments, and earliest_post
(start of the date range). Distinct posting authors are not in the metadata and need a full pull
(see verify_subreddits.py for a sampled estimate).

Usage: venv-prism/bin/python scripts/v3/subreddit_metadata.py
"""
import json, pathlib, sys, time
from datetime import datetime, timezone
import requests, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
EP = "https://arctic-shift.photon-reddit.com/api/subreddits/search"
H = {"User-Agent": "prism-genetics-research/0.1 (academic)"}


def meta(sub):
    for _ in range(4):
        r = requests.get(EP, params={"subreddit": sub}, headers=H, timeout=40)
        if r.status_code == 200:
            d = (r.json() or {}).get("data") or []
            row = next((x for x in d if (x.get("display_name") or "").lower() == sub.lower()), d[0] if d else None)
            return row
        if r.status_code == 429:
            time.sleep(5); continue
        time.sleep(1)
    return None


def yr(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m") if ts else "?"


def main():
    cfg = yaml.safe_load(open(ROOT / "config/settings.yaml"))
    subs = cfg["scraper"]["platforms"]["reddit"]["subreddits"]
    rows = []
    for s in subs:
        m = meta(s) or {}
        mt = m.get("_meta", {}) or {}
        rows.append({"subreddit": s, "subscribers": m.get("subscribers"),
                     "num_posts": mt.get("num_posts"), "num_comments": mt.get("num_comments"),
                     "earliest_post": mt.get("earliest_post")})
        time.sleep(0.3)
    rows.sort(key=lambda r: r["num_posts"] or 0)
    (ROOT / "eval/v3/subreddit_metadata.json").write_text(json.dumps(rows, indent=2))

    print(f"{'subreddit':22} {'subscribers':>12} {'total_posts':>12} {'comments':>11} {'since':>8}  flag")
    print("-" * 78)
    tot_posts = 0
    for r in rows:
        np = r["num_posts"] or 0
        tot_posts += np
        flag = "  >2M ***" if np > 2_000_000 else ""
        sub = f"{r['subscribers']:,}" if r["subscribers"] is not None else "?"
        print(f"{r['subreddit']:22} {sub:>12} {np:>12,} {(r['num_comments'] or 0):>11,} {yr(r['earliest_post']):>8}{flag}")
    print("-" * 78)
    print(f"{'TOTAL (32 subs)':22} {'':>12} {tot_posts:>12,} posts")
    big = [r['subreddit'] for r in rows if (r['num_posts'] or 0) > 2_000_000]
    print(f"\nsubs over 2M (abort threshold): {big}")
    print(f"est. full-pull time @ ~30k posts/min: {round(tot_posts/30000/60,1)} h serial")
    print(f"est. disk @ ~1MB/1000 posts (.jsonl): {round(tot_posts/1000,0):.0f} MB (~{round(tot_posts/1e9*1000,1)} GB) + DB")
    print("\nwrote eval/v3/subreddit_metadata.json")
    print("NOTE: distinct POSTING authors is not in metadata -> comes from the pull; subscribers = community size.")


if __name__ == "__main__":
    main()
