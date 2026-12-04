#!/usr/bin/env python3
"""
expand_subreddits.py — programmatic co-participation expansion of the subreddit set (the scriptable
equivalent of anvaka Sayit's co-subscription network, computed from Arctic Shift data).

Method:
  1. For each SEED subreddit -> top active AUTHORS (aggregate=author).
  2. For a bounded sample of those authors -> the OTHER subreddits they post in (aggregate=subreddit).
  3. Rank candidate subreddits by how many distinct seed-authors also participate there.
Output: a ranked candidate list (eval/v3/subreddit_expansion.json) for manual curation to ~25-40.

Polite: respects X-RateLimit-Remaining, sleeps, retries 429. No auth.
Usage:
  venv-prism/bin/python scripts/v3/expand_subreddits.py --probe          # one call, print raw shape
  venv-prism/bin/python scripts/v3/expand_subreddits.py                  # full run
"""
import argparse, collections, json, pathlib, sys, time
import requests

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = "https://arctic-shift.photon-reddit.com"
HEADERS = {"User-Agent": "prism-genetics-research/0.1 (academic; subreddit-selection)"}

# Focused B1 (undiagnosed) + B2 (variant-holder) cores as seeds; broad advice subs are NOT seeds
# (they'd pull in generic communities) but are kept in the final set regardless.
SEEDS = ["RareDiseases", "raredisease", "genetics", "ClinicalGenetics", "GeneticCounseling",
         "genomics", "phenotypes", "EhlersDanlos", "MarfanSyndrome", "BRCA", "undiagnosed"]

# generic/default mega-subs to exclude from candidates (co-participation noise)
STOP = {"AskReddit", "funny", "pics", "worldnews", "news", "videos", "gaming", "aww", "todayilearned",
        "movies", "Music", "memes", "teenagers", "politics", "explainlikeimfive", "mildlyinteresting",
        "gifs", "Showerthoughts", "interestingasfuck", "dankmemes", "wallstreetbets", "nba", "soccer",
        "facepalm", "PublicFreakout", "nottheonion", "tifu", "AmItheAsshole", "relationship_advice",
        "unpopularopinion", "WhitePeopleTwitter", "OldSchoolCool", "Damnthatsinteresting"}

AUTHORS_PER_SEED = 40
MAX_AUTHORS = 300
MIN_AUTHOR_COUNT = 2          # author must have >=2 posts in the seed to count as "active"


def get(path, params):
    for attempt in range(4):
        r = requests.get(BASE + path, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            rem = r.headers.get("X-RateLimit-Remaining")
            if rem is not None and rem.isdigit() and int(rem) < 3:
                time.sleep(2.0)
            return r.json()
        if r.status_code == 429:                       # transient: back off + retry
            time.sleep(min(float(r.headers.get("X-RateLimit-Reset", 5)) or 5, 30)); continue
        raise RuntimeError(f"{r.status_code} {r.text[:80]}")   # 422 etc: fail fast, skip
    raise RuntimeError(f"rate-limited: {path}")


def search(**params):
    params.setdefault("limit", "auto")
    return get("/api/posts/search", params).get("data", []) or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    if args.probe:
        print(json.dumps(search(subreddit="ClinicalGenetics", fields="author,subreddit", limit=5), indent=2)); return

    # 1. authors per seed (recent posts -> distinct authors)
    authors = collections.OrderedDict()
    for s in SEEDS:
        try:
            rows = search(subreddit=s, fields="author", limit="auto", sort="desc")
        except Exception as e:
            print(f"  seed {s}: {e}"); continue
        n = 0
        for r in rows:
            a = r.get("author")
            if a and a not in ("[deleted]", "AutoModerator") and not str(a).lower().endswith("bot"):
                authors.setdefault(a, 0); authors[a] += 1; n += 1
        print(f"seed r/{s}: {len(rows)} posts -> {n} authors", flush=True); time.sleep(0.6)
    sample = list(authors)[:MAX_AUTHORS]
    print(f"\n{len(authors)} distinct seed-authors; sampling {len(sample)}", flush=True)

    # 2. each author's other subreddits (recent posts) -> co-participation tally
    seedset = {s.lower() for s in SEEDS}
    cand_authors = collections.Counter()   # distinct seed-authors seen in each candidate sub
    cand_posts = collections.Counter()     # total posts contributed
    for i, a in enumerate(sample, 1):
        try:
            rows = search(author=a, fields="subreddit", limit=100, sort="desc")
        except Exception:
            continue
        subs = collections.Counter(r.get("subreddit") for r in rows if r.get("subreddit"))
        for sub, c in subs.items():
            if sub.lower() in seedset or sub in STOP:
                continue
            cand_authors[sub] += 1
            cand_posts[sub] += c
        if i % 25 == 0:
            print(f"  [{i}/{len(sample)}]", flush=True)
        time.sleep(0.6)

    ranked = sorted(cand_authors.items(), key=lambda kv: (-kv[1], -cand_posts[kv[0]]))
    out = {"seeds": SEEDS, "n_seed_authors": len(authors), "n_sampled": len(sample),
           "candidates": [{"subreddit": s, "seed_authors": n, "posts": cand_posts[s]} for s, n in ranked]}
    (ROOT / "eval/v3/subreddit_expansion.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote eval/v3/subreddit_expansion.json ({len(ranked)} candidates)")
    print("\nTOP 60 candidates by distinct seed-author overlap:")
    for s, n in ranked[:60]:
        print(f"  {n:3} authors  {cand_posts[s]:>7} posts  r/{s}")


if __name__ == "__main__":
    main()
