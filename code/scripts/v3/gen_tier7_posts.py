#!/usr/bin/env python3
"""
gen_tier7_posts.py
==================
Generate synthetic TIER-7 (no-identifier) B2 control posts.

Tier 7 = a B2 post with NO resolvable identifier (no rsID, gene, c./p., or
cytogenetic locus) — symptom/experience/abnormal-result/negative-test prose.
Tests the pipeline's ROUTING/HANDLING (recognise B2-but-unresolvable, do not
fabricate a finding), NOT finding-accuracy. Carries no finding.

METHOD (see docs/v3/b2_control_design.md §9):
  1. STYLE EXTRACTION — read the 43 real tier-7 posts; pull AGGREGATE stats only
     (length distribution, subreddit frequencies, situation-type tags). No copying.
  2. GENERATION — gpt-mini, seeded with the stats + a few ROTATING real examples,
     with a hard instruction to invent NEW specifics and never reproduce a real post.
  3. DEDUP (two-stage) — reject a generated post if it is too similar to (a) any of
     the 43 reals OR (b) any already-accepted generated post:
        stage 1: n-gram Jaccard overlap (lexical — catches literal/near-copies)
        stage 2: sentence-embedding cosine (semantic — catches reworded duplicates,
                 and internal repetition among the 1000 generated)
     This is a similarity-based near-duplicate FILTER, NOT a GAN.
  4. OUTPUT — full record schema: post_id (syn_b2_t7_####), created_utc, subreddit,
     title, full_text + answer-key fields (tier=7, finding=None, routing expectation).

USAGE:
  export OPENAI_API_KEY=...
  python gen_tier7_posts.py --n 30      # pilot: eyeball realism + calibrate thresholds
  python gen_tier7_posts.py --n 1000    # full reservoir -> BIG_tier7

Reads the 43 reals from controls/v3/source/b2_real_reference_set.csv (filtered to
tier-7 via eval/v3/b2_post_tiers.json). Run locally (needs OPENAI_API_KEY + the CSV).
"""
from __future__ import annotations
import argparse
import csv
import json
import pathlib
import random
import re
import statistics
import sys
import time
from collections import Counter

# ---- config ----
REF_CSV   = "controls/v3/source/b2_real_reference_set.csv"
TIERS     = "eval/v3/b2_post_tiers.json"
OUT       = pathlib.Path("eval/v3/tier7_synthetic.json")
MODEL     = "gpt-4o-mini"          # "gpt-mini"; change if your alias differs
NGRAM_N   = 3                      # n for n-gram Jaccard
JACCARD_MAX = 0.30                 # reject if >30% 3-gram overlap (calibrate on pilot)
COSINE_MAX  = 0.82                 # reject if embedding cosine >0.82 (calibrate on pilot)
# real-101 post-date window for created_utc (epoch). Approx 2023-01 .. 2026-05.
DATE_MIN  = 1672531200             # 2023-01-01
DATE_MAX  = 1748736000             # 2026-06-01


# ====================================================================== style
def load_real_tier7():
    """Return list of {post_id, subreddit, title, full_text} for the 43 reals."""
    tiers = json.loads(pathlib.Path(TIERS).read_text())
    posts = tiers if isinstance(tiers, list) else tiers.get("posts", tiers)
    t7_ids = {p["post_id"] for p in posts if str(p.get("tier", "")).startswith("7")}
    rows = {r["post_id"]: r for r in csv.DictReader(open(REF_CSV))}
    out = []
    for pid in t7_ids:
        r = rows.get(pid)
        if r:
            out.append({"post_id": pid, "subreddit": r.get("subreddit", ""),
                        "title": r.get("title", ""), "full_text": r.get("full_text", "")})
    return out


SITUATION_PATTERNS = {
    "abnormal_result":   re.compile(r"\babnormal|came back|flagged|positive\b", re.I),
    "negative_test":     re.compile(r"\bnegative|didn'?t (test|come) (positive|back)|nothing found|no (variant|mutation)\b", re.I),
    "wes_no_variant":    re.compile(r"\b(WES|WGS|exome|genome|panel|microarray)\b", re.I),
    "dont_remember":     re.compile(r"\b(don'?t (remember|recall)|not sure (what|which)|forgot)\b", re.I),
    "vus_no_details":    re.compile(r"\b(VUS|uncertain significance|variant of unknown)\b", re.I),
}


def extract_style(reals):
    """AGGREGATE stats only — safe to use, no content copied."""
    lengths = [len(r["full_text"].split()) for r in reals if r["full_text"]]
    subs = Counter(r["subreddit"] for r in reals if r["subreddit"])
    sit = Counter()
    for r in reals:
        txt = f"{r['title']} {r['full_text']}"
        for name, rx in SITUATION_PATTERNS.items():
            if rx.search(txt):
                sit[name] += 1
    return {
        "n_real": len(reals),
        "word_len_median": int(statistics.median(lengths)) if lengths else 120,
        "word_len_p25": int(statistics.quantiles(lengths, n=4)[0]) if len(lengths) > 3 else 60,
        "word_len_p75": int(statistics.quantiles(lengths, n=4)[2]) if len(lengths) > 3 else 220,
        "subreddit_freq": dict(subs.most_common()),
        "situation_types": dict(sit.most_common()),
    }


# ====================================================================== dedup
def ngrams(text, n=NGRAM_N):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return set(tuple(toks[i:i+n]) for i in range(len(toks) - n + 1))


def jaccard(a_grams, b_grams):
    if not a_grams or not b_grams:
        return 0.0
    return len(a_grams & b_grams) / len(a_grams | b_grams)


class Dedup:
    """Two-stage near-duplicate filter. Lexical (n-gram Jaccard) always on;
    semantic (embedding cosine) on if sentence-transformers is available."""
    def __init__(self, reals):
        self.real_grams = [ngrams(r["full_text"]) for r in reals]
        self.kept_grams = []
        self._emb = None
        self.real_vecs = self.kept_vecs = None
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            self._np = np
            self._emb = SentenceTransformer("all-MiniLM-L6-v2")
            self.real_vecs = self._emb.encode([r["full_text"] for r in reals],
                                              normalize_embeddings=True)
            self.kept_vecs = []
            print("  dedup: lexical + semantic (embeddings) active")
        except Exception as e:
            print(f"  dedup: lexical only (no embeddings: {e})")

    def is_duplicate(self, text):
        g = ngrams(text)
        # stage 1 — lexical, vs reals and vs already-kept
        for rg in self.real_grams:
            if jaccard(g, rg) > JACCARD_MAX:
                return "lexical_vs_real"
        for kg in self.kept_grams:
            if jaccard(g, kg) > JACCARD_MAX:
                return "lexical_vs_kept"
        # stage 2 — semantic
        if self._emb is not None:
            v = self._emb.encode([text], normalize_embeddings=True)[0]
            if len(self.real_vecs):
                if float(self._np.max(self.real_vecs @ v)) > COSINE_MAX:
                    return "semantic_vs_real"
            if len(self.kept_vecs):
                kv = self._np.vstack(self.kept_vecs)
                if float(self._np.max(kv @ v)) > COSINE_MAX:
                    return "semantic_vs_kept"
            self._pending_vec = v
        return None

    def accept(self, text):
        self.kept_grams.append(ngrams(text))
        if self._emb is not None:
            self.kept_vecs.append(self._pending_vec)


# ====================================================================== generate
# Steering axes — each generation call targets ONE cell across these, forcing the
# model out of its default "lost and anxious, seeking support" groove. This is the
# fix for semantic_vs_kept saturation AND the emotional monotony seen in the pilot.
WHO = ["myself", "my young child", "my teenage child", "my parent",
       "my sibling", "my partner", "myself (in my 20s)", "myself (in my 60s)"]
REGISTER = [
    "anxious and seeking reassurance",
    "frustrated and a bit angry at the healthcare system",
    "calm and clinical, just wanting facts",
    "terse — a short blunt post with one specific question",
    "overwhelmed, rambling, oversharing unrelated detail",
    "hopeful but confused",
    "exhausted after a long diagnostic odyssey",
    "matter-of-fact, mildly curious",
]
SHAPE = [
    "asks ONE specific concrete question",
    "tells a chronological story of how testing came about",
    "vents with little structure",
    "lists what they were told in a disorganised way",
    "is short (under 80 words)",
    "is longer and detailed (over 180 words)",
]


def build_prompt(style, examples, cell):
    ex_block = "\n\n".join(
        f"[example {i+1}, r/{e['subreddit']}]\nTitle: {e['title']}\n{e['full_text'][:400]}"
        for i, e in enumerate(examples)
    )
    return f"""You are generating ONE realistic Reddit post for a research control set.

The post is from a person who HAS had genetic testing and received some result,
but the post does NOT name any specific gene, variant, rsID, c./p. notation, or
chromosomal location. It is vague about the genetic detail — the way real patients
often are.

WRITE THIS SPECIFIC POST (do not drift to a generic version):
- situation: {cell['situation']}
- the post is about: {cell['who']}
- emotional register: {cell['register']}
- post shape: {cell['shape']}
- subreddit: r/{cell['subreddit']}

STYLE: real patient voice — informal, sometimes messy punctuation, occasional
typos, abrupt starts. Length appropriate to the shape above. NOT polished, NOT
clinical (unless the register says so). Avoid the cliché ending "has anyone else
been in a similar situation, any advice appreciated" — vary how it ends. Do NOT
start the post with "So," or "Hey everyone" or "Hi all" — vary the opening (jump
straight into the situation, a question, a detail, a feeling, etc.).

Real examples for STYLE ONLY — do NOT copy their wording, situations, or details:

{ex_block}

Write a NEW, original post matching the SPECIFIC parameters above. It must mention
having a genetic result/test but NAME NO gene/variant/rsID/locus.

Return ONLY a JSON object (no markdown):
{{"subreddit": "{cell['subreddit']}", "title": "<short post title>", "full_text": "<the post body>"}}"""


def call_gptmini(prompt):
    """OpenAI gpt-4o-mini call. Loads OPENAI_API_KEY via python-dotenv's
    load_dotenv() — the SAME proven pattern the rest of the repo uses
    (src/agents/outreach.py, branch1_phenotype.py). Do NOT hand-parse .env."""
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)   # .env WINS over any stale/placeholder shell export
    except Exception:
        pass
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not found (checked env + .env via load_dotenv)")
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You output only valid JSON objects."},
            {"role": "user", "content": prompt},
        ],
        temperature=1.0,          # high — we WANT diversity across 1000
        max_tokens=600,
        response_format={"type": "json_object"},   # force valid JSON (gpt-4o-mini supports this)
    )
    txt = resp.choices[0].message.content.strip()
    txt = re.sub(r"^```(json)?|```$", "", txt, flags=re.M).strip()
    return json.loads(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="how many posts to generate")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    random.seed(args.seed)

    reals = load_real_tier7()
    if not reals:
        sys.exit("no real tier-7 posts found — check REF_CSV / TIERS paths")
    style = extract_style(reals)
    print(f"loaded {len(reals)} real tier-7 posts")
    print(f"style: {json.dumps(style, indent=2)}")

    dedup = Dedup(reals)
    sub_choices = list(style["subreddit_freq"]) or ["ClinicalGenetics"]

    # weighted samplers from the real distribution (so the SET still resembles
    # reality), but each call targets a specific cell (so generation explores).
    sit_items = list(style["situation_types"].items()) or [("abnormal_result", 1)]
    sit_names = [s for s, _ in sit_items]
    sit_wts   = [w for _, w in sit_items]
    sub_items = list(style["subreddit_freq"].items()) or [("ClinicalGenetics", 1)]
    sub_names = [s for s, _ in sub_items]
    sub_wts   = [w for _, w in sub_items]

    def make_cell():
        return {
            "situation": random.choices(sit_names, weights=sit_wts)[0],
            "subreddit": random.choices(sub_names, weights=sub_wts)[0],
            "who":       random.choice(WHO),
            "register":  random.choice(REGISTER),
            "shape":     random.choice(SHAPE),
        }

    accepted, rejected = [], Counter()
    used_ids = set()
    opener_counts = Counter()
    attempts = 0
    max_attempts = args.n * 6          # steering lowers reject rate; headroom anyway
    while len(accepted) < args.n and attempts < max_attempts:
        attempts += 1
        examples = random.sample(reals, min(3, len(reals)))   # rotate examples
        cell = make_cell()
        try:
            post = call_gptmini(build_prompt(style, examples, cell))
        except Exception as e:
            rejected["gen_error"] += 1
            # show the FIRST few real errors so failures aren't silent
            if rejected["gen_error"] <= 3:
                import traceback
                print(f"  GEN_ERROR #{rejected['gen_error']}: {type(e).__name__}: {e}",
                      flush=True)
                traceback.print_exc()
            time.sleep(1)
            continue
        text = post.get("full_text", "")
        if not text or len(text.split()) < 20:
            rejected["too_short"] += 1
            continue
        dup = dedup.is_duplicate(text)
        if dup:
            rejected[dup] += 1
            continue
        # opener-variety cap: stop any single first word (e.g. "So") dominating —
        # it's an LLM tic that fingerprints the set. Reject if this opener already
        # exceeds 20% of the kept pile (only once we have enough kept to judge).
        # 20% prevents a fingerprint while allowing the mild natural clustering real
        # posts show; 15% was over-tuned and spiked the reject rate at scale.
        opener = (text.strip().split() or [""])[0].strip(".,!?").lower()
        if len(accepted) >= 7 and opener_counts[opener] / len(accepted) >= 0.20:
            rejected["opener_overused"] += 1
            continue
        dedup.accept(text)
        opener_counts[opener] += 1
        sub = (post.get("subreddit") or cell["subreddit"]).strip()
        sub = re.sub(r"^/?r/", "", sub, flags=re.I)   # strip any r/ the model added
        # Reddit-shaped random base-36 id (e.g. '1a4k9zp'); no tier/answer encoded.
        # File identity (tier7_synthetic.json) IS the answer key.
        while True:
            pid = "1" + "".join(random.choice("abcdefghijklmnopqrstuvwxyz0123456789")
                                for _ in range(6))
            if pid not in used_ids:
                used_ids.add(pid)
                break
        accepted.append({
            "post_id": pid,
            "created_utc": random.randint(DATE_MIN, DATE_MAX),
            "subreddit": sub,                          # bare name; UI/agent adds r/
            "title": post.get("title", ""),
            "full_text": text,
        })
        # progress feedback (so a slow API loop isn't silent)
        print(f"  [{len(accepted):>4}/{args.n}] accepted "
              f"(attempt {attempts}, rejected so far {sum(rejected.values())})",
              flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(accepted, indent=2))
    print(f"\naccepted {len(accepted)} / requested {args.n} "
          f"(attempts {attempts})")
    print("rejections:", dict(rejected))
    print(f"written to {OUT}")
    if accepted:
        print("\n--- sample ---")
        s = accepted[0]
        print(f"r/{s['subreddit']} | {s['title']}\n{s['full_text'][:300]}")


if __name__ == "__main__":
    main()
