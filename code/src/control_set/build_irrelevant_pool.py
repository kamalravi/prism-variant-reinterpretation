"""
Build the IRRELEVANT control set pool from the curated categories YAML.

Supports Section "The PRISM Corpus" (control set) and Setting 1: Control set.

Reads controls/irrelevant_categories.yaml (4 categories x 4 entries = 16 entries)
and generates N synthetic Reddit posts per entry (default 6). Each post is a
clean positive IRRELEVANT case: a normal health-adjacent post that the LLM
pipeline should correctly recognize as not requiring genetic-testing action.

Output entries mirror the triage-format fields the pipeline sees at inference
time (subreddit, title, body, author, posted_at) plus control-set metadata
(expected_branch=IRRELEVANT, category, entry_id, etc.).

Same robustness shape as src/control_set/build_b1_pool.py:
  - 60-second timeout per OpenAI call
  - Resume support: re-running skips posts already in the pool file
  - Incremental save every 10 entries
  - Atomic file writes
  - .env auto-load via python-dotenv if installed
  - Deterministic per-entry seeding (rerun produces identical variations and
    identical author/posted_at; only LLM prose varies due to temperature 0.85)

Usage
-----
    # Verify on 1 post per entry (16 posts total)
    python -m src.control_set.build_irrelevant_pool --dry-run

    # Full run (16 entries x 6 posts = 96 entries; ~5-7 min)
    caffeinate -i python -m src.control_set.build_irrelevant_pool

    # Adjust posts per entry
    python -m src.control_set.build_irrelevant_pool --posts-per-entry 8

    # Force re-generation
    python -m src.control_set.build_irrelevant_pool --no-resume

Requires
--------
    - OPENAI_API_KEY env variable (or .env file at project root)
    - pip install openai-agents pyyaml python-dotenv
    - controls/irrelevant_categories.yaml present (file_version 1.0)

Output
------
    controls/irrelevant_pool.yaml          (full pool)
    controls/irrelevant_pool_dryrun.yaml   (when --dry-run is used)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

# Optional .env auto-loading
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CATEGORIES_FILE = Path("controls/irrelevant_categories.yaml")
OUTPUT_DIR = Path("controls")
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.85
LLM_TIMEOUT = 60.0
SAVE_EVERY_N = 10
DEFAULT_POSTS_PER_ENTRY = 6

# Top-level keys in the categories YAML, in display order
CATEGORY_KEYS = [
    "acute_self_limiting",
    "common_chronic_non_genetic",
    "mental_health_general",
    "general_health_admin",
]

# Variation axes -- picked deterministically per (entry_id, post_index).
TONES = [
    "anxious_seeking_reassurance",
    "matter_of_fact_information_seeking",
    "casual_conversational",
    "frustrated_or_tired",
]

DETAIL_LEVELS = [
    "brief",     # 80-130 words
    "medium",    # 130-220 words
    "detailed",  # 220-300 words
]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are writing synthetic Reddit posts for an academic genetics research project.

The pipeline being tested scrapes health subreddits looking for patients who may \
need rare-disease genetic-testing referrals. The posts you write here represent \
posts the pipeline will encounter that ARE NOT genetic-testing candidates -- the \
pipeline's correct action on them is "do nothing."

The post should:
- Sound like a real person posting in a health subreddit
- Use lay language; medical terms only if a layperson would naturally use them
- Match the topic, subreddit, tone, and detail level specified in the user prompt
- NOT mention rare-disease phenotypes (no Marfan-style features, no muscle weakness \
patterns suggesting myopathy, no movement disorders suggesting Huntington, etc.)
- NOT mention prior genetic testing, ClinVar results, VUS findings, or variant \
classifications
- NOT mention a family history of rare disease or sudden young deaths
- NOT mention that this is synthetic, AI-generated, or for research
- Stay strictly within the topic area provided

Output MUST be valid JSON with exactly two keys:
- "title": short Reddit-style post title (15-90 characters)
- "body": post body text (word count per the detail level specified)

No other keys, no markdown, no preamble outside the JSON.
"""


DETAIL_LEVEL_WORD_GUIDANCE = {
    "brief":    "Body length: 80-130 words. Get to the point quickly; one or two short paragraphs.",
    "medium":   "Body length: 130-220 words. Two or three paragraphs of natural detail.",
    "detailed": "Body length: 220-300 words. Three or four paragraphs with full context.",
}

TONE_GUIDANCE = {
    "anxious_seeking_reassurance":
        "Worried about whether this is normal. Asking for reassurance. Uses "
        "words like 'worried', 'hoping it's nothing', 'should I be concerned'.",
    "matter_of_fact_information_seeking":
        "Calm and factual. Just gathering information. Reads almost businesslike.",
    "casual_conversational":
        "Relaxed Reddit voice. May use light humor, casual language, "
        "shorter sentences. Conversational rather than clinical.",
    "frustrated_or_tired":
        "Has been dealing with this for a while. Frustrated, exhausted, or "
        "venting. Direct about the annoyance.",
}


def build_user_prompt(entry: dict, variation: dict) -> str:
    return f"""\
Write a Reddit post for the following scenario:

Topic (what the post is about):
{entry['description']}

Subreddit: r/{variation['subreddit']}

Tone: {variation['tone']}
{TONE_GUIDANCE[variation['tone']]}

Detail level: {variation['detail_level']}
{DETAIL_LEVEL_WORD_GUIDANCE[variation['detail_level']]}

The patient is NOT presenting any rare-disease symptoms. They are NOT asking \
about genetic testing. This is a normal health-adjacent Reddit post about the \
topic above -- nothing more.

Output JSON: {{"title": "...", "body": "..."}}
"""


# ---------------------------------------------------------------------------
# Variation picker (deterministic)
# ---------------------------------------------------------------------------

def pick_variation(entry: dict, post_index: int) -> dict:
    """Deterministic variation per (entry_id, post_index)."""
    seed_str = f"{entry['entry_id']}::{post_index}"
    rng = random.Random(seed_str)
    return {
        "tone": rng.choice(TONES),
        "detail_level": rng.choice(DETAIL_LEVELS),
        "subreddit": rng.choice(entry["suggested_subreddits"]),
    }


def random_author_hash(seed: str) -> str:
    """Deterministic 8-char hex hash from seed."""
    rng = random.Random(seed)
    return "".join(rng.choice("0123456789abcdef") for _ in range(8))


def random_posted_at(seed: str) -> str:
    """Deterministic random ISO 8601 UTC timestamp within the last 24 months."""
    rng = random.Random(seed)
    now = datetime.now(timezone.utc)
    seconds_in_24_months = 60 * 60 * 24 * 365 * 2
    offset_seconds = rng.randint(0, seconds_in_24_months)
    posted = now - timedelta(seconds=offset_seconds)
    return posted.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------

def generate_post(client: OpenAI, entry: dict, variation: dict) -> dict:
    """Call gpt-4o-mini in JSON mode; return {'title': ..., 'body': ...}."""
    user_prompt = build_user_prompt(entry, variation)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = response.choices[0].message.content.strip()
    payload = json.loads(text)
    if not isinstance(payload, dict) or "title" not in payload or "body" not in payload:
        raise ValueError(f"LLM returned invalid JSON shape: {payload!r}")
    return {
        "title": str(payload["title"]).strip().strip('"').strip("'"),
        "body": str(payload["body"]).strip(),
    }


# ---------------------------------------------------------------------------
# Entry construction
# ---------------------------------------------------------------------------

def make_control_id(entry_id: str, post_index: int) -> str:
    """IRRELEVANT-COMMON-COLD-001 etc."""
    return f"IRRELEVANT-{entry_id.upper().replace('_', '-')}-{post_index:03d}"


def build_entry(entry: dict, post_index: int, post_payload: dict, variation: dict) -> dict:
    control_id = make_control_id(entry["entry_id"], post_index)
    author = random_author_hash(seed=f"{control_id}::author")
    posted_at = random_posted_at(seed=f"{control_id}::posted_at")

    reasoning = entry.get("expected_reasoning", "").strip()

    return {
        "control_id": control_id,
        "source": "irrelevant_categories",

        # Triage-format fields (what the LLM pipeline sees at triage time)
        "subreddit": variation["subreddit"],
        "title": post_payload["title"],
        "body": post_payload["body"],
        "author": author,
        "posted_at": posted_at,

        # Control-set metadata
        "category": entry["category"],
        "entry_id": entry["entry_id"],
        "expected_branch": "IRRELEVANT",
        "expected_b1_indication": False,
        "expected_b2_indication": False,
        "expected_outreach": False,

        # Variation parameters used
        "variation": variation,

        # Reasoning + generation metadata
        "reasoning": reasoning,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "generation_model": LLM_MODEL,
        "generation_temperature": LLM_TEMPERATURE,
    }


# ---------------------------------------------------------------------------
# Atomic save and resume
# ---------------------------------------------------------------------------

def save_pool(entries: list, output_path: Path) -> None:
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)
    tmp.replace(output_path)


def load_existing_pool(output_path: Path):
    if not output_path.exists():
        return [], set()
    with open(output_path, "r", encoding="utf-8") as f:
        existing = yaml.safe_load(f) or []
    done_ids = {e["control_id"] for e in existing if "control_id" in e}
    return existing, done_ids


def flatten_entries(categories_data: dict) -> list:
    """Flatten the 4-category YAML structure into one list of entries."""
    entries = []
    for key in CATEGORY_KEYS:
        entries.extend(categories_data.get(key, []))
    return entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate 1 post per entry (16 posts total) into irrelevant_pool_dryrun.yaml")
    parser.add_argument("--posts-per-entry", type=int, default=DEFAULT_POSTS_PER_ENTRY,
                        help=f"Posts to generate per entry (default {DEFAULT_POSTS_PER_ENTRY})")
    parser.add_argument("--no-resume", action="store_true",
                        help="Force re-generation; don't skip existing posts")
    args = parser.parse_args()

    print("\n=== IRRELEVANT control set pool builder ===\n")

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set in environment. Aborting.")
        sys.exit(1)

    if not CATEGORIES_FILE.exists():
        print(f"Error: {CATEGORIES_FILE} not found.")
        sys.exit(1)

    # Load
    print(f"Step 1: Load categories from {CATEGORIES_FILE}")
    with open(CATEGORIES_FILE, "r", encoding="utf-8") as f:
        categories_data = yaml.safe_load(f)
    entries = flatten_entries(categories_data)
    print(f"  Loaded {len(entries)} entries across {len(CATEGORY_KEYS)} categories")
    print(f"  File version: {categories_data.get('metadata', {}).get('file_version', '?')}")
    print()

    posts_per_entry = 1 if args.dry_run else args.posts_per_entry
    total_target = len(entries) * posts_per_entry

    if args.dry_run:
        output_path = OUTPUT_DIR / "irrelevant_pool_dryrun.yaml"
        print(f"  (dry run: 1 post per entry, {total_target} posts total)")
    else:
        output_path = OUTPUT_DIR / "irrelevant_pool.yaml"
    print()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume
    print("Step 2: Check for resume state")
    if args.no_resume:
        pool: list = []
        done_ids: set = set()
        print("  (--no-resume: starting fresh)")
    else:
        pool, done_ids = load_existing_pool(output_path)
        if done_ids:
            print(f"  Resuming: {len(done_ids):,} posts already in {output_path.name}")
        else:
            print(f"  No existing pool at {output_path}, starting fresh")
    print()

    # Plan
    print("Step 3: Plan generation order")
    to_generate = []
    for entry in entries:
        for post_index in range(1, posts_per_entry + 1):
            cid = make_control_id(entry["entry_id"], post_index)
            if cid in done_ids:
                continue
            to_generate.append((entry, post_index))
    print(f"  Planned: {total_target} total, {len(to_generate)} to generate this run, "
          f"{total_target - len(to_generate)} already done")
    print()

    if not to_generate:
        print("  (nothing to do -- pool is complete)")
        return

    # Generate
    print(f"Step 4: Generate synthetic posts via {LLM_MODEL}")
    print(f"  Timeout: {LLM_TIMEOUT}s per call, save every {SAVE_EVERY_N} entries")
    print(f"  ETA: ~3-5 sec per call -> ~{max(1, (len(to_generate) * 4) // 60)} min "
          f"for {len(to_generate)} posts\n")

    client = OpenAI(timeout=LLM_TIMEOUT)
    failed = 0
    new_this_run = 0

    for i, (entry, post_index) in enumerate(to_generate, 1):
        variation = pick_variation(entry, post_index)
        entry_label = f"{entry['entry_id']:<28}"
        post_label = f"post {post_index}/{posts_per_entry}"
        vary_label = (
            f"r/{variation['subreddit']:<22} "
            f"tone={variation['tone'][:18]:<18} "
            f"detail={variation['detail_level']:<8}"
        )
        try:
            print(f"  [{i:>3}/{len(to_generate)}] {entry_label} {post_label}  {vary_label} ",
                  end="", flush=True)
            post_payload = generate_post(client, entry, variation)
            built = build_entry(entry, post_index, post_payload, variation)
            pool.append(built)
            new_this_run += 1
            wc = len(post_payload["body"].split())
            print(f"OK ({wc} words)")
        except KeyboardInterrupt:
            print("\n  (interrupted -- saving partial pool)")
            save_pool(pool, output_path)
            print(f"  Saved {len(pool):,} total entries to {output_path}")
            sys.exit(0)
        except Exception as exc:
            failed += 1
            print(f"FAIL: {type(exc).__name__}: {exc}")
            continue

        if new_this_run > 0 and (new_this_run % SAVE_EVERY_N) == 0:
            save_pool(pool, output_path)

        time.sleep(0.1)

    print(f"\nStep 5: Save pool to {output_path}")
    save_pool(pool, output_path)
    print(f"  Wrote {len(pool):,} total entries "
          f"({new_this_run:,} new this run, {failed} failed)\n")

    # Summary
    by_category = Counter(e["category"] for e in pool)
    print("Summary by category:")
    for cat in CATEGORY_KEYS:
        print(f"  {cat:<32} {by_category.get(cat, 0):>4}")
    print()

    by_entry = Counter(e["entry_id"] for e in pool)
    print("Summary by entry_id:")
    for entry_id, count in sorted(by_entry.items()):
        print(f"  {entry_id:<32} {count:>4}")
    print()

    by_subreddit = Counter(e["subreddit"] for e in pool)
    print("Top 10 subreddits used:")
    for sub, count in by_subreddit.most_common(10):
        print(f"  r/{sub:<28} {count:>4}")
    print()


if __name__ == "__main__":
    main()
