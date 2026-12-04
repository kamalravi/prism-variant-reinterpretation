"""
Retrofit controls/b2_pool.yaml with the five triage-format fields that the LLM
pipeline consumes at inference time:

    subreddit   - deterministic pick from a small fixed list
    title       - LLM-generated from post_text (gpt-4o-mini)
    body        - copy of post_text (preserved for backward compat with anything
                  still reading post_text)
    author      - deterministic 8-char hex hash per control_id
    posted_at   - deterministic random ISO 8601 UTC timestamp per control_id

Existing fields (control_id, variant_id, gene, classifications, dates,
expected_branch=B2, expected_finding, expected_outreach, post_text, reasoning,
generated_at, generation_model, etc.) are preserved untouched.

Same robustness shape as the B1 builder:
  - 60-second timeout per LLM call
  - Resume support: re-running skips entries that already have `title` field
  - Atomic incremental save every 25 entries
  - .env auto-load via python-dotenv if installed
  - Ctrl-C saves partial progress before exit
  - Deterministic per-entry seeding (so a rerun with --no-resume produces
    identical author/posted_at/subreddit; only the LLM-generated title varies)

Usage
-----
    # Verify on 5 entries (one from each top-level finding class if possible)
    python -m src.control_set.retrofit_b2_triage_fields --dry-run

    # Full retrofit (1,351 entries, ~45-70 min, ~$0.10 in API cost)
    caffeinate -i python -m src.control_set.retrofit_b2_triage_fields

    # Force re-retrofit (ignores `title` field on existing entries)
    python -m src.control_set.retrofit_b2_triage_fields --no-resume

Output
------
    Modifies controls/b2_pool.yaml in place (after atomic write).
    Writes controls/b2_pool_dryrun.yaml when --dry-run is used.

The script does NOT touch post_text. `body` is added as a copy. If
build_b2_pool.py is ever updated to write `body` directly, this script
becomes redundant.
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

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

POOL_FILE = Path("controls/b2_pool.yaml")
DRYRUN_FILE = Path("controls/b2_pool_dryrun.yaml")
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.85       # raised from 0.7; titles were monocultural at 0.7
LLM_TIMEOUT = 60.0
SAVE_EVERY_N = 25
DRY_RUN_SAMPLE_SIZE = 5

# Subreddits where patients commonly post about variant results.
# All are real subs (verified plausibility, not strict existence check at runtime).
# Methodology doc flags subreddit accuracy as best-effort.
B2_SUBREDDITS = [
    "23andme",
    "Genetics",
    "AskDocs",
    "ClinicalGenetics",
    "RareDiseases",
    "geneticcounseling",
]

# ---------------------------------------------------------------------------
# Title-generation prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are generating Reddit post titles for synthetic patient posts about genetic \
variant results. The post body you'll see is a complete patient narrative; your \
job is to write a short, plausible Reddit-style title that fits it.

CRITICAL CONTEXT ABOUT THE SCENARIO:
The patient does NOT yet know whether their variant's classification has been \
updated, changed, or reclassified. They are POSTING to ask the community if \
there have been any updates. The title MUST reflect this uncertainty -- the \
patient is asking a question, not stating a finding.

Title requirements:
- Length: 15-90 characters
- Reddit-style: casual, direct, first-person if natural ("Question about...", \
"Help understanding...", "Anyone else dealing with...", "Confused about my...", \
"Wondering if anything has changed with my...")
- NOT clinical-textbook style
- DO NOT include the HGVS notation (no "NM_...", no "c.123A>G", no "p.Arg45His")
- DO NOT repeat the variant name verbatim
- DO NOT state or assert that the variant's classification has changed, been \
updated, or been reclassified. The patient doesn't know that yet. Phrases like \
"update from X to Y", "reclassification from X to Y", or "variant change" are \
FORBIDDEN -- they leak information the patient-narrator doesn't have.
- DO frame the title as a question, concern, or open-ended musing
- VARY YOUR OPENING. Do not always start with "Wondering if..." or any other \
single phrase. Reddit titles use many different openings -- mix it up.
- May reference the gene symbol naturally (e.g., "Question about my BRCA2 result") \
if the post emphasizes the gene
- No quotation marks wrapping the title
- No emoji
- No "[serious]" or other Reddit tag prefixes

Examples of GOOD titles for a reclassification scenario (note the variety of openings):
- "Old DICER1 result from 2021 -- should I check in again?"
- "Any updates on BRCA2 variants since a few years ago?"
- "My MLH1 result was uncertain back then, has anything new come out?"
- "Trying to make sense of an old genetic test"
- "Genetic test was 5 years ago -- worth revisiting?"
- "Confused about my old VWF result"
- "Anyone here had an old VUS reclassified later?"
- "Need advice on a genetic finding from a while back"

Examples of BAD titles (these LEAK the reclassification):
- "My BRCA2 variant changed from VUS to likely pathogenic"
- "DICER1 variant reclassification update"
- "Variant update from uncertain to pathogenic"

Output MUST be valid JSON with exactly one key:
- "title": the title string (15-90 characters)

No other keys, no markdown, no preamble.
"""


def build_title_user_prompt(entry: dict) -> str:
    return f"""\
Context (for YOUR reference only -- do NOT leak this into the title):
- Gene: {entry['gene']}
- Variant was originally classified as: {entry['historical_classification']}
- Variant is currently classified as: {entry['current_classification']}

The patient does NOT know about the reclassification. They are posting to ask \
the community if anything has changed since their original test.

Their post body:

\"\"\"
{entry['post_text']}
\"\"\"

Write a short Reddit-style title for this post. The title must reflect the \
patient's uncertainty (they are asking, not stating). Do not name the \
historical or current classification in the title.

Output JSON: {{"title": "..."}}
"""


# ---------------------------------------------------------------------------
# Deterministic field generators
# ---------------------------------------------------------------------------

def pick_subreddit(control_id: str) -> str:
    """Deterministic subreddit pick per control_id."""
    rng = random.Random(f"{control_id}::subreddit")
    return rng.choice(B2_SUBREDDITS)


def random_author_hash(control_id: str) -> str:
    """Deterministic 8-char hex hash from control_id (mimics anonymized Reddit author)."""
    rng = random.Random(f"{control_id}::author")
    return "".join(rng.choice("0123456789abcdef") for _ in range(8))


def random_posted_at(control_id: str) -> str:
    """Deterministic random ISO 8601 UTC timestamp within the last 24 months."""
    rng = random.Random(f"{control_id}::posted_at")
    now = datetime.now(timezone.utc)
    seconds_in_24_months = 60 * 60 * 24 * 365 * 2
    offset_seconds = rng.randint(0, seconds_in_24_months)
    posted = now - timedelta(seconds=offset_seconds)
    return posted.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Title generation
# ---------------------------------------------------------------------------

def generate_title(client: OpenAI, entry: dict) -> str:
    """Call gpt-4o-mini in JSON mode; return the title string."""
    user_prompt = build_title_user_prompt(entry)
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
    if not isinstance(payload, dict) or "title" not in payload:
        raise ValueError(f"LLM returned invalid JSON shape: {payload!r}")
    title = str(payload["title"]).strip().strip('"').strip("'")
    if not title:
        raise ValueError("LLM returned empty title")
    return title


# ---------------------------------------------------------------------------
# Atomic save
# ---------------------------------------------------------------------------

def save_pool(entries: list, output_path: Path) -> None:
    """Atomic write: dump to temp file, then rename."""
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)
    tmp.replace(output_path)


# ---------------------------------------------------------------------------
# Retrofit logic per entry
# ---------------------------------------------------------------------------

def retrofit_entry(entry: dict, title: str) -> dict:
    """Add the 5 triage-format fields to an entry, preserving all existing keys."""
    cid = entry["control_id"]
    entry["subreddit"] = pick_subreddit(cid)
    entry["title"] = title
    entry["body"] = entry["post_text"]
    entry["author"] = random_author_hash(cid)
    entry["posted_at"] = random_posted_at(cid)
    return entry


def needs_retrofit(entry: dict) -> bool:
    """Skip entries that already have the new fields (resume support)."""
    required = ("subreddit", "title", "body", "author", "posted_at")
    return any(k not in entry for k in required)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true",
                        help=f"Retrofit {DRY_RUN_SAMPLE_SIZE} entries into "
                             f"{DRYRUN_FILE.name} instead of modifying the full pool")
    parser.add_argument("--no-resume", action="store_true",
                        help="Force re-retrofit; ignore the title field on existing entries")
    args = parser.parse_args()

    print("\n=== B2 control set retrofit (triage-format fields) ===\n")

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set. Aborting.")
        sys.exit(1)

    if not POOL_FILE.exists():
        print(f"Error: {POOL_FILE} not found. Cannot proceed.")
        sys.exit(1)

    # Load
    print(f"Step 1: Load pool from {POOL_FILE}")
    with open(POOL_FILE, "r", encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []
    print(f"  Loaded {len(entries):,} entries")
    print()

    # Decide which entries to retrofit
    print("Step 2: Plan retrofit work")
    if args.dry_run:
        rng = random.Random("b2-retrofit-dryrun")
        # Sample one from each finding class if possible, else random
        by_finding = {}
        for e in entries:
            by_finding.setdefault(e.get("expected_finding", "unknown"), []).append(e)
        sampled = []
        for finding, group in by_finding.items():
            sampled.append(rng.choice(group))
        # Top up to DRY_RUN_SAMPLE_SIZE
        remaining = [e for e in entries if e not in sampled]
        while len(sampled) < DRY_RUN_SAMPLE_SIZE and remaining:
            pick = rng.choice(remaining)
            sampled.append(pick)
            remaining.remove(pick)
        to_retrofit = sampled
        output_path = DRYRUN_FILE
        print(f"  (dry run: retrofitting {len(to_retrofit)} sampled entries -> {DRYRUN_FILE.name})")
    else:
        if args.no_resume:
            to_retrofit = list(entries)
            print(f"  (--no-resume: retrofitting all {len(to_retrofit):,} entries)")
        else:
            to_retrofit = [e for e in entries if needs_retrofit(e)]
            done = len(entries) - len(to_retrofit)
            if done:
                print(f"  Resuming: {done:,} entries already retrofitted; "
                      f"{len(to_retrofit):,} to do")
            else:
                print(f"  No prior retrofit found; processing all {len(to_retrofit):,}")
        output_path = POOL_FILE
    print()

    if not to_retrofit:
        print("  (nothing to do -- all entries already have triage-format fields)")
        return

    # Determine what to iterate over and what to save.
    # - Dry run: deep-copy the sampled entries so retrofit modifications don't
    #   leak into the main `entries` list (which would mark them as already-done
    #   on a subsequent full run). Iterate AND save the deepcopies.
    # - Full run: iterate the to_retrofit references (which point into `entries`);
    #   modifications propagate to the main pool; save the full pool.
    if args.dry_run:
        import copy
        items_to_process = copy.deepcopy(to_retrofit)
        items_to_save = items_to_process
    else:
        items_to_process = to_retrofit
        items_to_save = entries

    # Generate
    print(f"Step 3: Generate titles via {LLM_MODEL} (temp {LLM_TEMPERATURE})")
    print(f"  Timeout: {LLM_TIMEOUT}s per call, save every {SAVE_EVERY_N} entries")
    eta_min = max(1, (len(to_retrofit) * 3) // 60)
    print(f"  ETA: ~{eta_min} min for {len(to_retrofit):,} entries\n")

    client = OpenAI(timeout=LLM_TIMEOUT)
    failed = 0
    new_this_run = 0

    for i, entry in enumerate(items_to_process, 1):
        cid = entry["control_id"]
        gene = entry.get("gene", "?")
        finding = entry.get("expected_finding", "?")
        label = f"{cid:<24} {gene:<10} {finding[:24]:<24}"
        try:
            print(f"  [{i:>4}/{len(to_retrofit):<4}] {label} ", end="", flush=True)
            title = generate_title(client, entry)
            retrofit_entry(entry, title)
            new_this_run += 1
            # Truncate title preview to fit on one line
            preview = title if len(title) <= 70 else title[:67] + "..."
            print(f"OK  '{preview}'")
        except KeyboardInterrupt:
            print("\n  (interrupted -- saving partial progress)")
            if not args.dry_run:
                save_pool(entries, output_path)
                print(f"  Saved partial pool to {output_path}")
            sys.exit(0)
        except Exception as exc:
            failed += 1
            print(f"FAIL: {type(exc).__name__}: {exc}")
            continue

        # Incremental save (main pool only; dry-run saves once at end)
        if not args.dry_run and new_this_run > 0 and (new_this_run % SAVE_EVERY_N) == 0:
            save_pool(entries, output_path)

    # Final save
    print(f"\nStep 4: Save to {output_path}")
    save_pool(items_to_save, output_path)
    print(f"  Wrote {len(items_to_save):,} entries "
          f"({new_this_run:,} retrofitted this run, {failed} failed)\n")

    # Summary
    if not args.dry_run:
        subreddit_counts = Counter(e.get("subreddit", "?") for e in entries)
        print("Subreddit distribution:")
        for sub, count in subreddit_counts.most_common():
            print(f"  r/{sub:<28} {count:>5}")
        print()

        retrofitted = sum(1 for e in entries if not needs_retrofit(e))
        print(f"Pool readiness: {retrofitted}/{len(entries)} entries have all triage-format fields")
        print()


if __name__ == "__main__":
    main()
