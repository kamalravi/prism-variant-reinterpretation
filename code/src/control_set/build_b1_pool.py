"""
Build the B1 control set pool from the curated rare-disease conditions YAML.

Supports Section "The PRISM Corpus" (control set) and Setting 1: Control set.

Reads controls/b1_conditions.yaml (12 positive controls) and generates
N synthetic Reddit posts per condition with varied family history / tone /
presentation hook / subreddit. Each post mirrors the triage-format fields
the LLM pipeline actually sees (subreddit, title, body, author, posted_at).

Saves the full pool to controls/b1_pool.yaml. Same robustness shape as the
B2 builder:
  - 60-second timeout per OpenAI call (fails fast on hung connections)
  - Resume support: re-running skips entries already in the pool file
  - Incremental save every 10 entries
  - Atomic file writes (no corruption mid-write)
  - .env auto-load via python-dotenv if installed
  - Deterministic per-entry seeding so reruns produce identical variations

Usage
-----
    # Verify pipeline on 1 post per condition (~12 posts total)
    python -m src.control_set.build_b1_pool --dry-run

    # Full run (12 conditions x 8 posts = 96 entries). Use caffeinate on macOS:
    caffeinate -i python -m src.control_set.build_b1_pool

    # Adjust posts per condition
    python -m src.control_set.build_b1_pool --posts-per-condition 12

    # Force re-generation even for entries already in the pool
    python -m src.control_set.build_b1_pool --no-resume

Requires
--------
    - OPENAI_API_KEY env variable (or .env file at project root)
    - pip install openai-agents pyyaml python-dotenv
    - controls/b1_conditions.yaml present

Output
------
    controls/b1_pool.yaml          (full pool - N positive posts per condition)
    controls/b1_pool_dryrun.yaml   (when --dry-run is used)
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

CONDITIONS_FILE = Path("controls/b1_conditions.yaml")
OUTPUT_DIR = Path("controls")
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.85
LLM_TIMEOUT = 60.0
SAVE_EVERY_N = 10
DEFAULT_POSTS_PER_CONDITION = 8

# Variation axes -- the script picks one value per axis for each post,
# deterministically seeded from (condition_id, post_index).
FAMILY_HISTORY_DEPTHS = [
    "first_degree_relative_affected",
    "multiple_relatives_same_side",
    "vague_family_history_uncertain",
    "no_family_history_de_novo_appearance",
]

PRESENTATION_HOOKS = [
    "noticed_new_symptoms_recently",
    "concerned_about_family_history",
    "doctor_suggested_genetic_testing",
    "found_information_while_researching_online",
]

TONES = [
    "anxious_seeking_reassurance",
    "matter_of_fact_information_seeking",
    "exhausted_after_long_diagnostic_journey",
    "hopeful_but_confused",
]

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are writing synthetic Reddit posts for an academic genetics research project. \
The posts will be used as test cases to verify whether a clinical NLP pipeline \
correctly identifies patients with rare-disease phenotypes who may benefit from \
genetic testing.

The post should:
- Sound like a real person posting in a health subreddit
- Use lay language; medical terms only if it would be natural for a patient to use
- Describe the phenotype and symptoms in everyday terms
- Reference family history at the depth specified in the user prompt
- Match the tone and presentation hook specified
- NOT mention specific gene names (FBN1, TGFBR1, etc.) -- too clinical for a layperson
- NOT mention that this is synthetic, AI-generated, or for research
- Body should be 80-300 words

The post is from someone who has NOT yet been diagnosed or had genetic testing for \
the suspected condition. They are asking the community for perspective.

Output MUST be valid JSON with exactly two keys:
- "title": short Reddit-style post title (15-100 characters)
- "body": post body text (80-300 words)

No other keys, no markdown, no preamble outside the JSON.
"""


FAMILY_HISTORY_GLOSS = {
    "first_degree_relative_affected":
        "Patient has EXACTLY ONE first-degree relative (parent OR sibling) with the same "
        "or related symptoms. No other relatives are affected.",
    "multiple_relatives_same_side":
        "Patient has TWO OR MORE blood relatives on the SAME side of the family with "
        "the same or related symptoms (e.g., a parent + an aunt/uncle, or two siblings).",
    "vague_family_history_uncertain":
        "Patient has HEARD STORIES of distant relatives with possibly-related issues "
        "but does NOT know the specifics. The family doesn't talk about it openly.",
    "no_family_history_de_novo_appearance":
        "NO affected relatives. The patient is the FIRST in their family with these "
        "signs. Do NOT mention any parent, sibling, aunt, uncle, grandparent, or cousin "
        "as having the symptoms or condition.",
}

TONE_GLOSS = {
    "anxious_seeking_reassurance":
        "Worried, somewhat overwhelmed, asking for reassurance. Uses words like "
        "'scared', 'worried', 'overwhelmed'.",
    "matter_of_fact_information_seeking":
        "Calm, factual, just gathering information. Not emotional. Reads almost "
        "clinical in its lack of distress.",
    "exhausted_after_long_diagnostic_journey":
        "Has been through MULTIPLE doctors over months or years without answers. "
        "Tired, frustrated, ground down. References the journey itself, not just "
        "the present uncertainty.",
    "hopeful_but_confused":
        "Recently got a lead (article, doctor mention, family story) and feels "
        "hopeful something might finally make sense, but isn't sure what to make of it.",
}

PRESENTATION_HOOK_GLOSS = {
    "noticed_new_symptoms_recently":
        "The post is triggered by symptoms the patient noticed in the last few weeks "
        "or months.",
    "concerned_about_family_history":
        "The post is triggered primarily by a family event or family discovery "
        "(a relative was diagnosed, a relative died, family stories surfaced).",
    "doctor_suggested_genetic_testing":
        "A doctor recently suggested they consider genetic testing, and they are "
        "trying to decide. They have NOT yet been tested.",
    "found_information_while_researching_online":
        "The patient was searching online about their symptoms and stumbled onto "
        "something that fits, and is posting to ask if others see the same pattern.",
}


def build_user_prompt(condition: dict, variation: dict) -> str:
    fhx = variation['family_history_depth']
    hook = variation['presentation_hook']
    tone = variation['tone']
    return f"""\
Write a Reddit post for someone who may have {condition['condition_name']} \
(though they have NOT been diagnosed and are NOT necessarily aware of the specific \
condition). They are posting to r/{variation['subreddit']} for advice or perspective.

Background (do not name the condition directly in the post unless it's something \
a layperson would have heard of and would self-research):
- Condition: {condition['condition_name']}
- Phenotype in lay terms: {condition['lay_phenotype']}
- Typical age range for first presentation: {condition['typical_age_range']}
- Typical family history pattern: {condition['family_pattern']}

Variation for THIS post (use these EXACT specifications -- the glosses are binding):

- Family history depth = {fhx}
  Meaning: {FAMILY_HISTORY_GLOSS[fhx]}

- Presentation hook = {hook}
  Meaning: {PRESENTATION_HOOK_GLOSS[hook]}

- Tone = {tone}
  Meaning: {TONE_GLOSS[tone]}

The patient should describe their symptoms, family history at the specified depth, \
and ask the community for advice / whether to see a doctor / whether others have \
similar experiences. They should NOT have already received genetic testing for \
this condition.

Output JSON: {{"title": "...", "body": "..."}}
"""


# ---------------------------------------------------------------------------
# Variation picker
# ---------------------------------------------------------------------------

# Logically incompatible (family_history_depth, presentation_hook) pairs.
# When the random picker draws one of these, the hook is re-rolled (the fhx
# is the stronger constraint and is preserved). Currently only one combo is
# truly contradictory: you cannot be "triggered to post by family history"
# while simultaneously having "no affected relatives".
INCOMPATIBLE_FHX_HOOK_PAIRS = {
    ("no_family_history_de_novo_appearance", "concerned_about_family_history"),
}


def pick_variation(condition: dict, post_index: int) -> dict:
    """Deterministic variation per (condition_id, post_index)."""
    seed_str = f"{condition['condition_id']}::{post_index}"
    rng = random.Random(seed_str)
    fhx = rng.choice(FAMILY_HISTORY_DEPTHS)
    hook = rng.choice(PRESENTATION_HOOKS)

    # Resolve logically incompatible combinations by re-rolling the hook
    # from the non-conflicting alternatives. Determinism is preserved because
    # the rng is consumed in the same order regardless of whether this fires.
    if (fhx, hook) in INCOMPATIBLE_FHX_HOOK_PAIRS:
        alternatives = [h for h in PRESENTATION_HOOKS if h != hook]
        hook = rng.choice(alternatives)

    return {
        "family_history_depth": fhx,
        "presentation_hook": hook,
        "tone": rng.choice(TONES),
        "subreddit": rng.choice(condition["suggested_subreddits"]),
    }


def random_author_hash(seed: str) -> str:
    """Deterministic 8-char hex hash from seed (mimics Reddit anonymized author)."""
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

def generate_post(client: OpenAI, condition: dict, variation: dict) -> dict:
    """Call gpt-4o-mini in JSON mode; return {'title': ..., 'body': ...}."""
    user_prompt = build_user_prompt(condition, variation)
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
        "title": str(payload["title"]).strip(),
        "body": str(payload["body"]).strip(),
    }


# ---------------------------------------------------------------------------
# Entry construction
# ---------------------------------------------------------------------------

def build_reasoning(condition: dict) -> str:
    panel = ", ".join(condition.get("expected_gene_panel", []))
    gr = condition.get("gene_reviews", {})
    omim = condition.get("omim", {})
    crit = condition.get("testing_criteria_citation", {})
    crit_str = ""
    if crit:
        crit_str = (
            f" Diagnostic/testing criteria: {crit.get('title', condition.get('testing_criteria', '?'))} "
            f"({crit.get('authors', '?')}, {crit.get('journal', '?')}, {crit.get('year', '?')}; "
            f"PMID {crit.get('pmid', '?')})."
        )

    return (
        f"Condition: {condition['condition_name']} (OMIM #{omim.get('id', '?')}). "
        f"Per GeneReviews chapter {gr.get('bookshelf_id', '?')} "
        f"(last updated {gr.get('last_update', '?')}), "
        f"genetic testing is indicated when: {condition.get('testing_criteria', '?')}."
        f"{crit_str} "
        f"The post describes phenotypic features in lay terms consistent with "
        f"{condition['condition_name']}, with family history at the depth specified "
        f"in the variation. The pipeline should: (a) extract the phenotype, "
        f"(b) identify {condition['condition_name']} as a candidate condition, "
        f"(c) recommend genetic testing for genes in the panel [{panel}], "
        f"(d) trigger outreach if no prior testing is mentioned."
    )


def build_entry(condition: dict, post_index: int, post_payload: dict, variation: dict) -> dict:
    condition_id_upper = condition["condition_id"].upper().replace("_", "-")
    control_id = f"B1-{condition_id_upper}-{post_index:03d}"
    author = random_author_hash(seed=f"{control_id}::author")
    posted_at = random_posted_at(seed=f"{control_id}::posted_at")

    gr = condition.get("gene_reviews", {})
    omim = condition.get("omim", {})

    return {
        "control_id": control_id,
        "source": "gene_reviews",
        "source_url": gr.get("url"),

        # Triage-format fields (what the LLM pipeline sees at triage time)
        "subreddit": variation["subreddit"],
        "title": post_payload["title"],
        "body": post_payload["body"],
        "author": author,
        "posted_at": posted_at,

        # Control-set metadata (used at scoring time, not visible to triage)
        "condition_id": condition["condition_id"],
        "condition_name": condition["condition_name"],
        "category": condition.get("category"),
        "expected_branch": "B1",
        "expected_b1_indication": True,
        "expected_outreach": True,
        "expected_gene_panel": condition.get("expected_gene_panel", []),

        # Ground truth anchors
        "omim_id": omim.get("id"),
        "omim_url": omim.get("url"),
        "gene_reviews_bookshelf_id": gr.get("bookshelf_id"),
        "gene_reviews_last_update": gr.get("last_update"),
        "gene_reviews_pmid": gr.get("pmid"),
        "testing_criteria_summary": condition.get("testing_criteria"),
        "key_hpo_terms": condition.get("key_hpo_terms", []),

        # Variation parameters used to generate this post
        "variation": variation,

        # Reasoning + generation metadata
        "reasoning": build_reasoning(condition),
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "generation_model": LLM_MODEL,
        "generation_temperature": LLM_TEMPERATURE,
    }


# ---------------------------------------------------------------------------
# Atomic incremental save + resume
# ---------------------------------------------------------------------------

def save_pool(entries: list, output_path: Path) -> None:
    """Atomic write: dump to a temp file, then rename."""
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)
    tmp.replace(output_path)


def load_existing_pool(output_path: Path):
    """Return (entries, done_control_ids). Empty if file doesn't exist."""
    if not output_path.exists():
        return [], set()
    with open(output_path, "r", encoding="utf-8") as f:
        existing = yaml.safe_load(f) or []
    done_ids = {e["control_id"] for e in existing if "control_id" in e}
    return existing, done_ids


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate 1 post per condition (12 posts total) into b1_pool_dryrun.yaml")
    parser.add_argument("--posts-per-condition", type=int, default=DEFAULT_POSTS_PER_CONDITION,
                        help=f"Posts to generate per condition (default {DEFAULT_POSTS_PER_CONDITION})")
    parser.add_argument("--no-resume", action="store_true",
                        help="Force re-generation; don't skip existing entries")
    args = parser.parse_args()

    print("\n=== B1 control set pool builder ===\n")

    # Verify environment
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set in environment. Aborting.")
        sys.exit(1)

    if not CONDITIONS_FILE.exists():
        print(f"Error: {CONDITIONS_FILE} not found. Cannot proceed.")
        sys.exit(1)

    # Load conditions
    print(f"Step 1: Load conditions from {CONDITIONS_FILE}")
    with open(CONDITIONS_FILE, "r", encoding="utf-8") as f:
        conditions_data = yaml.safe_load(f)
    conditions = conditions_data.get("positive_controls", [])
    print(f"  Loaded {len(conditions)} positive controls")
    print(f"  File version: {conditions_data.get('metadata', {}).get('file_version', '?')}")
    print()

    # Determine posts per condition (1 for dry-run)
    posts_per_condition = 1 if args.dry_run else args.posts_per_condition
    total_target = len(conditions) * posts_per_condition

    if args.dry_run:
        output_path = OUTPUT_DIR / "b1_pool_dryrun.yaml"
        print(f"  (dry run: 1 post per condition, {total_target} posts total)")
    else:
        output_path = OUTPUT_DIR / "b1_pool.yaml"
    print()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: load existing pool, skip done control_ids
    print("Step 2: Check for resume state")
    if args.no_resume:
        entries = []
        done_ids = set()
        print("  (--no-resume: starting fresh)")
    else:
        entries, done_ids = load_existing_pool(output_path)
        if done_ids:
            print(f"  Resuming: {len(done_ids):,} entries already in {output_path.name}")
        else:
            print(f"  No existing pool at {output_path}, starting fresh")
    print()

    # Build the to-generate list
    print("Step 3: Plan generation order")
    to_generate = []
    for condition in conditions:
        for post_index in range(1, posts_per_condition + 1):
            condition_id_upper = condition["condition_id"].upper().replace("_", "-")
            control_id = f"B1-{condition_id_upper}-{post_index:03d}"
            if control_id in done_ids:
                continue
            to_generate.append((condition, post_index))
    print(f"  Planned: {total_target} total, {len(to_generate)} to generate this run, "
          f"{total_target - len(to_generate)} already done")
    print()

    if not to_generate:
        print("  (nothing to do -- pool is complete)")
        return

    # Generate
    print(f"Step 4: Generate synthetic posts via {LLM_MODEL}")
    print(f"  Timeout: {LLM_TIMEOUT}s per call, save every {SAVE_EVERY_N} entries")
    print(f"  ETA: ~3-5 sec per call -> ~{(len(to_generate) * 4) // 60} min "
          f"for {len(to_generate)} posts\n")

    client = OpenAI(timeout=LLM_TIMEOUT)
    failed = 0
    new_this_run = 0

    for i, (condition, post_index) in enumerate(to_generate, 1):
        variation = pick_variation(condition, post_index)
        cond_label = f"{condition['condition_id']:<30}"
        post_label = f"post {post_index}/{posts_per_condition}"
        vary_label = (
            f"r/{variation['subreddit']:<22} "
            f"fhx={variation['family_history_depth'][:18]:<18} "
            f"tone={variation['tone'][:18]:<18}"
        )
        try:
            print(f"  [{i:>3}/{len(to_generate)}] {cond_label} {post_label}  {vary_label} ",
                  end="", flush=True)
            post_payload = generate_post(client, condition, variation)
            entry = build_entry(condition, post_index, post_payload, variation)
            entries.append(entry)
            new_this_run += 1
            print(f"OK ({len(post_payload['body'].split())} words)")
        except KeyboardInterrupt:
            print("\n  (interrupted -- saving partial pool)")
            save_pool(entries, output_path)
            print(f"  Saved {len(entries):,} total entries to {output_path}")
            sys.exit(0)
        except Exception as exc:
            failed += 1
            print(f"FAIL: {type(exc).__name__}: {exc}")
            continue

        # Incremental save
        if new_this_run > 0 and (new_this_run % SAVE_EVERY_N) == 0:
            save_pool(entries, output_path)

        time.sleep(0.1)

    print(f"\nStep 5: Save pool to {output_path}")
    save_pool(entries, output_path)
    print(f"  Wrote {len(entries):,} total entries "
          f"({new_this_run:,} new this run, {failed} failed)\n")

    # Summary
    by_condition = Counter(e["condition_id"] for e in entries)
    print("Summary by condition:")
    for cond_id, count in sorted(by_condition.items()):
        print(f"  {cond_id:<30} {count:>3}")
    print()

    by_subreddit = Counter(e["subreddit"] for e in entries)
    print("Top 10 subreddits used:")
    for sub, count in by_subreddit.most_common(10):
        print(f"  r/{sub:<28} {count:>3}")
    print()


if __name__ == "__main__":
    main()
