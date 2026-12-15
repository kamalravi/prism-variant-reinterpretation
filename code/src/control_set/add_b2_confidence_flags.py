"""
Adds a derived `confidence` flag to each B2 entry in controls/b2_pool.yaml.

Supports Section "The PRISM Corpus" (Control set construction).
Input/output: controls/b2_pool.yaml (updated in place).

Confidence is computed from existing metadata (no network calls, no LLM):
  - current_review_stars (2, 3, or 4 — minimum 2 enforced at pool construction)
  - years_span (>=3, enforced at pool construction)
  - n_clinvar_submissions

Confidence levels (same high/medium/low scale as the B1 pool):
  high:    4-star review (expert panel or practice guideline) — strongest ClinVar tier
           OR 3-star (multiple submitters reviewed) with >=5yr span and >=3 submissions
  low:     2-star with <5yr span OR <3 submissions — minimum tier, short history
  medium:  everything else (most of the pool)

Fields added per entry:
  confidence              : 'high' | 'medium' | 'low'
  confidence_rationale    : short string explaining why this confidence was chosen

Resume support: re-running skips entries that already have a `confidence` field.
Use --no-resume to recompute for all entries.

Usage
-----
    python -m src.control_set.add_b2_confidence_flags

    # Recompute for all entries
    python -m src.control_set.add_b2_confidence_flags --no-resume

    # See the distribution without writing (read-only preview)
    python -m src.control_set.add_b2_confidence_flags --preview

Runtime: <1 second. No API calls.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

POOL_FILE = Path("controls/b2_pool.yaml")


def compute_confidence(entry: dict) -> tuple[str, str]:
    """
    Returns (confidence_level, rationale).

    The rationale is the specific rule that fired; this makes the assignment
    auditable from the YAML itself.
    """
    stars = entry.get("current_review_stars", 0)
    span = entry.get("years_span", 0)
    n_subs = entry.get("n_clinvar_submissions", 0)

    if stars >= 4:
        return "high", f"4-star review status (expert panel or practice guideline)"

    if stars >= 3 and span >= 5 and n_subs >= 3:
        return "high", (f"3-star review, sustained {span:.1f}yr span, "
                        f"{n_subs} submissions")

    if stars <= 2 and (span < 5 or n_subs < 3):
        if span < 5 and n_subs < 3:
            return "low", f"2-star review, short span ({span:.1f}yr), {n_subs} submissions"
        if span < 5:
            return "low", f"2-star review, short span ({span:.1f}yr)"
        return "low", f"2-star review, only {n_subs} submissions"

    return "medium", (f"{stars}-star review, {span:.1f}yr span, "
                      f"{n_subs} submissions")


def save_pool(entries: list, output_path: Path) -> None:
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)
    tmp.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--no-resume", action="store_true",
                        help="Recompute confidence for all entries (ignores existing values)")
    parser.add_argument("--preview", action="store_true",
                        help="Show distribution without writing")
    args = parser.parse_args()

    print("\n=== B2 confidence flag enrichment ===\n")

    if not POOL_FILE.exists():
        print(f"Error: {POOL_FILE} not found.")
        sys.exit(1)

    print(f"Step 1: Load {POOL_FILE}")
    with open(POOL_FILE, "r", encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []
    print(f"  Loaded {len(entries):,} entries")
    print()

    print("Step 2: Compute confidence levels")
    distribution = Counter()
    rationale_examples = {"high": [], "medium": [], "low": []}
    new_assignments = 0

    for entry in entries:
        if not args.no_resume and "confidence" in entry and not args.preview:
            # Resume: already done, just tally for the distribution print
            distribution[entry["confidence"]] += 1
            continue

        level, rationale = compute_confidence(entry)
        distribution[level] += 1

        # Collect rationale examples for the summary
        if len(rationale_examples[level]) < 2:
            rationale_examples[level].append((entry["control_id"], rationale))

        if not args.preview:
            entry["confidence"] = level
            entry["confidence_rationale"] = rationale
            new_assignments += 1

    print(f"  {new_assignments:,} entries newly tagged this run")
    print(f"  {len(entries) - new_assignments:,} entries already tagged (resumed)")
    print()

    print("Step 3: Distribution")
    total = len(entries)
    for level in ("high", "medium", "low"):
        n = distribution[level]
        pct = (100 * n / total) if total else 0
        bar = "█" * (n * 40 // total) if total else ""
        print(f"  {level:<8}  {n:>5}  ({pct:>5.1f}%)  {bar}")
    print()

    print("Step 4: Rationale examples")
    for level in ("high", "medium", "low"):
        if rationale_examples[level]:
            print(f"  {level}:")
            for cid, rationale in rationale_examples[level]:
                print(f"    {cid}: {rationale}")
    print()

    if args.preview:
        print("(--preview mode: pool not modified)")
        return

    print(f"Step 5: Save to {POOL_FILE}")
    save_pool(entries, POOL_FILE)
    print(f"  Wrote {len(entries):,} entries\n")


if __name__ == "__main__":
    main()
