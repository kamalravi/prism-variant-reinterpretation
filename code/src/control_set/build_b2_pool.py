"""
Build the B2 control set pool from ClinVar reclassification history.

Identifies variants whose classification has changed in ClinVar (e.g. VUS in
2014 → Pathogenic today). For each such variant, generates a synthetic
Reddit-style post written from the patient's perspective referring to the
variant in its historical context. Saves the full pool to controls/b2_pool.yaml.

Robustness features (v2, May 13):
  - 60-second timeout per OpenAI call (fails fast on hung connections)
  - Resume support: re-running skips variants already in the pool file
  - Incremental save every 25 entries (so a crash loses at most 25 calls)
  - Atomic file writes (no corruption mid-write)
  - .env auto-load via python-dotenv if installed

Usage
-----
    # First time — download ClinVar bulk files (~820 MB total)
    python -m src.control_set.build_b2_pool --download

    # Verify pipeline on 5 variants before committing to the full run
    python -m src.control_set.build_b2_pool --dry-run

    # Full run. Use caffeinate on macOS to keep the laptop awake:
    caffeinate -i python -m src.control_set.build_b2_pool

    # Cap the number of variants for cost control
    python -m src.control_set.build_b2_pool --max-variants 100

    # Force re-generation even for variants already in the pool
    python -m src.control_set.build_b2_pool --no-resume

Requires
--------
    - OPENAI_API_KEY env variable (or python-dotenv with a .env file)
    - pip install openai-agents pyyaml python-dotenv
"""
from __future__ import annotations

import argparse
import gzip
import os
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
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

DATA_DIR = Path(os.environ.get("CLINVAR_DATA_DIR", "data/external/clinvar"))
OUTPUT_DIR = Path("controls")
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.85
LLM_TIMEOUT = 60.0          # seconds per call; fail fast on hung connections
SAVE_EVERY_N = 25            # incremental save cadence

CLINVAR_FILES = {
    "submission_summary.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/submission_summary.txt.gz"
    ),
    "variant_summary.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
    ),
}

MIN_YEARS_SPAN = 3
MIN_REVIEW_STARS = 2

REVIEW_STATUS_STARS = {
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, multiple submitters, no conflicts": 2,
    "reviewed by expert panel": 3,
    "practice guideline": 4,
}

SIGNIFICANCE_CANONICAL = {
    "benign": "B",
    "likely benign": "LB",
    "uncertain significance": "VUS",
    "likely pathogenic": "LP",
    "pathogenic": "P",
    "pathogenic/likely pathogenic": "P_LP",
    "benign/likely benign": "B_LB",
    "conflicting interpretations of pathogenicity": "CONFLICT",
    "conflicting classifications of pathogenicity": "CONFLICT",
}


def canonical_significance(sig: str) -> str:
    s = sig.strip().lower()
    for key, val in SIGNIFICANCE_CANONICAL.items():
        if key in s:
            return val
    return "OTHER"


# ---------------------------------------------------------------------------
# Step 1: Download
# ---------------------------------------------------------------------------

def download_clinvar() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in CLINVAR_FILES.items():
        target = DATA_DIR / name
        if target.exists():
            mb = target.stat().st_size / 1e6
            print(f"  ✓ {name} already present ({mb:.1f} MB)")
            continue
        print(f"  Downloading {name} from NCBI FTP …")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as exc:
            print(f"  ✗ Failed: {exc}")
            sys.exit(1)
        mb = target.stat().st_size / 1e6
        print(f"  ✓ {name} ({mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Step 2: Parse submission history
# ---------------------------------------------------------------------------

def parse_submissions() -> dict[str, list[dict]]:
    path = DATA_DIR / "submission_summary.txt.gz"
    if not path.exists():
        print(f"  ✗ {path} not found. Run with --download first.")
        sys.exit(1)
    print(f"  Parsing {path.name} (may take 1-3 min)…")

    trajectories: dict[str, list[dict]] = defaultdict(list)
    header: list[str] | None = None
    n_rows = 0

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#VariationID"):
                header = line[1:].rstrip("\n").split("\t")
                continue
            if line.startswith("#") or not line.strip() or header is None:
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < len(header):
                continue
            row = dict(zip(header, fields))

            var_id = row.get("VariationID", "").strip()
            sig = row.get("ClinicalSignificance", "").strip()
            date_str = row.get("DateLastEvaluated", "").strip()
            submitter = row.get("Submitter", "").strip()
            review_status = row.get("ReviewStatus", "").strip()

            if not var_id or not sig:
                continue

            date = None
            if date_str and date_str not in ("-", ""):
                for fmt in ("%b %d, %Y", "%Y-%m-%d", "%b %Y", "%Y"):
                    try:
                        date = datetime.strptime(date_str, fmt)
                        break
                    except ValueError:
                        continue

            trajectories[var_id].append({
                "date": date,
                "significance": sig,
                "submitter": submitter,
                "review_status": review_status,
            })
            n_rows += 1

    print(f"  ✓ Parsed {n_rows:,} submissions across {len(trajectories):,} unique variants")
    return trajectories


# ---------------------------------------------------------------------------
# Step 3: Detect reclassifications
# ---------------------------------------------------------------------------

def detect_reclassification(submissions: list[dict]) -> dict | None:
    dated = sorted(
        [s for s in submissions if s["date"] is not None],
        key=lambda s: s["date"],
    )
    if len(dated) < 2:
        return None
    earliest, latest = dated[0], dated[-1]
    years_span = (latest["date"] - earliest["date"]).days / 365.25
    if years_span < MIN_YEARS_SPAN:
        return None
    current_stars = REVIEW_STATUS_STARS.get(latest["review_status"], 0)
    if current_stars < MIN_REVIEW_STARS:
        return None
    early_canon = canonical_significance(earliest["significance"])
    late_canon = canonical_significance(latest["significance"])
    if early_canon == "OTHER" or late_canon == "OTHER":
        return None
    if early_canon == late_canon:
        return None
    return {
        "historical_classification": earliest["significance"],
        "current_classification": latest["significance"],
        "historical_canon": early_canon,
        "current_canon": late_canon,
        "pattern": f"{early_canon} → {late_canon}",
        "earliest_date": earliest["date"].strftime("%Y-%m-%d"),
        "latest_date": latest["date"].strftime("%Y-%m-%d"),
        "years_span": years_span,
        "current_stars": current_stars,
        "n_submissions": len(submissions),
    }


def expected_finding(pattern: dict) -> str:
    early, late = pattern["historical_canon"], pattern["current_canon"]
    if early == "VUS" and late in ("P", "LP", "P_LP"):
        return "reclassified_pathogenic"
    if early == "VUS" and late in ("B", "LB", "B_LB"):
        return "reclassified_benign"
    if early in ("P", "LP", "P_LP") and late == "VUS":
        return "conflicting_classifications"
    if early in ("P", "LP", "P_LP") and late in ("B", "LB", "B_LB"):
        return "reclassified_benign"
    if early == "LP" and late == "P":
        return "reclassified_pathogenic"
    if early == "LB" and late == "B":
        return "reclassified_benign"
    if late in ("P", "LP", "P_LP"):
        return "reclassified_pathogenic"
    return "reclassified_benign"


# ---------------------------------------------------------------------------
# Step 4: Variant metadata
# ---------------------------------------------------------------------------

def load_variant_metadata() -> dict[str, dict]:
    path = DATA_DIR / "variant_summary.txt.gz"
    if not path.exists():
        print(f"  ✗ {path} not found. Run with --download first.")
        sys.exit(1)
    print(f"  Parsing {path.name} (may take 2-5 min, this file is large)…")

    metadata: dict[str, dict] = {}
    header: list[str] | None = None

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#AlleleID"):
                header = line[1:].rstrip("\n").split("\t")
                continue
            if line.startswith("#") or not line.strip() or header is None:
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < len(header):
                continue
            row = dict(zip(header, fields))
            var_id = row.get("VariationID", "").strip()
            name = row.get("Name", "").strip()
            gene = row.get("GeneSymbol", "").strip()
            if var_id:
                metadata.setdefault(var_id, {"name": name, "gene": gene})
    print(f"  ✓ Loaded metadata for {len(metadata):,} variants")
    return metadata


# ---------------------------------------------------------------------------
# Step 5: LLM-generated synthetic post
# ---------------------------------------------------------------------------

POST_GENERATION_SYSTEM_PROMPT = """\
You are writing a synthetic Reddit post for an academic genetics research project. \
The post will be used as a test case to verify whether a clinical NLP pipeline \
correctly identifies patients with previously classified genetic variants.

The post should:
- Sound like a real person posting in a health subreddit (r/genetics, r/EhlersDanlos, r/RareDiseases, r/BRCA, r/AskDocs, r/Lynchsyndrome, etc.)
- Use lay language, not medical jargon (except when quoting their actual lab report)
- Mention the variant by its lay-friendly name (e.g., "BRCA1 c.5266dupC" or "a BRCA1 mutation called c.5266dupC")
- Reference the HISTORICAL classification the patient was told at the time (e.g., "they said it was a variant of uncertain significance" or "VUS")
- Include realistic context: when they got tested, family history, current concerns, why they're posting now
- Vary in tone — sometimes anxious, sometimes informative, sometimes confused, sometimes hopeful
- Be 80-250 words long

Do NOT:
- Mention that this is synthetic, AI-generated, or for research
- Use words like "synthetic", "AI", "LLM", or "control case"
- Mention the CURRENT classification (post is from patient perspective at the time of testing)
- Start with "TL;DR" or use Markdown headers/formatting
- Be overly clinical or medically polished

Output only the post body text. No title, no signature, no meta-comments."""


def generate_post(client: OpenAI, variant_info: dict) -> str:
    yrs = int(variant_info["years_span"])
    earliest_year = datetime.now().year - yrs
    user_prompt = f"""\
Write a synthetic Reddit post for the following variant:

Gene: {variant_info['gene']}
Variant name: {variant_info['variant_name']}
Classification at time of testing: {variant_info['historical_classification']}
Approximate year of testing: {earliest_year}
Years since testing: {yrs}

The patient should:
- Mention the variant by name
- Reference what they were told at the time ({variant_info['historical_classification']})
- Describe why they're posting now (e.g., wondering if anything has changed, family history concern, encountered new info, doctor mentioned something)
- Include realistic family history or clinical context where it fits

Output only the post body."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": POST_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Step 6: Build pool entry
# ---------------------------------------------------------------------------

# Triage-format helpers. These produce the four deterministic fields that the
# LLM pipeline reads at inference time (subreddit, body, author, posted_at).
# The fifth field, `title`, requires an LLM call and is added by
# src.control_set.retrofit_b2_triage_fields. Future rebuilds therefore still
# need that retrofit pass, but only for titles -- the rest is set here.

B2_SUBREDDITS = [
    "23andme",
    "Genetics",
    "AskDocs",
    "ClinicalGenetics",
    "RareDiseases",
    "geneticcounseling",
]


def pick_subreddit(control_id: str) -> str:
    """Deterministic subreddit pick per control_id."""
    rng = random.Random(f"{control_id}::subreddit")
    return rng.choice(B2_SUBREDDITS)


def random_author_hash(control_id: str) -> str:
    """Deterministic 8-char hex hash from control_id."""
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


def build_entry(var_id: str, meta: dict, pattern: dict, post_text: str) -> dict:
    finding = expected_finding(pattern)
    expected_outreach = finding in (
        "reclassified_pathogenic",
        "reclassified_benign",
        "conflicting_classifications",
    )
    reasoning = (
        f"Variant {meta['name']} (gene: {meta['gene']}) was classified as "
        f"{pattern['historical_classification']} in earliest ClinVar submissions "
        f"({pattern['earliest_date']}) and is now classified as "
        f"{pattern['current_classification']} as of {pattern['latest_date']} "
        f"({pattern['current_stars']}-star review status, "
        f"{pattern['years_span']:.1f}-year span, {pattern['n_submissions']} total submissions). "
        f"The system should: (a) extract the variant from the post, "
        f"(b) look up ClinVar, (c) detect the change between the historical "
        f"classification the patient mentions and the current classification, "
        f"(d) produce '{finding}' as the expected finding."
    )
    control_id = f"B2-VCV{int(var_id):012d}"
    return {
        "control_id": control_id,
        "source": "clinvar",
        "source_url": f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{var_id}/",
        "variant_id": f"VCV{int(var_id):012d}",
        "gene": meta["gene"],
        "variant_name": meta["name"],
        "reclassification_pattern": pattern["pattern"],
        "historical_classification": pattern["historical_classification"],
        "current_classification": pattern["current_classification"],
        "earliest_date": pattern["earliest_date"],
        "latest_date": pattern["latest_date"],
        "current_review_stars": pattern["current_stars"],
        "years_span": round(pattern["years_span"], 1),
        "n_clinvar_submissions": pattern["n_submissions"],
        "expected_branch": "B2",
        "expected_finding": finding,
        "expected_outreach": expected_outreach,
        # Triage-format fields. `title` is left for the retrofit pass since
        # it requires an LLM call; the rest are deterministic.
        "subreddit": pick_subreddit(control_id),
        "body": post_text,
        "author": random_author_hash(control_id),
        "posted_at": random_posted_at(control_id),
        # Legacy alias kept for backward compatibility with anything that still
        # reads `post_text`. Drop in a future cleanup once nothing depends on it.
        "post_text": post_text,
        "reasoning": reasoning,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "generation_model": LLM_MODEL,
    }


# ---------------------------------------------------------------------------
# Atomic incremental save + resume
# ---------------------------------------------------------------------------

def save_pool(entries: list[dict], output_path: Path) -> None:
    """Atomic write: dump to a temp file, then rename."""
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)
    tmp.replace(output_path)


def load_existing_pool(output_path: Path) -> tuple[list[dict], set[str]]:
    """If a pool already exists at this path, load it and return (entries, done_ids)."""
    if not output_path.exists():
        return [], set()
    with open(output_path, "r", encoding="utf-8") as f:
        existing = yaml.safe_load(f) or []
    done_ids = {e["variant_id"] for e in existing if "variant_id" in e}
    return existing, done_ids


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="Download ClinVar bulk files first")
    parser.add_argument("--dry-run", action="store_true", help="Process only 5 variants")
    parser.add_argument("--max-variants", type=int, default=None, help="Cap total variants processed")
    parser.add_argument("--no-resume", action="store_true", help="Force re-generation; don't skip existing")
    args = parser.parse_args()

    print("\n=== B2 control set pool builder ===\n")

    if args.download:
        print("Step 1: Download ClinVar bulk files")
        download_clinvar()
        print()

    if not os.environ.get("OPENAI_API_KEY"):
        print("✗ OPENAI_API_KEY not set in environment. Aborting.")
        sys.exit(1)

    print("Step 2: Parse ClinVar submission history")
    trajectories = parse_submissions()
    print()

    print("Step 3: Load variant metadata")
    metadata = load_variant_metadata()
    print()

    print("Step 4: Detect reclassifications matching filters")
    print(f"  Filters: ≥{MIN_YEARS_SPAN}-year span, current review status ≥ {MIN_REVIEW_STARS} stars")
    candidates: list[tuple[str, dict, dict]] = []
    for var_id, subs in trajectories.items():
        pat = detect_reclassification(subs)
        if pat is None:
            continue
        if var_id not in metadata:
            continue
        candidates.append((var_id, metadata[var_id], pat))
    print(f"  ✓ {len(candidates):,} candidate variants pass filters")
    pattern_counts = Counter(p["pattern"] for _, _, p in candidates)
    print(f"  Patterns: {dict(pattern_counts.most_common())}")
    print()

    if args.dry_run:
        candidates = candidates[:5]
        output_path = OUTPUT_DIR / "b2_pool_dryrun.yaml"
    elif args.max_variants:
        candidates = candidates[: args.max_variants]
        output_path = OUTPUT_DIR / "b2_pool.yaml"
    else:
        output_path = OUTPUT_DIR / "b2_pool.yaml"

    # Resume support
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.no_resume:
        entries: list[dict] = []
        done_ids: set[str] = set()
        print(f"  (--no-resume: starting fresh)")
    else:
        entries, done_ids = load_existing_pool(output_path)
        if done_ids:
            n_before = len(candidates)
            candidates = [
                (v, m, p) for v, m, p in candidates
                if f"VCV{int(v):012d}" not in done_ids
            ]
            print(f"  Resuming: {len(done_ids):,} variants already in {output_path.name}, "
                  f"{len(candidates):,} remaining (was {n_before:,})")
    print()

    print(f"Step 5: Generate synthetic posts via {LLM_MODEL}")
    print(f"  Timeout: {LLM_TIMEOUT}s per call · save every {SAVE_EVERY_N} entries")
    print(f"  ETA: ~3-5 seconds per call → ~{(len(candidates) * 4) // 60} min for {len(candidates)} variants\n")

    if not candidates:
        print("  (nothing to do — pool is complete)")
        return

    client = OpenAI(timeout=LLM_TIMEOUT)
    failed = 0
    new_this_run = 0

    for i, (var_id, meta, pattern) in enumerate(candidates, 1):
        label = f"[{i:>4}/{len(candidates)}] {meta['gene']:<10} {meta['name'][:60]:<60} ({pattern['pattern']:<14})"
        try:
            print(f"  {label} ", end="", flush=True)
            post_text = generate_post(client, {
                "gene": meta["gene"],
                "variant_name": meta["name"],
                "historical_classification": pattern["historical_classification"],
                "years_span": pattern["years_span"],
            })
            entries.append(build_entry(var_id, meta, pattern, post_text))
            new_this_run += 1
            print(f"✓ {len(post_text.split())} words")
        except KeyboardInterrupt:
            print("\n  (interrupted — saving partial pool)")
            save_pool(entries, output_path)
            print(f"  ✓ Saved {len(entries):,} total entries to {output_path}")
            sys.exit(0)
        except Exception as exc:
            failed += 1
            print(f"✗ {type(exc).__name__}: {exc}")
            continue

        # Incremental save
        if new_this_run > 0 and (new_this_run % SAVE_EVERY_N) == 0:
            save_pool(entries, output_path)

        time.sleep(0.1)

    print(f"\nStep 6: Save pool to {output_path}")
    save_pool(entries, output_path)
    print(f"  ✓ Wrote {len(entries):,} total entries ({new_this_run:,} new this run, {failed} failed)\n")

    by_finding = Counter(e["expected_finding"] for e in entries)
    print("Summary by expected finding:")
    for finding, count in by_finding.most_common():
        print(f"  {finding:<30} {count:>4}")
    print()


if __name__ == "__main__":
    main()
