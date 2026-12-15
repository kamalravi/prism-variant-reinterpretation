"""
Validate each B2 entry in controls/b2_pool.yaml against the live ClinVar API.

Supports Section "The PRISM Corpus" (control set) and Setting 1: Control set.

For each entry, fetches NCBI E-utilities (esummary) and compares:
  - Does the VCV ID still resolve?
  - Does the current_classification in the YAML match what ClinVar shows today?
  - Does the gene symbol in the YAML match what ClinVar shows today?

Fields added per entry:
  clinvar_validation:
    checked_at                       : ISO 8601 date
    status                           : one of:
        'verified'                   : variant resolves, gene and classification match
        'classification_drifted'     : variant resolves but current_classification has
                                       changed since the ClinVar download of 2026-05-15
        'gene_mismatch'              : variant resolves but gene symbol differs (rare)
        'deprecated_or_merged'       : VCV ID not found on ClinVar today
        'fetch_failed'               : transient network error after retries
    clinvar_classification_today     : what ClinVar said at validation time
                                       (only populated when status != 'verified')
    clinvar_gene_today               : what ClinVar said for gene (only on gene_mismatch)
    note                             : optional human-readable detail

Rate-limited to NCBI's 3 requests/sec without an API key, 10/sec with one. Set
NCBI_API_KEY env variable to enable the higher rate.

Resume support: re-running skips entries that already have `clinvar_validation`.
Use --no-resume to revalidate everything.

Usage
-----
    # Validate all 1,351 entries (~8 min without API key, ~3 min with one)
    python -m src.control_set.validate_b2_against_clinvar

    # Verify on 5 sampled entries first
    python -m src.control_set.validate_b2_against_clinvar --dry-run

    # Force revalidation (e.g., after ClinVar weekly update)
    python -m src.control_set.validate_b2_against_clinvar --no-resume

Output
------
    Modifies controls/b2_pool.yaml in place after atomic write.
    Writes controls/b2_pool_dryrun.yaml when --dry-run is used.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

POOL_FILE = Path("controls/b2_pool.yaml")
DRYRUN_FILE = Path("controls/b2_pool_dryrun.yaml")
SAVE_EVERY_N = 50
DRY_RUN_SAMPLE_SIZE = 5

# NCBI rate limits: 3/sec without API key, 10/sec with one.
# We sleep slightly more than 1/limit to stay safely under.
SLEEP_NO_KEY = 0.35    # ~2.85 req/sec
SLEEP_WITH_KEY = 0.11  # ~9 req/sec

CLINVAR_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
HTTP_TIMEOUT = 30


# ---------------------------------------------------------------------------
# VCV ID parsing
# ---------------------------------------------------------------------------

def vcv_to_numeric_id(vcv: str) -> int:
    """Convert 'VCV000000557110' to 557110 (int)."""
    m = re.match(r"^VCV0*(\d+)$", vcv)
    if not m:
        raise ValueError(f"Invalid VCV format: {vcv!r}")
    return int(m.group(1))


# ---------------------------------------------------------------------------
# ClinVar API call
# ---------------------------------------------------------------------------

def fetch_clinvar_esummary(numeric_id: int, api_key: str | None) -> dict | None:
    """
    Fetch ClinVar esummary for a numeric VariationID.

    Returns the per-record dict if found, or None if the variant is unknown
    (deprecated, merged, or never existed). Raises on transient errors so the
    caller can retry.
    """
    url = f"{CLINVAR_ESUMMARY_URL}?db=clinvar&id={numeric_id}&retmode=json"
    if api_key:
        url += f"&api_key={api_key}"

    req = urllib.request.Request(url, headers={"User-Agent": "prism-genetics/1.0"})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        body = resp.read()
    data = json.loads(body)

    result = data.get("result", {})
    record = result.get(str(numeric_id))
    if not record:
        return None  # not found
    if record.get("error"):
        return None  # ClinVar flagged an issue (e.g., merged/deprecated)
    return record


def fetch_with_retry(numeric_id: int, api_key: str | None,
                     max_retries: int = 3) -> tuple[dict | None, str | None]:
    """
    Wrapper around fetch_clinvar_esummary with retry on transient errors.

    Returns (record_dict_or_None, error_string_or_None).
    error_string is None on success; populated on permanent failure.
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            record = fetch_clinvar_esummary(numeric_id, api_key)
            return record, None
        except urllib.error.HTTPError as e:
            if e.code == 429:
                last_error = f"HTTP 429 rate-limited"
                time.sleep(5)
            elif 500 <= e.code < 600:
                last_error = f"HTTP {e.code} server error"
                time.sleep(2)
            else:
                return None, f"HTTP {e.code}"
        except urllib.error.URLError as e:
            last_error = f"URLError {e.reason}"
            time.sleep(5)
        except json.JSONDecodeError as e:
            last_error = f"JSON decode error: {e}"
            return None, last_error
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"
    return None, last_error or "max retries exceeded"


# ---------------------------------------------------------------------------
# Classification and gene matching
# ---------------------------------------------------------------------------

def normalize_classification(s: str) -> str:
    """Lowercase + strip whitespace; collapses minor formatting differences."""
    return s.lower().strip()


def classifications_match(yaml_class: str, clinvar_class: str) -> bool:
    """
    True if the YAML's recorded classification matches ClinVar's current.

    Handles:
      - Exact match (case-insensitive)
      - Compound forms like 'Pathogenic/Likely pathogenic' containing the simpler form
      - Conflicting forms (both contain 'conflicting')
    """
    y = normalize_classification(yaml_class)
    c = normalize_classification(clinvar_class)
    if y == c:
        return True
    if y in c or c in y:
        return True
    if "conflicting" in y and "conflicting" in c:
        return True
    return False


def extract_classification(record: dict) -> str:
    """Pull current germline classification description from esummary record."""
    gc = record.get("germline_classification") or {}
    desc = gc.get("description") or ""
    return desc.strip()


def extract_gene_symbols(record: dict) -> list[str]:
    """Pull gene symbols from esummary record."""
    genes = record.get("genes") or []
    return [g.get("symbol", "").upper() for g in genes if g.get("symbol")]


# ---------------------------------------------------------------------------
# Per-entry validation
# ---------------------------------------------------------------------------

def validate_entry(entry: dict, api_key: str | None) -> dict:
    """
    Returns a dict to store at entry['clinvar_validation'].

    Does NOT mutate the entry; the caller assigns the result.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    base = {"checked_at": today}

    try:
        numeric_id = vcv_to_numeric_id(entry["variant_id"])
    except ValueError as e:
        return {**base, "status": "fetch_failed", "note": f"VCV parse error: {e}"}

    record, err = fetch_with_retry(numeric_id, api_key)

    if err:
        return {**base, "status": "fetch_failed", "note": err}

    if record is None:
        return {**base, "status": "deprecated_or_merged",
                "note": "VCV ID not found in ClinVar esummary today"}

    # Gene check.
    # YAML stores multi-gene variants as a single semicolon-separated string
    # (e.g., "MT-CO1;MT-TS1"); ClinVar's esummary returns them as a list. Split
    # the YAML string and require every YAML gene to appear in ClinVar's list.
    yaml_genes = [g.strip().upper() for g in (entry.get("gene") or "").split(";") if g.strip()]
    clinvar_genes = extract_gene_symbols(record)
    if yaml_genes and clinvar_genes:
        missing = [g for g in yaml_genes if g not in clinvar_genes]
        if missing:
            return {
                **base, "status": "gene_mismatch",
                "clinvar_gene_today": ", ".join(clinvar_genes),
                "note": (f"YAML genes {yaml_genes}, ClinVar genes {clinvar_genes}; "
                         f"missing from ClinVar: {missing}"),
            }

    # Classification check
    yaml_class = entry.get("current_classification") or ""
    clinvar_class = extract_classification(record)

    if not clinvar_class:
        return {**base, "status": "fetch_failed",
                "note": "ClinVar response had no germline_classification description"}

    if classifications_match(yaml_class, clinvar_class):
        return {**base, "status": "verified"}

    return {
        **base, "status": "classification_drifted",
        "clinvar_classification_today": clinvar_class,
        "note": f"YAML: {yaml_class!r} | ClinVar today: {clinvar_class!r}",
    }


# ---------------------------------------------------------------------------
# Atomic save and helpers
# ---------------------------------------------------------------------------

def save_pool(entries: list, output_path: Path) -> None:
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False, allow_unicode=True, width=120)
    tmp.replace(output_path)


def needs_validation(entry: dict) -> bool:
    return "clinvar_validation" not in entry


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true",
                        help=f"Validate {DRY_RUN_SAMPLE_SIZE} sampled entries into a separate file")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-validate every entry, ignoring existing clinvar_validation")
    args = parser.parse_args()

    print("\n=== B2 ClinVar validation ===\n")

    if not POOL_FILE.exists():
        print(f"Error: {POOL_FILE} not found.")
        sys.exit(1)

    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        sleep_per_call = SLEEP_WITH_KEY
        print(f"  NCBI_API_KEY set; using higher rate ({1/sleep_per_call:.1f} req/sec)")
    else:
        sleep_per_call = SLEEP_NO_KEY
        print(f"  No NCBI_API_KEY; using public rate ({1/sleep_per_call:.1f} req/sec)")
    print()

    # Load
    print(f"Step 1: Load {POOL_FILE}")
    with open(POOL_FILE, "r", encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []
    print(f"  Loaded {len(entries):,} entries\n")

    # Decide what to validate
    print("Step 2: Plan validation work")
    if args.dry_run:
        rng = random.Random("b2-validation-dryrun")
        sampled = rng.sample(entries, min(DRY_RUN_SAMPLE_SIZE, len(entries)))
        import copy
        items_to_process = copy.deepcopy(sampled)
        items_to_save = items_to_process
        output_path = DRYRUN_FILE
        print(f"  (dry run: validating {len(items_to_process)} sampled entries -> "
              f"{DRYRUN_FILE.name})")
    else:
        if args.no_resume:
            items_to_process = entries
            print(f"  (--no-resume: revalidating all {len(items_to_process):,} entries)")
        else:
            items_to_process = [e for e in entries if needs_validation(e)]
            done = len(entries) - len(items_to_process)
            if done:
                print(f"  Resuming: {done:,} already validated; {len(items_to_process):,} to do")
            else:
                print(f"  No prior validation; processing all {len(items_to_process):,}")
        items_to_save = entries
        output_path = POOL_FILE
    print()

    if not items_to_process:
        print("  (nothing to do)")
        return

    # Validate
    print(f"Step 3: Fetch ClinVar esummary for each entry")
    eta_sec = int(len(items_to_process) * (sleep_per_call + 0.05))
    print(f"  Rate-limited; ETA ~{eta_sec // 60} min {eta_sec % 60} sec\n")

    status_counts = Counter()
    drift_examples = []  # entries where classification changed
    fail_examples = []   # entries that couldn't be fetched

    for i, entry in enumerate(items_to_process, 1):
        cid = entry["control_id"]
        gene = entry.get("gene", "?")
        try:
            print(f"  [{i:>4}/{len(items_to_process):<4}] {cid:<24} {gene:<10} ",
                  end="", flush=True)
            result = validate_entry(entry, api_key)
            entry["clinvar_validation"] = result
            status_counts[result["status"]] += 1

            if result["status"] == "classification_drifted":
                drift_examples.append((cid, result.get("note", "")))
            elif result["status"] in ("deprecated_or_merged", "fetch_failed", "gene_mismatch"):
                fail_examples.append((cid, result["status"], result.get("note", "")))

            print(f"{result['status']}")
        except KeyboardInterrupt:
            print("\n  (interrupted -- saving partial progress)")
            if not args.dry_run:
                save_pool(entries, output_path)
                print(f"  Saved partial pool to {output_path}")
            sys.exit(0)
        except Exception as exc:
            status_counts["fetch_failed"] += 1
            print(f"unexpected error: {type(exc).__name__}: {exc}")

        # Rate limit
        time.sleep(sleep_per_call)

        # Incremental save (main pool only)
        if not args.dry_run and (i % SAVE_EVERY_N) == 0:
            save_pool(items_to_save, output_path)

    # Final save
    print(f"\nStep 4: Save to {output_path}")
    save_pool(items_to_save, output_path)
    print(f"  Wrote {len(items_to_save):,} entries\n")

    # Summary
    print("Validation status distribution:")
    total = sum(status_counts.values())
    for status in ("verified", "classification_drifted", "gene_mismatch",
                   "deprecated_or_merged", "fetch_failed"):
        n = status_counts.get(status, 0)
        pct = (100 * n / total) if total else 0
        bar = "█" * (n * 40 // total) if total else ""
        print(f"  {status:<25}  {n:>5}  ({pct:>5.1f}%)  {bar}")
    print()

    if drift_examples:
        print(f"First {min(5, len(drift_examples))} classification_drifted examples:")
        for cid, note in drift_examples[:5]:
            print(f"  {cid}: {note}")
        print()

    if fail_examples:
        print(f"First {min(5, len(fail_examples))} non-verified examples:")
        for cid, status, note in fail_examples[:5]:
            print(f"  {cid} [{status}]: {note}")
        print()


if __name__ == "__main__":
    main()
