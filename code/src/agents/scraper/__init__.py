"""
Scraper package: collection of public Reddit posts into the local post database.

Supports Section "The PRISM Corpus".

Collectors:
  phase1_json          .json endpoint, no credentials (`collect`, used by `run_collection`)
  phase3_arctic_shift  historical pull from the Arctic Shift archive (used for the real-data corpus)
"""

import logging
from pathlib import Path

import yaml

from .base import init_db, filter_candidates, get_db_stats, generate_run_id

# ── Collectors ───────────────────────────────────────────────────────────────
from .phase1_json import collect          # phase 1 collector used by run_collection
# The historical collector (Arctic Shift) is phase3_arctic_shift. It exports
# pull_subreddit and ingest (not the `collect` signature above). Run via CLI:
#   python -m src.agents.scraper.phase3_arctic_shift --subs <names>
# ─────────────────────────────────────────────────────────────────────────────

log = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "config" / "settings.yaml"
DB_PATH = Path(__file__).parent.parent.parent.parent / "data" / "prism_raw.db"


def run_collection(config_path: Path = CONFIG_PATH, db_path: Path = DB_PATH) -> list[dict]:
    """
    Full collection run — called by the LangGraph workflow.
    1. Generate run_id for this execution
    2. Load config
    3. Collect posts via active phase → SQLite (tagged with run_id)
    4. Run keyword filter → candidate posts
    5. Return candidates for triage layer
    """
    # Generate unique run ID for this execution
    run_id = generate_run_id()
    log.info(f"Starting collection run: {run_id}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    subreddits = config["scraper"]["platforms"]["reddit"]["subreddits"]
    post_limit = config["scraper"]["platforms"]["reddit"].get("post_limit", 1000)
    keywords = config["scraper"]["keywords"]["genetic_signal"]

    conn = init_db(db_path)

    # Collection — pass run_id to phase
    stats = collect(conn, subreddits=subreddits, post_limit=post_limit, run_id=run_id)

    # DB summary
    db_stats = get_db_stats(conn)
    log.info(f"DB total: {db_stats['total']} posts")
    log.info(f"By run: {db_stats['by_run']}")
    log.info(f"By subreddit: {db_stats['by_subreddit']}")

    # Filter — candidates from this run only
    candidates = filter_candidates(conn, keywords, run_id=run_id)
    conn.close()

    log.info(f"Run {run_id} complete — {len(candidates)} candidates ready for triage")
    return candidates


__all__ = ["run_collection"]
