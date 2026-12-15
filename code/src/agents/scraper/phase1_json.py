"""
Phase 1 collector: collects Reddit posts using the public .json endpoint.

Supports Section "The PRISM Corpus". No API credentials are required; the
ceiling is about 1000 posts per subreddit. Writes to the raw_posts table via
scraper.base. The historical corpus pull uses phase3_arctic_shift.py.
"""

import time
import logging
from typing import Optional

import requests

from .base import insert_post, is_empty, build_post_record

log = logging.getLogger(__name__)

SOURCE = "phase1_json"
HEADERS = {
    "User-Agent": "prism-genetics-research/0.1 (academic research; contact via GitHub)"
}
REDDIT_JSON_URL = "https://www.reddit.com/r/{subreddit}/new.json"
REQUEST_DELAY = 2.0
PAGE_DELAY = 3.0
MAX_RETRIES = 3
RETRY_BACKOFF = 10.0


def fetch_page(subreddit: str, after: Optional[str] = None) -> Optional[dict]:
    """Fetch one page from Reddit's public .json endpoint."""
    params = {"limit": 100, "sort": "new"}
    if after:
        params["after"] = after

    url = REDDIT_JSON_URL.format(subreddit=subreddit)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, headers=HEADERS, params=params, timeout=15)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                wait = RETRY_BACKOFF * attempt
                log.warning(f"Rate limited on r/{subreddit}. Waiting {wait}s (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
            elif response.status_code == 404:
                log.error(f"Subreddit r/{subreddit} not found.")
                return None
            else:
                log.warning(f"HTTP {response.status_code} for r/{subreddit}. Attempt {attempt}/{MAX_RETRIES}")
                time.sleep(RETRY_BACKOFF)
        except requests.exceptions.RequestException as e:
            log.warning(f"Network error on r/{subreddit}: {e}. Attempt {attempt}/{MAX_RETRIES}")
            time.sleep(RETRY_BACKOFF * attempt)

    log.error(f"Failed to fetch r/{subreddit} after {MAX_RETRIES} attempts.")
    return None


def collect(conn, subreddits: list[str], post_limit: int = 1000, run_id: str = "") -> dict:
    """Phase 1 collection — .json endpoint. Tags every post with run_id."""
    total_stats = {"fetched": 0, "inserted": 0, "duplicates": 0, "skipped_empty": 0}

    for subreddit in subreddits:
        stats = _scrape_subreddit(conn, subreddit, post_limit, run_id)
        for k in total_stats:
            total_stats[k] += stats[k]
        time.sleep(REQUEST_DELAY)

    log.info(
        f"[Phase 1] run_id={run_id} complete — "
        f"fetched={total_stats['fetched']}, "
        f"new={total_stats['inserted']}, "
        f"duplicates={total_stats['duplicates']}"
    )
    return total_stats


def _scrape_subreddit(conn, subreddit: str, post_limit: int, run_id: str) -> dict:
    stats = {"fetched": 0, "inserted": 0, "duplicates": 0, "skipped_empty": 0}
    after = None

    log.info(f"[Phase 1] Scraping r/{subreddit} (limit={post_limit}, run_id={run_id})")

    while stats["fetched"] < post_limit:
        page_inserted_before = stats["inserted"]  # track inserts per page for early exit
        data = fetch_page(subreddit, after=after)
        if not data:
            break

        posts = data.get("data", {}).get("children", [])
        if not posts:
            log.info(f"[Phase 1] No more posts in r/{subreddit}")
            break

        for child in posts:
            p = child.get("data", {})
            title = p.get("title", "") or ""
            body = p.get("selftext", "") or ""
            full_text = f"{title} {body}".strip()

            if is_empty(full_text):
                stats["skipped_empty"] += 1
                continue

            record = build_post_record(
                post_id=p.get("id"),
                title=title,
                body=body,
                url=f"https://reddit.com{p.get('permalink', '')}",
                author=p.get("author"),
                score=p.get("score", 0),
                created_utc=p.get("created_utc"),
                subreddit=subreddit,
                source=SOURCE,
                run_id=run_id,
                num_comments=p.get("num_comments", 0),
                upvote_ratio=p.get("upvote_ratio", 0.0),
                total_awards_received=p.get("total_awards_received", 0),
                is_self=p.get("is_self", True),
                flair_text=p.get("link_flair_text"),
                author_flair_text=p.get("author_flair_text"),
                edited=bool(p.get("edited", False)),
                domain=p.get("domain"),
                over_18=p.get("over_18", False),
            )

            inserted = insert_post(conn, record)
            stats["fetched"] += 1
            stats["inserted" if inserted else "duplicates"] += 1

        after = data.get("data", {}).get("after")
        if not after:
            log.info(f"[Phase 1] Reached end of r/{subreddit}")
            break

        # Early exit — if entire page returned 0 new posts, we've hit already-seen content
        page_new = stats["inserted"] - page_inserted_before
        if page_new == 0 and len(posts) > 0:
            log.info(f"[Phase 1] r/{subreddit} — full page with 0 new posts, stopping early")
            break

        log.info(
            f"[Phase 1] r/{subreddit} — "
            f"fetched={stats['fetched']}, new={stats['inserted']}, dupes={stats['duplicates']}"
        )
        time.sleep(PAGE_DELAY)

    return stats
