"""
Scraper base: shared database, deduplication and author-anonymization logic used by all collectors.

Supports Section "The PRISM Corpus". Creates and writes the raw_posts table plus the triage,
Branch-1, Branch-2 and prompt tables in the local SQLite database (default data/prism_raw.db).
"""

import os
import sqlite3
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# ── Database ──────────────────────────────────────────────────────────────────
def init_db(db_path: Path) -> sqlite3.Connection:
    """Create the raw posts table if it doesn't exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS raw_posts (
            id          TEXT PRIMARY KEY,   -- Reddit post ID
            platform    TEXT NOT NULL,      -- 'reddit'
            subreddit   TEXT,
            title       TEXT,
            text        TEXT,               -- selftext body
            url         TEXT,
            author_hash TEXT,               -- SHA256 of author username (no raw PII)
            score       INTEGER,
            created_utc REAL,
            scraped_at  TEXT,
            full_text   TEXT,               -- title + text combined for filtering
            source      TEXT,               -- 'phase1_json' | 'phase3_arctic_shift'
            num_comments INTEGER            -- captured for step-4 top-100 ranking (score is above)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_subreddit ON raw_posts(subreddit)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON raw_posts(created_utc)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_source ON raw_posts(source)")
    conn.commit()
    log.info(f"Database ready at {db_path}")
    return conn


def insert_post(conn: sqlite3.Connection, post: dict) -> bool:
    """
    Insert a post into the database.
    Returns True if inserted (new), False if duplicate (already exists).
    """
    try:
        conn.execute("""
            INSERT INTO raw_posts
                (id, platform, subreddit, title, text, url,
                 author_hash, score, created_utc, scraped_at, full_text, source)
            VALUES
                (:id, :platform, :subreddit, :title, :text, :url,
                 :author_hash, :score, :created_utc, :scraped_at, :full_text, :source)
        """, post)
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def get_db_stats(conn: sqlite3.Connection) -> dict:
    """Return a summary of what's in the database."""
    total = conn.execute("SELECT COUNT(*) FROM raw_posts").fetchone()[0]

    by_source_rows = conn.execute("""
        SELECT source, COUNT(*) FROM raw_posts GROUP BY source
    """).fetchall()

    by_subreddit_rows = conn.execute("""
        SELECT subreddit, COUNT(*) FROM raw_posts GROUP BY subreddit ORDER BY COUNT(*) DESC LIMIT 10
    """).fetchall()

    return {
        "total":        total,
        "by_source":    {row[0]: row[1] for row in by_source_rows},
        "by_run":       {},   # placeholder — run tracking via run_id column not yet added to raw_posts
        "by_subreddit": {row[0]: row[1] for row in by_subreddit_rows},
    }


# ── Author anonymization ────────────────────────────────────────────────────────────────────
def hash_author(username: Optional[str]) -> str:
    """Salted hash: SHA-256(PRISM_AUTHOR_SALT + username)[:16]. The salt is a secret kept in
    .env (never committed). A fixed salt is brute-force-resistant (usernames are public and
    low-entropy) and same-author-stable (preserves distinct-author counts)."""
    if not username or username == "[deleted]":
        return "deleted"
    salt = os.environ.get("PRISM_AUTHOR_SALT", "")
    return hashlib.sha256((salt + username).encode()).hexdigest()[:16]


def is_empty(text: str) -> bool:
    """Drop only truly empty posts — Reddit sometimes returns blank bodies."""
    return len(text.strip()) == 0


def build_post_record(
    post_id: str,
    title: str,
    body: str,
    url: str,
    author: Optional[str],
    score: int,
    created_utc: float,
    subreddit: str,
    source: str,
    run_id: str = "",              # accepted but not stored per-post
    num_comments: int = 0,
    upvote_ratio: float = 0.0,
    total_awards_received: int = 0,
    is_self: bool = True,
    flair_text: Optional[str] = None,
    author_flair_text: Optional[str] = None,
    edited: bool = False,
    domain: Optional[str] = None,
    over_18: bool = False,
) -> dict:
    """Build a standardized post record for insertion."""
    full_text = f"{title} {body}".strip()
    return {
        "id": post_id,
        "platform": "reddit",
        "subreddit": subreddit,
        "title": title,
        "text": body,
        "url": url,
        "author_hash": hash_author(author),
        "score": score,
        "created_utc": created_utc,
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "full_text": full_text,
        "source": source,
    }


# ── Filter layer ──────────────────────────────────────────────────────────────
def filter_candidates(
    conn: sqlite3.Connection,
    keywords: list[str],
    run_id: str = "",   # accepted but not used for filtering
) -> list[dict]:
    """
    Run keyword filter against the local SQLite database.
    No API calls. Returns list of candidate post dicts.

    Intentionally separate from scraping so you can:
    - Add new keywords anytime without re-scraping
    - Re-run filtering instantly on existing data
    - Works identically regardless of which phase collected the data
    """
    if not keywords:
        return []

    conditions = " OR ".join(["LOWER(full_text) LIKE ?"] * len(keywords))
    params = [f"%{kw.lower()}%" for kw in keywords]

    cursor = conn.execute(
        f"SELECT * FROM raw_posts WHERE {conditions}", params
    )
    columns = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    candidates = [dict(zip(columns, row)) for row in rows]
    log.info(f"Filter layer: {len(candidates)} candidates from {len(keywords)} keywords")
    return candidates


# ── Triage table ──────────────────────────────────────────────────────────────
def init_triage_table(conn: sqlite3.Connection) -> None:
    """
    Create the triage_results table if it doesn't exist.

    Design principles:
    - Append-only — rows are never updated, only added
    - Every row knows which model, prompt version, and run produced it
    - triage_raw_response stores the full model JSON — source of truth
    - triage_confidence is parsed from raw_response for convenience
      (self-reported by model — not a statistical probability)

    To get the latest triage result for a post:
        SELECT * FROM triage_results
        WHERE post_id = ?
        ORDER BY triaged_at DESC LIMIT 1;

    To find all posts never triaged:
        SELECT * FROM raw_posts
        WHERE id NOT IN (SELECT post_id FROM triage_results);
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS triage_results (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id             TEXT NOT NULL,
            triage_branch       TEXT NOT NULL,
            triage_confidence   REAL,
            triage_reasoning    TEXT,
            triage_raw_response TEXT,
            triage_model        TEXT NOT NULL,
            triage_prompt_ver   TEXT NOT NULL,
            triage_run_id       TEXT NOT NULL,
            triaged_at          TEXT NOT NULL,
            triage_latency_ms   INTEGER,
            triage_timestamp    TEXT,

            FOREIGN KEY (post_id) REFERENCES raw_posts(id)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_triage_post_id
        ON triage_results(post_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_triage_run_id
        ON triage_results(triage_run_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_triage_branch
        ON triage_results(triage_branch)
    """)
    conn.commit()
    log.info("Triage table ready")


def insert_triage_result(conn: sqlite3.Connection, result: dict) -> None:
    """
    Insert one triage result row. Append-only — never call UPDATE.

    Expected keys in result:
        post_id, triage_branch, triage_confidence, triage_reasoning,
        triage_raw_response, triage_model, triage_prompt_ver,
        triage_run_id, triaged_at
    """
    conn.execute("""
        INSERT INTO triage_results (
            post_id, triage_branch, triage_confidence, triage_reasoning,
            triage_raw_response, triage_model, triage_prompt_ver,
            triage_run_id, triaged_at, triage_latency_ms, triage_timestamp
        ) VALUES (
            :post_id, :triage_branch, :triage_confidence, :triage_reasoning,
            :triage_raw_response, :triage_model, :triage_prompt_ver,
            :triage_run_id, :triaged_at, :triage_latency_ms, :triage_timestamp
        )
    """, result)
    conn.commit()


def get_untriaged_posts(
    conn: sqlite3.Connection,
    sample_n: int = None,
    subreddits: list = None,
    model: str = None,
    prompt_ver: str = None,
) -> list[dict]:
    """
    Return posts not yet triaged by the specified model+prompt combination.

    Mode 1 — model and prompt_ver both None:
        Returns posts with NO triage result at all.
        Use for: weekly production runs on new posts.

    Mode 2 — model and prompt_ver both specified:
        Returns posts not triaged by THIS specific model+prompt pair.
        Use for: comparison runs, prompt updates, model switching.

    Never mix — if you specify one, specify both.
    """
    params = []

    if model and prompt_ver:
        # Mode 2 — skip only posts this exact model+prompt has seen
        query = """
            SELECT * FROM raw_posts
            WHERE id NOT IN (
                SELECT post_id FROM triage_results
                WHERE triage_model = ?
                AND triage_prompt_ver = ?
            )
        """
        params.extend([model, prompt_ver])
    else:
        # Mode 1 — skip anything ever triaged
        query = """
            SELECT * FROM raw_posts
            WHERE id NOT IN (SELECT post_id FROM triage_results)
        """

    if subreddits:
        placeholders = ",".join("?" * len(subreddits))
        query += f" AND subreddit IN ({placeholders})"
        params.extend(subreddits)

    query += " ORDER BY created_utc DESC"

    if sample_n:
        query += f" LIMIT {sample_n}"

    cursor = conn.execute(query, params)
    columns = [desc[0] for desc in cursor.description]
    posts = [dict(zip(columns, row)) for row in cursor]

    log.info(f"Found {len(posts)} untriaged posts")
    return posts

# ── Branch 1 results table ────────────────────────────────────────────────────
def init_branch1_table(conn: sqlite3.Connection) -> None:
    """
    Create the branch1_results table if it doesn't exist.

    Design principles:
    - Append-only — rows are never updated, only added
    - Every row knows which tool, model, and run produced it
    - hpo_terms stores RAG-HPO output as JSON array
    - diseases stores hpo3 ranked output as JSON array
    - Both raw outputs preserved as source of truth

    To get the latest branch1 result for a post:
        SELECT * FROM branch1_results
        WHERE post_id = ?
        ORDER BY created_at DESC LIMIT 1;

    To find all Branch 1 posts not yet processed:
        SELECT t.post_id FROM triage_results t
        WHERE t.triage_branch = 'BRANCH_1'
        AND t.post_id NOT IN (SELECT post_id FROM branch1_results);
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS branch1_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id         TEXT NOT NULL,
            tool            TEXT NOT NULL,       -- 'raghpo_hpo3'
            llm_model       TEXT NOT NULL,       -- 'gpt-4o-mini'
            run_id          TEXT NOT NULL,
            hpo_terms       TEXT,                -- JSON: [{"phrase": ..., "hpo_id": ...}, ...]
            diseases        TEXT,                -- JSON: [{"omim_id": ..., "name": ..., "fold": ...}, ...]
            top_disease     TEXT,                -- name of rank-1 disease (convenience column)
            top_omim_id     INTEGER,             -- OMIM ID of rank-1 disease
            hpo_term_count  INTEGER,             -- number of HPO terms extracted
            disease_count   INTEGER,             -- number of diseases returned
            created_at      TEXT NOT NULL,

            FOREIGN KEY (post_id) REFERENCES raw_posts(id)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_branch1_post_id
        ON branch1_results(post_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_branch1_run_id
        ON branch1_results(run_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_branch1_top_omim
        ON branch1_results(top_omim_id)
    """)
    conn.commit()
    log.info("Branch1 results table ready")


def insert_branch1_result(conn: sqlite3.Connection, result: dict) -> None:
    """
    Insert one branch1 result row. Append-only — never call UPDATE.

    Expected keys in result:
        post_id, tool, llm_model, run_id,
        hpo_terms, diseases, top_disease, top_omim_id,
        hpo_term_count, disease_count, created_at
    """
    conn.execute("""
        INSERT INTO branch1_results (
            post_id, tool, llm_model, run_id,
            hpo_terms, diseases, top_disease, top_omim_id,
            hpo_term_count, disease_count, created_at
        ) VALUES (
            :post_id, :tool, :llm_model, :run_id,
            :hpo_terms, :diseases, :top_disease, :top_omim_id,
            :hpo_term_count, :disease_count, :created_at
        )
    """, result)
    conn.commit()


def get_unprocessed_branch1_posts(
    conn: sqlite3.Connection,
    tool: str = None,
    llm_model: str = None,
    sample_n: int = None,
) -> list[dict]:
    """
    Return Branch 1 posts not yet processed by the specified tool+model.

    Mode 1 — tool and llm_model both None:
        Returns Branch 1 posts with NO result at all.

    Mode 2 — tool and llm_model both specified:
        Returns Branch 1 posts not processed by THIS specific tool+model pair.
        Use for: comparing RAG-HPO vs DeepRare on same posts.
    """
    params = []

    if tool and llm_model:
        query = """
            SELECT r.* FROM raw_posts r
            INNER JOIN triage_results t ON r.id = t.post_id
            WHERE t.triage_branch = 'BRANCH_1'
            AND r.id NOT IN (
                SELECT post_id FROM branch1_results
                WHERE tool = ? AND llm_model = ?
            )
        """
        params.extend([tool, llm_model])
    else:
        query = """
            SELECT r.* FROM raw_posts r
            INNER JOIN triage_results t ON r.id = t.post_id
            WHERE t.triage_branch = 'BRANCH_1'
            AND r.id NOT IN (SELECT post_id FROM branch1_results)
        """

    query += " ORDER BY r.created_utc DESC"

    if sample_n:
        query += f" LIMIT {sample_n}"

    cursor = conn.execute(query, params)
    columns = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    posts = [dict(zip(columns, row)) for row in rows]

    log.info(f"Found {len(posts)} unprocessed Branch 1 posts")
    return posts


def generate_run_id() -> str:
    """Generate a unique run ID for tracking pipeline executions."""
    import uuid
    return str(uuid.uuid4())[:8]



# ── Prompts table ─────────────────────────────────────────────────────────────
def init_prompts_table(conn: sqlite3.Connection) -> None:
    """
    Create the prompts table if it doesn't exist.
    Stores full prompt text keyed by version string.
    Shared across all agents (triage, branch1, branch2).
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prompts (
            prompt_ver   TEXT PRIMARY KEY,
            prompt_text  TEXT NOT NULL,
            created_at   TEXT NOT NULL
        )
    """)
    conn.commit()
    log.info("Prompts table ready")


def insert_prompt_if_new(
    conn: sqlite3.Connection,
    prompt_ver: str,
    prompt_text: str,
) -> None:
    """
    Insert a prompt if this version hasn't been stored before.
    No-op if prompt_ver already exists — preserves original text.
    """
    existing = conn.execute(
        "SELECT prompt_ver FROM prompts WHERE prompt_ver = ?", (prompt_ver,)
    ).fetchone()
    if not existing:
        conn.execute(
            "INSERT INTO prompts (prompt_ver, prompt_text, created_at) VALUES (?, ?, ?)",
            (prompt_ver, prompt_text, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        log.info(f"Stored new prompt version: {prompt_ver}")


# ── Branch 2 results table ────────────────────────────────────────────────────
def init_branch2_table(conn: sqlite3.Connection) -> None:
    """
    Create the branch2_results table if it doesn't exist.

    Design principles:
    - Append-only — rows are never updated, only added
    - One LLM call per post extracts: VUS presence, gene, variant, case type
    - ClinVar lookup only for actionable cases
    - prompt_ver tracks which extraction prompt version was used

    case_type taxonomy:
        gene_and_variant    — explicit gene + extractable variant (HGVS or rsID)
        gene_only           — gene named, no extractable variant
        variant_hgvs_only   — HGVS notation only, no gene
        variant_rsid_only   — rsID only
        vus_no_details      — VUS mentioned, no gene or variant
        vus_inferred        — gene inferred from disease context (not explicit)
        non_vus_pathogenic  — pathogenic result mentioned, not a VUS
        no_vus              — triage false positive, no VUS in post

    finding taxonomy:
        reclassified_pathogenic — reclassified to Pathogenic/Likely Pathogenic
        reclassified_benign     — reclassified to Benign/Likely Benign
        new_evidence            — still VUS but new ClinVar submissions
        no_change               — still VUS, no new evidence
        not_in_clinvar          — not found in ClinVar
        vus_no_details          — VUS confirmed but nothing to look up
        non_vus_pathogenic      — not a VUS case
        no_vus                  — triage false positive
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS branch2_results (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id                 TEXT NOT NULL,
            tool                    TEXT NOT NULL,
            llm_model               TEXT NOT NULL,
            prompt_ver              TEXT NOT NULL,
            run_id                  TEXT NOT NULL,
            has_vus                 INTEGER,
            case_type               TEXT,
            gene_name               TEXT,
            variant_hgvs            TEXT,
            variant_rsid            TEXT,
            vus_context             TEXT,
            clinvar_id              TEXT,
            clinvar_classification  TEXT,
            clinvar_last_updated    TEXT,
            clinvar_submissions     INTEGER,
            finding                 TEXT,
            finding_detail          TEXT,
            stated_test_date        TEXT,
            historical_bucket       TEXT,
            current_bucket          TEXT,
            created_at              TEXT NOT NULL,

            FOREIGN KEY (post_id) REFERENCES raw_posts(id)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_branch2_post_id ON branch2_results(post_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_branch2_run_id ON branch2_results(run_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_branch2_case_type ON branch2_results(case_type)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_branch2_finding ON branch2_results(finding)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_branch2_prompt_ver ON branch2_results(prompt_ver)")
    # Add the as-of-date columns to pre-existing tables (CREATE TABLE above is a
    # no-op when the table already exists; SQLite has no ADD COLUMN IF NOT EXISTS).
    _have = {r[1] for r in conn.execute("PRAGMA table_info(branch2_results)")}
    for _col in ("stated_test_date", "historical_bucket", "current_bucket"):
        if _col not in _have:
            conn.execute(f"ALTER TABLE branch2_results ADD COLUMN {_col} TEXT")
    conn.commit()
    log.info("Branch2 results table ready")


def insert_branch2_result(conn: sqlite3.Connection, result: dict) -> None:
    """
    Insert one branch2 result row. Append-only — never call UPDATE.

    Expected keys in result:
        post_id, tool, llm_model, prompt_ver, run_id,
        has_vus, case_type, gene_name, variant_hgvs, variant_rsid,
        vus_context, clinvar_id, clinvar_classification, clinvar_last_updated,
        clinvar_submissions, finding, finding_detail, created_at
    """
    conn.execute("""
        INSERT INTO branch2_results (
            post_id, tool, llm_model, prompt_ver, run_id,
            has_vus, case_type, gene_name, variant_hgvs, variant_rsid,
            vus_context, clinvar_id, clinvar_classification, clinvar_last_updated,
            clinvar_submissions, finding, finding_detail, stated_test_date, created_at
        ) VALUES (
            :post_id, :tool, :llm_model, :prompt_ver, :run_id,
            :has_vus, :case_type, :gene_name, :variant_hgvs, :variant_rsid,
            :vus_context, :clinvar_id, :clinvar_classification, :clinvar_last_updated,
            :clinvar_submissions, :finding, :finding_detail, :stated_test_date, :created_at
        )
    """, result)
    conn.commit()


def get_unprocessed_branch2_posts(
    conn: sqlite3.Connection,
    tool: str = None,
    llm_model: str = None,
    prompt_ver: str = None,
    sample_n: int = None,
) -> list[dict]:
    """
    Return Branch 2 posts not yet processed by the specified tool+model+prompt.

    Mode 1 — all None: returns posts with NO result at all.
    Mode 2 — all specified: returns posts not processed by this exact combination.
    """
    params = []

    if tool and llm_model and prompt_ver:
        query = """
            SELECT r.* FROM raw_posts r
            INNER JOIN triage_results t ON r.id = t.post_id
            WHERE t.triage_branch = 'BRANCH_2'
            AND r.id NOT IN (
                SELECT post_id FROM branch2_results
                WHERE tool = ? AND llm_model = ? AND prompt_ver = ?
            )
        """
        params.extend([tool, llm_model, prompt_ver])
    else:
        query = """
            SELECT r.* FROM raw_posts r
            INNER JOIN triage_results t ON r.id = t.post_id
            WHERE t.triage_branch = 'BRANCH_2'
            AND r.id NOT IN (SELECT post_id FROM branch2_results)
        """

    query += " ORDER BY r.created_utc DESC"
    if sample_n:
        query += f" LIMIT {sample_n}"

    cursor = conn.execute(query, params)
    columns = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    posts = [dict(zip(columns, row)) for row in rows]

    log.info(f"Found {len(posts)} unprocessed Branch 2 posts")
    return posts
