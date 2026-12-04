"""
PRISM-Genetics — Outreach Node
src/agents/outreach.py

Generates personalized, LLM-written outreach messages for Branch 1 and Branch 2 posts.
Operates in DRY RUN ONLY mode — no comments are posted to Reddit.

⚠️  DRY_RUN is HARDCODED to True.
    Real posting requires IRB approval + Reddit API credentials.
    To enable: set DRY_RUN = False AND obtain IRB approval first.

Usage:
    # Dry run on 1 Branch 1 post and 1 Branch 2 post
    python -m src.agents.outreach --sample 1

    # Dry run on specific post
    python -m src.agents.outreach --post-id 1slbap6

    # Dry run on N posts from each branch
    python -m src.agents.outreach --sample 3
"""

import sys
import json
import logging
import argparse
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from src.agents.scraper.base import init_db, generate_run_id
from dotenv import load_dotenv
import os

load_dotenv()
log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# ── SAFETY FLAG ───────────────────────────────────────────────────────────────
DRY_RUN = True  # HARDCODED — do not change without IRB approval
# ─────────────────────────────────────────────────────────────────────────────

DB_PATH    = ROOT / "data" / "prism_raw.db"
LOG_PATH   = ROOT / "data" / "exports" / "outreach_dry_run_log.jsonl"
LLM_MODEL  = "gpt-4o-mini"

# Required compliance disclaimer. Every outreach message must end with this
# phrase. Enforced defensively in generate_message() — see comment there.
DISCLAIMER = "[This is an automated research message, not a diagnosis or medical advice.]"

# ── System prompts ────────────────────────────────────────────────────────────

BRANCH1_SYSTEM = """You are a compassionate community member on a Reddit rare disease forum.
Someone has posted about unexplained symptoms they've been struggling with for years.

Your task is to write a short, warm, helpful reply that:
- Acknowledges their struggle genuinely
- Mentions the specific disease or condition the pipeline identified as a match (provided below)
- Suggests they ask their doctor about genetic testing or a referral to a geneticist
- Recommends a helpful resource (NORD, Undiagnosed Diseases Network, or the relevant patient foundation)
- Does NOT diagnose them
- Does NOT sound like a bot or a template
- Sounds like a knowledgeable, caring community member — peer tone, not clinical
- Is 3-5 sentences maximum

End every message with exactly this disclaimer on a new line:
[This is an automated research message — not a diagnosis or medical advice.]"""

BRANCH2_SYSTEM = """You are a compassionate community member on a Reddit genetics forum.
Someone has posted about a genetic variant from an earlier test whose ClinVar classification
may have CHANGED since they were tested.

Your task is to write a short, warm, helpful reply that:
- Acknowledges their concern genuinely
- Mentions their specific gene (provided below)
- Reflects the ACTUAL change shown in the pipeline findings — what the variant was originally
  classified as vs what ClinVar shows now (see the Finding / Detail / classifications below).
  Do NOT assume it was a "VUS" unless the findings say so — state the REAL direction (e.g. a
  previously pathogenic result now looking benign, or an uncertain result now pathogenic, or a
  result the labs now disagree on).
- Notes that ClinVar classifications get updated as evidence accrues, and it's worth calling
  their genetic counselor to ask about an update
- Does NOT diagnose them or make clinical claims
- Does NOT sound like a bot or a template
- Sounds like a knowledgeable, caring community member — peer tone, not clinical
- Is 3-5 sentences maximum

End every message with exactly this disclaimer on a new line:
[This is an automated research message — not a diagnosis or medical advice.]"""


# ── LLM call ─────────────────────────────────────────────────────────────────

def generate_message(system_prompt: str, user_context: str, api_key: str) -> tuple:
    """Generate one outreach message via the SDK outreach agents.

    Block H V0: this function now delegates to ``b1_outreach_agent`` or
    ``b2_outreach_agent`` (chosen by which ``system_prompt`` is passed)
    instead of calling the raw chat-completions API. The return is now a
    4-tuple (a ``reasoning`` element was appended); all callers in this
    repo are updated to match.

    Args:
        system_prompt: One of ``BRANCH1_SYSTEM`` / ``BRANCH2_SYSTEM`` (the
            module constants below). If a different string is passed,
            falls back to ``b1_outreach_agent`` cloned with the custom
            instructions.
        user_context: The formatted user-message string produced by
            ``build_branch1_context`` / ``build_branch2_context``.
        api_key: Legacy arg. Now unused at this call site — the SDK reads
            ``OPENAI_API_KEY`` from the environment. Kept for backward
            compatibility.

    Returns:
        (message, latency_ms, confidence, reasoning). The 4th element is
        new in the SDK path; the first three match v1.0.

    Defensive disclaimer enforcement
    --------------------------------
    Outreach messages MUST end with the required disclaimer phrase
    (``DISCLAIMER``). The v1.0 raw-API implementation at temperature=0.7
    achieved 100% disclaimer compliance in testing. The SDK structured-
    output path at temperature=0.7 also achieves 100% in H4 verification,
    but compliance is non-negotiable, so this function additionally
    enforces it as a runtime safety net: if the disclaimer is missing
    from the agent's output, we append it and log a warning.
    """
    # Local imports — avoid the agent-stack cost unless this function runs.
    from agents import Runner
    from src.agents.outreach_agent import b1_outreach_agent, b2_outreach_agent

    # Dispatch by which system_prompt the caller passed.
    if system_prompt == BRANCH1_SYSTEM:
        agent = b1_outreach_agent
    elif system_prompt == BRANCH2_SYSTEM:
        agent = b2_outreach_agent
    else:
        # Caller passed a custom prompt — clone the B1 agent with override.
        agent = b1_outreach_agent.clone(instructions=system_prompt)

    t_start = time.time()
    result = Runner.run_sync(agent, user_context)
    latency_ms = int((time.time() - t_start) * 1000)

    out = result.final_output  # OutreachMessage, schema-enforced by SDK
    message = (out.text or "").strip()

    # Defensive: ensure the required disclaimer is present. The system
    # prompts already instruct the LLM to include it; this is a safety
    # net for the rare case where the LLM doesn't comply.
    if DISCLAIMER not in message:
        log.warning(
            "Outreach message missing required disclaimer — appending defensively."
        )
        message = (message + "\n\n" + DISCLAIMER).strip()

    return message, latency_ms, float(out.confidence), (out.reasoning or "").strip()


# ── Data fetching ─────────────────────────────────────────────────────────────

def get_branch1_posts(conn, sample_n: int = None, post_id: str = None) -> list[dict]:
    """Fetch Branch 1 posts with their pipeline results."""
    limit = f"LIMIT {sample_n}" if sample_n else ""
    where = f"AND r.id = '{post_id}'" if post_id else ""
    rows = conn.execute(f"""
        SELECT r.id, r.title, r.text, r.url, r.subreddit,
               b.outreach_focus, b.phenotypic_features, b.condition_candidates,
               b.indication_reasoning, b.llm_confidence
        FROM raw_posts r
        INNER JOIN branch1_results b ON r.id = b.post_id
        WHERE b.genetic_testing_indicated = 1
        AND b.outreach_focus IS NOT NULL
        AND r.id NOT IN (SELECT post_id FROM outreach_results)
        {where}
        ORDER BY b.llm_confidence DESC
        {limit}
    """).fetchall()

    posts = []
    for row in rows:
        posts.append({
            "id":                   row[0],
            "title":                row[1],
            "text":                 row[2],
            "url":                  row[3] or f"https://reddit.com/r/{row[4]}/comments/{row[0]}/",
            "subreddit":            row[4],
            "outreach_focus":       row[5],
            "phenotypic_features":  json.loads(row[6]) if row[6] else [],
            "condition_candidates": json.loads(row[7]) if row[7] else [],
            "indication_reasoning": row[8],
            "llm_confidence":       row[9],
        })
    return posts


def get_branch2_posts(conn, sample_n: int = None, post_id: str = None) -> list[dict]:
    """Fetch Branch 2 posts with their pipeline results."""
    limit = f"LIMIT {sample_n}" if sample_n else ""
    where = f"AND r.id = '{post_id}'" if post_id else ""
    rows = conn.execute(f"""
        SELECT r.id, r.title, r.text, r.url, r.subreddit,
               b.gene_name, b.variant_hgvs, b.variant_rsid,
               b.clinvar_classification, b.historical_bucket, b.current_bucket,
               b.finding, b.finding_detail, b.case_type
        FROM raw_posts r
        INNER JOIN branch2_results b ON r.id = b.post_id
        -- A1 (2026-06-21): reach out only on a REAL transition — historical != current,
        -- both buckets known. NULL historical = no as-of anchor = decline = no outreach.
        -- Replaces the enum gate (finding IN ...); the enum stays a vestigial passenger
        -- (still selected + used for ORDER BY, no longer gates eligibility). "No bucket
        -- change -> no outreach" subsumes the old new_evidence/no_change cases correctly.
        WHERE b.historical_bucket IS NOT NULL
          AND b.current_bucket  IS NOT NULL
          AND b.historical_bucket != b.current_bucket
          AND r.id NOT IN (SELECT post_id FROM outreach_results)
        {where}
        ORDER BY
            CASE b.finding
                WHEN 'reclassified_pathogenic' THEN 1
                WHEN 'conflicting_classifications' THEN 2
                WHEN 'new_evidence' THEN 3
                WHEN 'reclassified_benign' THEN 4
                ELSE 5
            END
        {limit}
    """).fetchall()

    posts = []
    for row in rows:
        posts.append({
            "id":                   row[0],
            "title":                row[1],
            "text":                 row[2],
            "url":                  row[3] or f"https://reddit.com/r/{row[4]}/comments/{row[0]}/",
            "subreddit":            row[4],
            "gene_name":            row[5],
            "variant_hgvs":         row[6],
            "variant_rsid":         row[7],
            "clinvar_classification": row[8],
            "historical_bucket":    row[9],    # forwarded to build_branch2_context (first-class)
            "current_bucket":       row[10],
            "finding":              row[11],
            "finding_detail":       row[12],
            "case_type":            row[13],
        })
    return posts


# ── Context builders ──────────────────────────────────────────────────────────

def build_branch1_context(post: dict) -> str:
    """Build user context string for Branch 1 LLM call."""
    features = post["phenotypic_features"][:5]
    candidates = post["condition_candidates"]
    candidate_names = []
    for c in candidates[:2]:
        candidate_names.extend(c.get("candidate_conditions", []))

    return f"""Reddit post title: {post['title']}

Post text: {post['text']}

Pipeline findings:
- Genetic concern: {post['outreach_focus']}
- Clinical features identified: {', '.join(features) if features else 'see post'}
- Candidate conditions: {', '.join(candidate_names[:3]) if candidate_names else 'see post'}
- Why genetic testing indicated: {post['indication_reasoning']}

Write a warm, peer-toned reply to this person."""


_BUCKET_LABEL = {
    "P+LP": "pathogenic / likely pathogenic",
    "B+LB": "benign / likely benign",
    "VUS":  "a variant of uncertain significance",
    "CONFLICTING": "conflicting (labs disagree)",
}


def _to_bucket(s):
    """Normalize a raw ClinVar classification OR an already-bucketed value to one of
    P+LP / B+LB / VUS / CONFLICTING. Idempotent. Returns None if unmappable."""
    if not s:
        return None
    s = str(s).strip()
    if s in _BUCKET_LABEL:                      # already a bucket
        return s
    s = s.lower()
    if "conflict" in s:                          # check first ("...of pathogenicity")
        return "CONFLICTING"
    if "uncertain" in s or "vus" in s:
        return "VUS"
    if "pathogenic" in s:
        return "P+LP"
    if "benign" in s:
        return "B+LB"
    return None


def build_branch2_context(post: dict) -> str:
    """Build user context string for Branch 2 LLM call.

    Phase 1: the (historical -> current) transition is the core content. Both buckets
    are first-class inputs (historical from Path B; current from the lookup). The lossy
    enum is kept only as a clearly-demoted passenger — the message tone keys off the
    real transition, per B2_OUTREACH_INSTRUCTIONS.
    """
    variant_info = (f"variant {post['variant_hgvs']}" if post.get("variant_hgvs")
                    else f"variant {post['variant_rsid']}" if post.get("variant_rsid")
                    else "the variant")

    hist_b = _to_bucket(post.get("historical_bucket") or post.get("found_historical")
                        or post.get("patient_reported_classification"))
    cur_b  = _to_bucket(post.get("current_bucket") or post.get("clinvar_classification"))

    if hist_b and cur_b:
        transition_line = (
            f"- ClinVar classification AS OF THE POST DATE (historical): {_BUCKET_LABEL[hist_b]} ({hist_b})\n"
            f"- ClinVar CURRENT aggregate germline classification: {_BUCKET_LABEL[cur_b]} ({cur_b})\n")
    elif cur_b:
        transition_line = f"- ClinVar CURRENT aggregate germline classification: {_BUCKET_LABEL[cur_b]} ({cur_b})\n"
    else:
        transition_line = ""

    return f"""Reddit post title: {post.get('title')}

Post text: {post.get('text') or ''}

ClinVar lookup for this variant (this is ClinVar's OWN record, NOT the patient's lab report):
- Gene: {post.get('gene_name') or 'not specified'}
- Variant: {variant_info}
{transition_line}- ClinVar current classification (raw text): {post.get('clinvar_classification') or 'not found'}

The two ClinVar labels above are ClinVar's record over time. You were NOT given the patient's lab
report. The patient's own stated classification, if any, is ONLY what appears in their post text
above; never attribute a classification to "their report" unless they stated it there. Write a warm,
peer-toned reply following your instructions."""


# ── Posting (disabled) ────────────────────────────────────────────────────────

def post_to_reddit(post_url: str, comment_text: str) -> bool:
    """
    Post a comment to Reddit.

    ⚠️  THIS FUNCTION IS INTENTIONALLY NEVER CALLED.
        DRY_RUN is hardcoded True above.
        Requires IRB approval + Reddit API credentials before enabling.
    """
    # reddit = praw.Reddit(...)
    # submission = reddit.submission(url=post_url)
    # submission.reply(comment_text)
    raise NotImplementedError("Real posting requires IRB approval. DRY_RUN must remain True.")


# ── Log output ────────────────────────────────────────────────────────────────

def log_dry_run(post: dict, branch: str, message: str, run_id: str) -> None:
    """Log dry run outreach to JSONL file."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "run_id":       run_id,
        "post_id":      post["id"],
        "branch":       branch,
        "post_url":     post["url"],
        "subreddit":    post.get("subreddit"),
        "post_title":   post.get("title"),
        "post_text":    post.get("text", "")[:1000],  # first 1000 chars
        "dry_run":      True,
        "would_post":   message,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── DB helpers ───────────────────────────────────────────────────────────────

def init_outreach_table(conn: sqlite3.Connection) -> None:
    """Create outreach_results table if not exists."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS outreach_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id         TEXT NOT NULL,
            branch          TEXT NOT NULL,
            subreddit       TEXT,
            post_title      TEXT,
            message         TEXT,
            llm_model       TEXT,
            llm_latency_ms  INTEGER,
            llm_confidence  REAL,
            run_id          TEXT,
            generated_at    TEXT,
            human_rating    TEXT,
            human_notes     TEXT,
            reviewed_by     TEXT,
            reviewed_at     TEXT,
            UNIQUE(post_id)
        )
    """)
    conn.commit()


def insert_outreach_result(conn: sqlite3.Connection, entry: dict) -> None:
    """Insert one outreach result to DB. UNIQUE(post_id) prevents duplicates."""
    conn.execute("""
        INSERT OR IGNORE INTO outreach_results (
            post_id, branch, subreddit, post_title,
            message, llm_model, llm_latency_ms, llm_confidence, run_id, generated_at
        ) VALUES (
            :post_id, :branch, :subreddit, :post_title,
            :message, :llm_model, :llm_latency_ms, :llm_confidence, :run_id, :generated_at
        )
    """, entry)
    conn.commit()


def print_dry_run(post: dict, branch: str, message: str) -> None:
    """Print dry run outreach to terminal."""
    print()
    print("=" * 65)
    print(f"[DRY RUN — NOT POSTED]")
    print(f"Branch:    {branch}")
    print(f"Post ID:   {post['id']}")
    print(f"Subreddit: r/{post.get('subreddit', 'unknown')}")
    print(f"Post URL:  {post['url']}")
    print(f"Title:     {post['title'][:60]}")
    print(f"Post text: {post.get('text', '')[:300]}...")
    print("-" * 65)
    print("Would post this comment:")
    print()
    print(message)
    print("=" * 65)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PRISM Outreach — dry-run comment generator")
    parser.add_argument("--sample",  type=int, default=1,
                        help="Number of posts to generate outreach for from each branch (default: 1)")
    parser.add_argument("--post-id", type=str, default=None,
                        help="Generate outreach for a specific post ID")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        log.error("OPENAI_API_KEY not set in .env")
        sys.exit(1)

    run_id = generate_run_id()
    log.info(f"Outreach dry run — run_id={run_id} DRY_RUN={DRY_RUN} sample={args.sample}")
    log.info("⚠️  DRY RUN MODE — no comments will be posted to Reddit")

    conn = init_db(DB_PATH)
    init_outreach_table(conn)

    # Branch 1
    log.info("Fetching Branch 1 posts...")
    b1_posts = get_branch1_posts(conn, sample_n=args.sample, post_id=args.post_id)
    log.info(f"Found {len(b1_posts)} Branch 1 posts")

    for post in b1_posts:
        log.info(f"Generating Branch 1 outreach for post {post['id']}...")
        context = build_branch1_context(post)
        message, latency_ms, confidence, _reasoning = generate_message(BRANCH1_SYSTEM, context, api_key)
        print_dry_run(post, "BRANCH_1", message)
        log_dry_run(post, "BRANCH_1", message, run_id)
        insert_outreach_result(conn, {
            "post_id":       post["id"],
            "branch":        "BRANCH_1",
            "subreddit":     post.get("subreddit"),
            "post_title":    post.get("title"),
            "message":       message,
            "llm_model":     LLM_MODEL,
            "llm_latency_ms": latency_ms,
            "llm_confidence": confidence,
            "run_id":        run_id,
            "generated_at":  datetime.now(timezone.utc).isoformat(),
        })

    # Branch 2
    log.info("Fetching Branch 2 posts...")
    b2_posts = get_branch2_posts(conn, sample_n=args.sample, post_id=args.post_id)
    log.info(f"Found {len(b2_posts)} Branch 2 posts")

    for post in b2_posts:
        log.info(f"Generating Branch 2 outreach for post {post['id']}...")
        context = build_branch2_context(post)
        message, latency_ms, confidence, _reasoning = generate_message(BRANCH2_SYSTEM, context, api_key)
        print_dry_run(post, "BRANCH_2", message)
        log_dry_run(post, "BRANCH_2", message, run_id)
        insert_outreach_result(conn, {
            "post_id":       post["id"],
            "branch":        "BRANCH_2",
            "subreddit":     post.get("subreddit"),
            "post_title":    post.get("title"),
            "message":       message,
            "llm_model":     LLM_MODEL,
            "llm_latency_ms": latency_ms,
            "llm_confidence": confidence,
            "run_id":        run_id,
            "generated_at":  datetime.now(timezone.utc).isoformat(),
        })

    log.info(f"Outreach complete — {len(b1_posts)} B1 + {len(b2_posts)} B2 messages")
    log.info(f"  Logged to: {LOG_PATH}")
    log.info(f"  Saved to DB: outreach_results table")
    conn.close()


if __name__ == "__main__":
    main()
