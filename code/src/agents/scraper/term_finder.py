"""
PRISM-Genetics — Term Finder
term_finder.py

Extracts ALL frequent terms from collected Reddit posts.
No pre-selection. No hardcoded clinical terms.
Output is reviewed manually by domain experts to select keywords.

PROCESS:
  1. Load all raw posts from SQLite
  2. Extract all unigrams (single words) and bigrams (two-word phrases)
  3. Remove common English stop words only
  4. Rank by post count (how many unique posts contain the term)
  5. Output full ranked list for manual expert review

WHY POST COUNT NOT WORD COUNT:
  A term appearing in 100 different posts is more meaningful than
  a term appearing 100 times in one post. Post count prevents
  single verbose posts from skewing results.

USAGE:
  python -m src.agents.scraper.term_finder
  python -m src.agents.scraper.term_finder --min-posts 10
  python -m src.agents.scraper.term_finder --top-n 200
  python -m src.agents.scraper.term_finder --bigrams-only
  python -m src.agents.scraper.term_finder --subreddits BRCA genetics

OUTPUT:
  Ranked list of terms with post count and % coverage.
  Review manually → selected terms go to config/settings.yaml
  Selection rationale → docs/keyword_methodology.md
"""

import sqlite3
import re
import argparse
import logging
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent.parent.parent / "data" / "prism_raw.db"

# ── Stop words — common English only, no clinical filtering ──────────────────
STOP_WORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","was","are","were","be","been","being","have","has","had","do","does",
    "did","will","would","could","should","may","might","i","my","me","we","our",
    "you","your","he","she","it","its","they","their","them","this","that","these",
    "those","not","no","so","if","as","by","from","up","about","into","than","then",
    "just","also","all","any","can","get","got","her","him","his","how","more",
    "out","what","when","who","why","been","like","some","there","very","much",
    "even","know","want","think","going","really","because","here","need","feel",
    "said","see","since","still","such","too","use","way","well","went","one",
    "two","im","ive","dont","doesnt","didnt","wouldnt","cant","thats","https",
    "http","www","reddit","com","org","net","post","edit","update","removed",
    "deleted","moderator","subreddit","upvote","downvote","please","thank",
    "thanks","okay","yeah","yes","actually","basically","literally","probably",
    "already","always","never","every","either","both","each","same","other",
    "back","down","over","only","after","before","through","around","without",
    "something","anything","everything","someone","anyone","everyone","nothing",
    "getting","doing","going","having","being","coming","looking","trying",
    "feeling","thinking","asking","saying","using","making","taking","putting",
    "right","left","good","bad","long","short","high","low","big","small",
    "first","last","next","many","most","more","less","few","lot","lots",
    "really","very","quite","pretty","rather","somewhat","enough","almost",
    "again","often","sometimes","usually","generally","currently","recently",
}


def tokenize_unigrams(text: str) -> list[str]:
    """Extract single words, min 3 chars, letters only."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in STOP_WORDS]


def tokenize_bigrams(text: str) -> list[str]:
    """Extract two-word phrases from cleaned text."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    cleaned = [w for w in words if w not in STOP_WORDS]
    return [f"{cleaned[i]} {cleaned[i+1]}" for i in range(len(cleaned) - 1)]


def run(
    db_path: Path = DB_PATH,
    subreddits: list[str] = None,
    min_posts: int = 5,
    top_n: int = 150,
    bigrams_only: bool = False,
    unigrams_only: bool = False,
):
    conn = sqlite3.connect(db_path)

    if subreddits:
        placeholders = ",".join(["?"] * len(subreddits))
        rows = conn.execute(
            f"SELECT id, full_text, subreddit FROM raw_posts WHERE subreddit IN ({placeholders})",
            subreddits
        ).fetchall()
    else:
        rows = conn.execute("SELECT id, full_text, subreddit FROM raw_posts").fetchall()

    conn.close()

    total_posts = len(rows)
    log.info(f"Scanning {total_posts} posts...")

    # Count unique posts each term appears in
    unigram_posts = defaultdict(set)
    bigram_posts = defaultdict(set)

    for post_id, text, subreddit in rows:
        if not text:
            continue

        if not unigrams_only:
            for bigram in tokenize_bigrams(text):
                bigram_posts[bigram].add(post_id)

        if not bigrams_only:
            for word in tokenize_unigrams(text):
                unigram_posts[word].add(post_id)

    # Filter by min_posts threshold
    unigram_counts = {term: len(posts) for term, posts in unigram_posts.items()
                      if len(posts) >= min_posts}
    bigram_counts = {term: len(posts) for term, posts in bigram_posts.items()
                     if len(posts) >= min_posts}

    sorted_unigrams = sorted(unigram_counts.items(), key=lambda x: x[1], reverse=True)
    sorted_bigrams = sorted(bigram_counts.items(), key=lambda x: x[1], reverse=True)

    # ── Output ────────────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print(f"PRISM-Genetics — Term Finder")
    print(f"Total posts scanned: {total_posts}")
    print(f"Minimum post threshold: {min_posts}")
    print("="*65)

    if not bigrams_only:
        print(f"\n── UNIGRAMS (single words) — top {top_n} ──")
        print(f"{'TERM':<30} {'POSTS':>7}   {'% POSTS':>8}")
        print("-"*50)
        for term, count in sorted_unigrams[:top_n]:
            pct = count / total_posts * 100
            print(f"{term:<30} {count:>7}   {pct:>7.2f}%")

    if not unigrams_only:
        print(f"\n── BIGRAMS (two-word phrases) — top {top_n} ──")
        print(f"{'TERM':<35} {'POSTS':>7}   {'% POSTS':>8}")
        print("-"*55)
        for term, count in sorted_bigrams[:top_n]:
            pct = count / total_posts * 100
            print(f"{term:<35} {count:>7}   {pct:>7.2f}%")

    print("\n" + "="*65)
    print("NEXT STEPS:")
    print("  1. Review list with clinical domain knowledge")
    print("  2. Select terms relevant to rare disease / genetic signal")
    print("  3. Add selected terms to config/settings.yaml")
    print("  4. Document selection rationale in docs/keyword_methodology.md")
    print("="*65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PRISM Term Finder")
    parser.add_argument("--subreddits", nargs="+", help="Filter by subreddits")
    parser.add_argument("--min-posts", type=int, default=5, help="Min posts a term must appear in")
    parser.add_argument("--top-n", type=int, default=150, help="Top N terms to show")
    parser.add_argument("--bigrams-only", action="store_true")
    parser.add_argument("--unigrams-only", action="store_true")
    args = parser.parse_args()

    run(
        subreddits=args.subreddits,
        min_posts=args.min_posts,
        top_n=args.top_n,
        bigrams_only=args.bigrams_only,
        unigrams_only=args.unigrams_only,
    )
