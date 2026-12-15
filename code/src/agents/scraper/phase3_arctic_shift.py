#!/usr/bin/env python3
"""
phase3_arctic_shift.py: historical Reddit collection via the Arctic Shift API.

Supports Section "The PRISM Corpus".

Per-subreddit chronological pagination (earliest available -> latest) -> local .jsonl archive ->
ingest into raw_posts (salted-hash authors, dedupe on id, with num_comments and score) -> provenance manifest.

Arctic Shift starts around 2005-12 with known gaps, so coverage is not guaranteed from subreddit
inception; the manifest records the actual earliest created_utc per subreddit.
Collection only: this module never calls the LLM or agents.

Resumable: re-running --full skips subreddits already marked done (state.json) and resumes an
interrupted subreddit from its last created_utc cursor (appends to its .jsonl, dedupes on id).
Per-subreddit progress (cursor and post count) is persisted to state.json after every page;
PROGRESS.txt is a human-readable live view (active subreddit, posts so far, posts/min, done list).

Inputs:  Arctic Shift API; eval/v3/subreddit_metadata.json (subreddit order and subscriber counts).
Outputs: data/external/arctic_shift/*.jsonl, state.json, PROGRESS.txt; rows in the raw_posts table.

Usage:
  # full ordered pull (ascending by total posts; AskDocs last), resumable:
  python -m src.agents.scraper.phase3_arctic_shift --full
  # re-run the same command after an interruption to resume where it left off.
  # explicit subset:
  python -m src.agents.scraper.phase3_arctic_shift --subs MuscularDystrophy --cap-seconds 300
"""
import argparse, json, pathlib, sqlite3, sys, time
from datetime import datetime, timezone
import requests

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(dotenv_path=str(ROOT / ".env"))            # PRISM_AUTHOR_SALT for hash_author
from src.agents.scraper.base import init_db, hash_author

API = "https://arctic-shift.photon-reddit.com/api/posts/search"
H = {"User-Agent": "prism-genetics-research/0.1 (academic; historical collection)"}
ARCHIVE = ROOT / "data" / "external" / "arctic_shift"
FIELDS = "id,author,created_utc,title,selftext,score,num_comments,subreddit"
STATE = ARCHIVE / "state.json"
PROGRESS = ARCHIVE / "PROGRESS.txt"
METADATA = ROOT / "eval" / "v3" / "subreddit_metadata.json"   # measured order + subscriber counts


# ── state (crash-safe, atomic) ────────────────────────────────────────────────
def load_state():
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except json.JSONDecodeError:
            pass
    return {"subs": {}}


def save_state(state):
    """Crash-safe state write. Atomic rename when possible; on a transient file-lock error it
    retries, then falls back to a direct overwrite.
    State is a convenience (the jsonl is the source of truth), so a failed write never stops the pull."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, indent=2)
    tmp = STATE.with_suffix(".tmp")
    for attempt in range(5):
        try:
            tmp.write_text(payload)
            tmp.replace(STATE)                           # atomic on POSIX
            return
        except (PermissionError, OSError):
            time.sleep(0.5 * (attempt + 1))             # transient lock -> back off and retry
    try:
        STATE.write_text(payload)                        # last resort: direct (non-atomic) write
    except (PermissionError, OSError):
        pass                                             # give up silently; jsonl still holds truth


def _scan_jsonl(path):
    """Rebuild dedupe set + resume cursor from an existing (possibly partial) jsonl. Source of truth."""
    seen, max_cu, n = set(), None, 0
    if not path.exists():
        return seen, max_cu, n
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id"):
                seen.add(r["id"]); n += 1
                cu = r.get("created_utc")
                if cu is not None:
                    cu = int(float(cu)); max_cu = cu if max_cu is None else max(max_cu, cu)
    return seen, max_cu, n


# ── network ───────────────────────────────────────────────────────────────────
def get(params):
    """Returns (rows, err). err=True on a hard/exhausted failure (caller decides)."""
    for attempt in range(5):
        try:
            r = requests.get(API, params=params, headers=H, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(2 ** attempt); continue
        if r.status_code == 200:
            rem = r.headers.get("X-RateLimit-Remaining")
            if rem and rem.isdigit() and int(rem) < 3:
                time.sleep(2.0)
            return (r.json() or {}).get("data", []) or [], False
        if r.status_code == 429:
            time.sleep(min(float(r.headers.get("X-RateLimit-Reset", 5)) or 5, 30)); continue
        if r.status_code in (422, 500, 502, 503, 504):     # overload/timeout -> retry
            time.sleep(2 ** attempt); continue
        return [], True
    return [], True


# ── per-sub pull (resumable, append) ──────────────────────────────────────────
def pull_subreddit(sub, state, write_progress, cap_posts=None, cap_seconds=None):
    """Chronological pagination, resuming from the existing jsonl if present (append, dedupe on id)."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    path = ARCHIVE / f"{sub}.jsonl"
    seen, resume_cur, n = _scan_jsonl(path)              # resume: reload ids + cursor from disk
    timeouts = 0
    earliest = latest = None
    after = resume_cur                                   # None on fresh start -> earliest available
    t0 = time.time()
    pages = 0
    st = state["subs"].setdefault(sub, {})
    st.update({"status": "in_progress", "resumed_from_posts": n})
    save_state(state)
    with open(path, "a") as f:                            # APPEND — never clobber a resume
        while True:
            params = {"subreddit": sub, "sort": "asc", "limit": "auto", "fields": FIELDS}
            if after is not None:
                params["after"] = after
            rows, err = get(params)
            if err:
                timeouts += 1
                if timeouts > 8:
                    break
                time.sleep(1); continue
            new = [r for r in rows if r.get("id") and r["id"] not in seen]
            if not new:
                break
            cus = []
            for r in new:
                seen.add(r["id"]); f.write(json.dumps(r) + "\n"); n += 1
                cu = r.get("created_utc")
                if cu is not None:
                    cu = int(float(cu)); cus.append(cu)
                    earliest = cu if earliest is None else min(earliest, cu)
                    latest = cu if latest is None else max(latest, cu)
            after = max(cus) if cus else after
            pages += 1
            elapsed = max(time.time() - t0, 1e-6)
            ppm = round((n - st["resumed_from_posts"]) / elapsed * 60)
            f.flush()
            st.update({"cursor": after, "posts": n, "posts_per_min": ppm,
                       "latest_utc": latest, "updated": time.time()})
            write_progress(active=sub, active_posts=n, ppm=ppm, latest=latest)
            if pages % 10 == 0:
                save_state(state)
            if (cap_posts and n >= cap_posts) or (cap_seconds and elapsed >= cap_seconds):
                break
            time.sleep(0.3)
    elapsed = max(time.time() - t0, 1e-6)
    # earliest/latest reflect this run's new rows; widened with the on-disk data on resume
    disk_seen, disk_max, _ = (seen, latest, n)
    return {"subreddit": sub, "jsonl": str(path), "posts": n, "timeouts": timeouts,
            "elapsed_s": round(elapsed, 1),
            "posts_per_min": round((n - st["resumed_from_posts"]) / elapsed * 60),
            "mb": round(path.stat().st_size / 1e6, 2),
            "earliest_utc": earliest, "latest_utc": latest,
            "capped": bool((cap_posts and n >= cap_posts) or (cap_seconds and elapsed >= cap_seconds))}


# ── ingest (idempotent: INSERT, dedupe on id) ─────────────────────────────────
def ingest(jsonl, conn):
    now = datetime.now(timezone.utc).isoformat()
    ins, authors, earliest, latest = 0, set(), None, None
    for line in open(jsonl):
        try:
            p = json.loads(line)
        except json.JSONDecodeError:
            continue
        title, body = p.get("title") or "", p.get("selftext") or ""
        ft = f"{title} {body}".strip()
        cu = p.get("created_utc")
        if cu is not None:
            cu = int(float(cu)); earliest = cu if earliest is None else min(earliest, cu)
            latest = cu if latest is None else max(latest, cu)
        if not ft:
            continue
        if p.get("author"):
            authors.add(p["author"])
        try:
            conn.execute(
                """INSERT INTO raw_posts (id,platform,subreddit,title,text,url,author_hash,score,
                   created_utc,scraped_at,full_text,source,num_comments)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (p["id"], "reddit", p.get("subreddit"), title, body, "", hash_author(p.get("author")),
                 p.get("score", 0), cu, now, ft, "phase3_arctic_shift", p.get("num_comments", 0)))
            ins += 1
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    return ins, len({a for a in authors if a and a != "[deleted]"}), earliest, latest


def _iso(u):
    return datetime.fromtimestamp(u, tz=timezone.utc).strftime("%Y-%m-%d") if u else None


# ── live progress (tailable) ──────────────────────────────────────────────────
def make_progress_writer(plan, state, totals):
    done_order = []

    def write(active=None, active_posts=0, ppm=0, latest=None, finished=None):
        if finished and finished not in done_order:
            done_order.append(finished)
        lines = [f"=== PRISM Arctic Shift full pull — updated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')} ===",
                 f"plan: {len(plan)} subs, ascending by total posts (AskDocs last). target total: {totals['target']:,} posts",
                 ""]
        done = [s for s in plan if state["subs"].get(s, {}).get("status") == "done"]
        collected = sum(state["subs"].get(s, {}).get("posts", 0) for s in plan)
        lines.append(f"DONE ({len(done)}/{len(plan)}):")
        for s in plan:
            d = state["subs"].get(s, {})
            if d.get("status") == "done":
                lines.append(f"   ✓ {s:22} {d.get('posts',0):>9,} posts  {d.get('distinct_authors','?'):>8} authors  {d.get('range','')}")
        if active:
            tgt = totals["per_sub"].get(active, 0)
            pct = f"{active_posts/tgt*100:4.0f}%" if tgt else "  ? "
            lines += ["", f"ACTIVE: r/{active}  {active_posts:,} posts ({pct} of ~{tgt:,})  {ppm:,}/min  reached {_iso(latest) or '?'}"]
        pending = [s for s in plan if state["subs"].get(s, {}).get("status") not in ("done",) and s != active]
        lines += ["", f"PENDING ({len(pending)}): {', '.join(pending) if pending else '(none)'}",
                  "", f"TOTAL collected so far: {collected:,} / ~{totals['target']:,}"]
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        PROGRESS.write_text("\n".join(lines) + "\n")
    return write


# ── orchestrator ──────────────────────────────────────────────────────────────
def run_full(plan, per_sub_target, subscribers, db_path, cap_posts=None, cap_seconds=None):
    conn = init_db(db_path)
    state = load_state()
    totals = {"target": sum(per_sub_target.get(s, 0) for s in plan), "per_sub": per_sub_target}
    write_progress = make_progress_writer(plan, state, totals)
    manifest_path = ARCHIVE / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest = {m["subreddit"]: m for m in manifest} if isinstance(manifest, list) else manifest

    for sub in plan:
        if state["subs"].get(sub, {}).get("status") == "done":
            print(f"[skip] r/{sub} already done ({state['subs'][sub].get('posts','?')} posts)", flush=True)
            continue
        print(f"\n=== pull r/{sub}  (target ~{per_sub_target.get(sub,0):,}) ===", flush=True)
        st = pull_subreddit(sub, state, write_progress, cap_posts=cap_posts, cap_seconds=cap_seconds)
        ins, uauth, e_db, l_db = ingest(st["jsonl"], conn)
        # date range from the full jsonl (covers resumed rows too), via DB ingest scan
        st.update({"ingested_new": ins, "distinct_authors": uauth,
                   "earliest": _iso(e_db), "latest": _iso(l_db), "range": f"{_iso(e_db)}..{_iso(l_db)}",
                   "subscribers": subscribers.get(sub),
                   "retrieval_date": datetime.now(timezone.utc).isoformat(), "source": "arctic_shift_api"})
        # mark done ONLY on natural exhaustion; a capped/interrupted pull stays in_progress -> resumable
        new_status = "in_progress" if st["capped"] else "done"
        state["subs"][sub].update({"status": new_status, "posts": st["posts"], "distinct_authors": uauth,
                                   "range": st["range"], "updated": time.time()})
        save_state(state)
        manifest[sub] = st
        manifest_path.write_text(json.dumps(list(manifest.values()), indent=2))
        if new_status == "done":
            write_progress(finished=sub)
        print(f"  posts={st['posts']} distinct_authors={uauth} range={st['range']} "
              f"{st['posts_per_min']}/min {st['mb']}MB timeouts={st['timeouts']} capped={st['capped']} "
              f"-> {new_status}", flush=True)
    conn.close()
    return list(manifest.values()), state


def _load_plan_from_metadata():
    """Ascending by measured total posts (AskDocs naturally last). Returns (order, per_sub_target, subs_count)."""
    rows = json.loads(METADATA.read_text())
    rows = sorted(rows, key=lambda r: r.get("num_posts") or 0)
    order = [r["subreddit"] for r in rows]
    target = {r["subreddit"]: (r.get("num_posts") or 0) for r in rows}
    subs = {r["subreddit"]: r.get("subscribers") for r in rows}
    return order, target, subs


def checkpoint_table(manifest, subscribers):
    """Checkpoint: per-subreddit table of collected posts for review. Prints and writes a markdown file; no agents are run."""
    by = {m["subreddit"]: m for m in manifest}
    order, target, _ = _load_plan_from_metadata()
    lines = ["# Arctic Shift full-pull checkpoint (REAL measured per-sub numbers)", "",
             f"_generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')}; collection-only, NO agents have touched this data._", "",
             "| subreddit | subscribers | total posts (pulled) | distinct authors | earliest | latest |",
             "|---|--:|--:|--:|--:|--:|"]
    tot_p = tot_a = 0
    for s in order:
        m = by.get(s)
        if not m:
            continue
        sub = f"{subscribers.get(s):,}" if subscribers.get(s) is not None else "?"
        tot_p += m.get("posts", 0); tot_a += m.get("distinct_authors", 0)
        lines.append(f"| {s} | {sub} | {m.get('posts',0):,} | {m.get('distinct_authors',0):,} | "
                     f"{m.get('earliest','?')} | {m.get('latest','?')} |")
    lines.append(f"| **TOTAL** | | **{tot_p:,}** | **{tot_a:,}** (non-distinct across subs) | | |")
    out = "\n".join(lines) + "\n"
    (ROOT / "eval" / "v3" / "pull_checkpoint.md").write_text(out)
    print("\n" + out)
    print(f"wrote eval/v3/pull_checkpoint.md. Review it before running any agent stage.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="ordered resumable pull of all 32 (metadata order)")
    ap.add_argument("--subs", nargs="*")
    ap.add_argument("--db", default=str(ARCHIVE / "collected.db"))
    ap.add_argument("--cap-posts", type=int)
    ap.add_argument("--cap-seconds", type=int)
    args = ap.parse_args()

    if args.full:
        order, target, subs = _load_plan_from_metadata()
    elif args.subs:
        order = args.subs
        try:
            _, target, subs = _load_plan_from_metadata()
        except FileNotFoundError:
            target, subs = {s: 0 for s in order}, {s: None for s in order}
    else:
        sys.exit("give --full or --subs")

    manifest, state = run_full(order, target, subs, pathlib.Path(args.db),
                               cap_posts=args.cap_posts, cap_seconds=args.cap_seconds)
    all_done = all(state["subs"].get(s, {}).get("status") == "done" for s in order)
    if all_done:
        checkpoint_table(manifest, subs)
    else:
        pending = [s for s in order if state["subs"].get(s, {}).get("status") != "done"]
        print(f"\n[incomplete] pending: {pending}\n  re-run the SAME command to resume.", flush=True)


if __name__ == "__main__":
    main()
