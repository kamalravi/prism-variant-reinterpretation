#!/usr/bin/env python3
"""
run_full_e2e.py — staged end-to-end pipeline runner (triage -> branch1/branch2 -> outreach).

One consistent run over B1 + B2 + IRR from control_e2e.db. Each stage is independently resumable
(per-post DB commit + skip-done), gated, and persists the FULL structured output (+ raw_json) so any
field is recoverable without re-running.

Baked-in (from the pre-run audit):
- Triage cloned to temperature=0 (reproducible matrix).
- Branch-2 uses the REAL Path-B: extract-only (branch2_agent.clone(tools=[])) -> parse_asof(stated_test_date,
  created_utc) -> _lookup_clinvar_impl(as_of) -> generate_finding_asof. (NOT the broken full-mode unpack,
  NOT h7's legacy patient-stated path.)
- Decline rows are PERSISTED -> resume is monotonic (tier-5 gene-only declines don't re-resolve each restart).
- Outreach gates: B1 only when indicated AND outreach_focus present; B2 only when historical!=current (both
  non-null) -> never feeds a declined post to outreach (which would hallucinate a transition).
- Outreach persists message + reasoning + confidence + a REAL disclaimer-compliance flag (computed from the
  agent's raw text, before the safety-net append).
- EutilsError (transient ClinVar) -> leave post un-done (resume retries); deterministic resolve errors ->
  persisted as a decline (not retried forever).
- Circuit breaker: N consecutive infra failures -> exit non-zero (halt, don't burn posts into ERROR rows).
- Fail-fast preflight: verifies OpenAI live AND the NCBI key actually attaches to eutils params.

Usage:
  venv-prism/bin/python scripts/v3/run_full_e2e.py --stage all --smoke          # 15-post all-stages smoke
  venv-prism/bin/python scripts/v3/run_full_e2e.py --stage triage               # staged full run, one stage
"""
import argparse, json, os, pathlib, sqlite3, sys, time
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(dotenv_path=str(ROOT / ".env"))      # BEFORE any src import that reads keys (NCBI lazy-read)

from agents import Runner, ModelSettings

EVAL = ROOT / "eval" / "v3"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _norm(b):
    return str(b).rsplit(".", 1)[-1].upper()


def _ct(case_type):
    return getattr(case_type, "value", str(case_type))


def _build_msg(subreddit, title, body):
    return f"Subreddit: r/{subreddit or 'unknown'}\nTitle: {title or ''}\n\nPost:\n{body or ''}"


# ── pipeline tables (per-post commit; post_id PK = skip-done + monotonic resume) ──
def init_pipeline(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS pipeline_meta (run_id TEXT, created TEXT);
    CREATE TABLE IF NOT EXISTS pipeline_triage (
        post_id TEXT PRIMARY KEY, set_name TEXT, expected_branch TEXT,
        triage_branch TEXT, confidence REAL, reasoning TEXT, run_id TEXT, ts TEXT, raw_json TEXT);
    CREATE TABLE IF NOT EXISTS pipeline_branch1 (
        post_id TEXT PRIMARY KEY, genetic_testing_indicated INTEGER, outreach_focus TEXT,
        indication_reasoning TEXT, phenotypic_features TEXT, condition_candidates TEXT,
        confidence REAL, run_id TEXT, ts TEXT, raw_json TEXT);
    CREATE TABLE IF NOT EXISTS pipeline_branch2 (
        post_id TEXT PRIMARY KEY, case_type TEXT, gene_name TEXT, variant_hgvs TEXT, variant_rsid TEXT,
        clinvar_id TEXT, clinvar_classification TEXT, clinvar_submissions INTEGER, clinvar_status TEXT,
        historical_bucket TEXT, current_bucket TEXT, finding TEXT, finding_detail TEXT,
        stated_test_date TEXT, as_of_date TEXT, confidence REAL, run_id TEXT, ts TEXT, raw_json TEXT);
    CREATE TABLE IF NOT EXISTS pipeline_outreach (
        post_id TEXT PRIMARY KEY, branch TEXT, transition_direction TEXT, agent_name TEXT, message TEXT,
        reasoning TEXT, confidence REAL, disclaimer_was_appended INTEGER, context_string TEXT,
        run_id TEXT, ts TEXT, raw_json TEXT);
    """)
    try:                                   # migrate an existing DB (pre-direction-tag schema)
        conn.execute("ALTER TABLE pipeline_outreach ADD COLUMN transition_direction TEXT"); conn.commit()
    except sqlite3.OperationalError:
        pass
    row = conn.execute("SELECT run_id FROM pipeline_meta LIMIT 1").fetchone()
    if row:
        run_id = row[0]
    else:
        run_id = "e2e_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        conn.execute("INSERT INTO pipeline_meta VALUES (?,?)", (run_id, _now()))
        conn.commit()
    return run_id


class Breaker:
    def __init__(self, n=8):
        self.n = n; self.c = 0
    def ok(self):
        self.c = 0
    def fail(self, ctx=""):
        self.c += 1
        print(f"    [fail {self.c}/{self.n}] {ctx}", flush=True)
        if self.c >= self.n:
            sys.exit(f"CIRCUIT BREAKER: {self.c} consecutive failures — halting. Re-run the same stage to resume.")


# ── agents (lazy; triage cloned to temp=0) ──
_AG = {}
_CFG = {"b2_only": False,   # set from --b2-only in main(); read by stage_outreach to skip the B1 block
        "real": False}      # set from --real; read by stage_triage to drop the e2e_answer_key join
def triage_agent0():
    if "t" not in _AG:
        from src.agents.triage_agent import triage_agent
        _AG["t"] = triage_agent.clone(model_settings=ModelSettings(temperature=0))
    return _AG["t"]


def preflight(reuse=False):
    assert os.environ.get("NCBI_API_KEY"), "NCBI_API_KEY missing from env/.env"
    import scripts.v3.clinvar_lookup as cl
    assert cl._params({}).get("api_key"), "NCBI key NOT attaching to eutils params (would silently run at 3 req/s)"
    ids = cl.esearch("BRCA1[gene]")
    assert isinstance(ids, list), "ClinVar esearch preflight failed"
    if reuse:                                    # lookup-only re-run: no agent / OpenAI needed
        print("preflight OK (reuse-extractions): ClinVar live + NCBI key attached (fast path).", flush=True)
        return
    assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY missing from env/.env"
    out = Runner.run_sync(triage_agent0(), _build_msg("test", "test", "I have a general question.")).final_output
    assert _norm(out.branch) in ("BRANCH_1", "BRANCH_2", "IRRELEVANT"), f"triage preflight bad branch: {out.branch}"
    print("preflight OK: OpenAI live, ClinVar live + NCBI key attached (fast path).", flush=True)


def _restrict_clause(ids):
    if ids is None:
        return "", []
    return f"AND r.id IN ({','.join('?' * len(ids))})", list(ids)


# ── STAGE 1: triage (all posts) ──
def stage_triage(conn, run_id, breaker, ids=None):
    rc, rp = _restrict_clause(ids)
    if _CFG["real"]:
        # Real-data mode: no e2e_answer_key (there is none on real data). Read raw_posts directly;
        # set_name / expected_branch are stored NULL. Control mode (below) keeps the join for grading.
        rows = conn.execute(f"""
            SELECT r.id, r.subreddit, r.title, r.full_text, NULL AS set_name, NULL AS expected_branch
            FROM raw_posts r
            WHERE r.id NOT IN (SELECT post_id FROM pipeline_triage) {rc} ORDER BY r.id""", rp).fetchall()
    else:
        rows = conn.execute(f"""
            SELECT r.id, r.subreddit, r.title, r.full_text, k.set_name, k.expected_branch
            FROM raw_posts r JOIN e2e_answer_key k ON r.id=k.post_id
            WHERE r.id NOT IN (SELECT post_id FROM pipeline_triage) {rc} ORDER BY r.id""", rp).fetchall()
    print(f"[triage] {len(rows)} to do", flush=True)
    for i, (pid, sub, title, body, setn, exp) in enumerate(rows, 1):
        try:
            o = Runner.run_sync(triage_agent0(), _build_msg(sub, title, body)).final_output
        except Exception as e:
            breaker.fail(f"triage {pid}: {type(e).__name__}: {e}"); continue
        tb = _norm(o.branch)
        conn.execute("INSERT OR REPLACE INTO pipeline_triage VALUES (?,?,?,?,?,?,?,?,?)",
                     (pid, setn, exp, tb, float(o.confidence), o.reasoning, run_id, _now(),
                      json.dumps(o.model_dump(), default=str)))
        conn.commit(); breaker.ok()
        print(f"  [{i}/{len(rows)}] {pid} {(setn or '-'):>3} exp={(exp or '-'):<11} -> {tb}", flush=True)


# ── STAGE 2: branch-1 (correctly-routed B1) ──
def stage_branch1(conn, run_id, breaker, ids=None):
    from src.agents.branch1_agent import branch1_agent
    rc, rp = _restrict_clause(ids)
    rows = conn.execute(f"""
        SELECT r.id, r.subreddit, r.title, r.full_text
        FROM raw_posts r JOIN e2e_answer_key k ON r.id=k.post_id JOIN pipeline_triage t ON r.id=t.post_id
        WHERE k.expected_branch='BRANCH_1' AND t.triage_branch='BRANCH_1'
          AND r.id NOT IN (SELECT post_id FROM pipeline_branch1) {rc} ORDER BY r.id""", rp).fetchall()
    print(f"[branch1] {len(rows)} correctly-routed B1 to do", flush=True)
    for i, (pid, sub, title, body) in enumerate(rows, 1):
        try:
            o = Runner.run_sync(branch1_agent, _build_msg(sub, title, body)).final_output
        except Exception as e:
            breaker.fail(f"branch1 {pid}: {type(e).__name__}: {e}"); continue
        cands = [c.model_dump() for c in o.condition_candidates]
        conn.execute("INSERT OR REPLACE INTO pipeline_branch1 VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (pid, 1 if o.genetic_testing_indicated else 0, o.outreach_focus, o.indication_reasoning,
                      json.dumps(o.phenotypic_features), json.dumps(cands), float(o.confidence),
                      run_id, _now(), json.dumps(o.model_dump(), default=str)))
        conn.commit(); breaker.ok()
        print(f"  [{i}/{len(rows)}] {pid} indicated={o.genetic_testing_indicated} focus={(o.outreach_focus or '')[:30]!r}", flush=True)


# ── STAGE 3: branch-2 real Path-B (correctly-routed B2) ──
def _branch2_resolve(ct, gene_name, variant_hgvs, variant_rsid, stated_test_date, created_utc):
    """Shared per-post branch-2 resolution: given the (already-extracted) fields, run the
    ClinVar lookup, derive the historical (as-of) + current buckets, and the literal-
    transition finding. ONE place, called by BOTH the full run (after the agent extracts)
    and the --reuse-extractions lookup-only mode. Re-raises EutilsError (transient
    exhaustion -> caller resumes); a deterministic error becomes a persisted decline row.
    Returns (cv, hist, cur, finding, fdetail, as_of)."""
    from scripts.v3.clinvar_lookup import parse_asof, EutilsError
    from src.agents.clinvar_tool import _lookup_clinvar_impl
    from src.agents.finding_logic import generate_finding_asof
    from src.agents.outreach import _to_bucket
    as_of = parse_asof(stated_test_date, created_utc)
    try:
        cv = _lookup_clinvar_impl(case_type=ct, gene_name=gene_name, variant_hgvs=variant_hgvs,
                                  variant_rsid=variant_rsid, as_of_date=as_of)
        hist = cv.get("historical_bucket_asof")
        cur = _to_bucket(cv.get("clinvar_classification"))
        # fdetail keeps the human-readable prose; finding = the literal bucket transition
        # (self-documents what we report; counts come from the hist/cur columns, not this label).
        _f, fdetail, _svf = generate_finding_asof(ct, gene_name, cv.get("clinvar_classification"),
                                                  hist, None, cv.get("clinvar_submissions"),
                                                  cv.get("clinvar_last_updated"))
        finding = (f"{hist} -> {cur}" if (hist and cur and hist != cur)
                   else "unchanged" if (hist and cur)
                   else f"declined:{cv.get('clinvar_status')}")
    except EutilsError:
        raise
    except Exception as e:                                 # deterministic -> persist decline
        cv = {"clinvar_id": None, "clinvar_classification": None, "clinvar_submissions": None,
              "clinvar_status": f"resolve_error:{type(e).__name__}"}
        hist = cur = None; finding = "resolve_error"; fdetail = str(e)[:200]
    return cv, hist, cur, finding, fdetail, as_of


def _b2_row(pid, ct, gene, hgvs, rsid, cv, hist, cur, finding, fdetail, std, as_of, conf, run_id, raw_json):
    """The 19-column pipeline_branch2 row tuple -- built in one place for both modes."""
    return (pid, ct, gene, hgvs, rsid, cv.get("clinvar_id"), cv.get("clinvar_classification"),
            cv.get("clinvar_submissions"), cv.get("clinvar_status"), hist, cur, finding, fdetail,
            std, str(as_of), float(conf if conf is not None else 1.0), run_id, _now(), raw_json)


def stage_branch2(conn, run_id, breaker, ids=None):
    from scripts.v3.clinvar_lookup import EutilsError
    reuse_from = _CFG.get("reuse_from")
    if reuse_from:                                         # lookup-only re-run (no agent)
        return _stage_branch2_reuse(conn, run_id, breaker, reuse_from)
    from src.agents.branch2_agent import branch2_agent, build_branch2_user_message
    extract = branch2_agent.clone(tools=[])      # extract-only: no speculative ClinVar
    rc, rp = _restrict_clause(ids)
    # Gate on triage_branch ONLY — no e2e_answer_key / expected_branch join (that was control-only coupling).
    # Real data has no answer key; whatever triage routes to BRANCH_2 advances. On the control set this
    # selects 4,417 (the 4,415 correctly-routed B2 + 2 IRRELEVANT posts triage over-called to B2), which is
    # the correct production behavior; the old answer-key join dropped those 2.
    rows = conn.execute(f"""
        SELECT r.id, r.full_text, r.created_utc
        FROM raw_posts r JOIN pipeline_triage t ON r.id=t.post_id
        WHERE t.triage_branch='BRANCH_2'
          AND r.id NOT IN (SELECT post_id FROM pipeline_branch2) {rc} ORDER BY r.id""", rp).fetchall()
    if _CFG.get("shuffle_seed") is not None:      # randomized interleave (e.g. real+spike run); seeded -> reproducible
        import random as _rnd; _rnd.seed(_CFG["shuffle_seed"]); _rnd.shuffle(rows)
    print(f"[branch2] {len(rows)} triage-routed BRANCH_2 to do", flush=True)
    for i, (pid, body, cutc) in enumerate(rows, 1):
        try:
            o = Runner.run_sync(extract, build_branch2_user_message(body)).final_output
        except Exception as e:
            breaker.fail(f"branch2-extract {pid}: {type(e).__name__}: {e}"); continue
        ct = _ct(o.case_type)
        try:
            cv, hist, cur, finding, fdetail, as_of = _branch2_resolve(
                ct, o.gene_name, o.variant_hgvs, o.variant_rsid, o.stated_test_date, cutc)
        except EutilsError as e:
            breaker.fail(f"branch2-clinvar {pid}: EutilsError {e}"); continue   # transient -> resume retries
        raw = json.dumps({"extract": o.model_dump(), "clinvar": cv, "as_of": str(as_of)}, default=str)
        conn.execute("INSERT OR REPLACE INTO pipeline_branch2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     _b2_row(pid, ct, o.gene_name, o.variant_hgvs, o.variant_rsid, cv, hist, cur,
                             finding, fdetail, o.stated_test_date, as_of, o.confidence, run_id, raw))
        conn.commit(); breaker.ok()
        tag = f"{hist}->{cur}" if (hist and cur) else f"DECLINE[{cv.get('clinvar_status')}]"
        print(f"  [{i}/{len(rows)}] {pid} ct={ct} {tag} finding={finding}", flush=True)


def _stage_branch2_reuse(conn, run_id, breaker, reuse_from):
    """Lookup-only re-run: reuse the STORED extractions from a prior run's DB and re-run
    ONLY the ClinVar lookup with the current resolver. Preserves the exact extraction
    behind the reported numbers (reproducible) and applies only the deterministic code
    fixes -- no LLM, no OpenAI cost. Source opened read-only; resumable (skips post_ids
    already in the output)."""
    from scripts.v3.clinvar_lookup import EutilsError
    src = sqlite3.connect(f"file:{reuse_from}?mode=ro", uri=True)
    rows = src.execute("""SELECT b.post_id, b.case_type, b.gene_name, b.variant_hgvs, b.variant_rsid,
        b.stated_test_date, b.confidence, r.created_utc
        FROM pipeline_branch2 b JOIN raw_posts r ON r.id=b.post_id ORDER BY b.post_id""").fetchall()
    src.close()
    done = {r[0] for r in conn.execute("SELECT post_id FROM pipeline_branch2")}
    todo = [r for r in rows if r[0] not in done]
    print(f"[branch2:reuse] {len(todo)}/{len(rows)} to re-lookup from {reuse_from} "
          f"({len(done)} already done)", flush=True)
    for i, (pid, ct, gene, hgvs, rsid, std, conf, cutc) in enumerate(todo, 1):
        try:
            cv, hist, cur, finding, fdetail, as_of = _branch2_resolve(ct, gene, hgvs, rsid, std, cutc)
        except EutilsError as e:
            breaker.fail(f"branch2-clinvar {pid}: EutilsError {e}"); continue
        raw = json.dumps({"reused_from": reuse_from, "clinvar": cv, "as_of": str(as_of)}, default=str)
        conn.execute("INSERT OR REPLACE INTO pipeline_branch2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     _b2_row(pid, ct, gene, hgvs, rsid, cv, hist, cur, finding, fdetail, std, as_of, conf, run_id, raw))
        conn.commit(); breaker.ok()
        if i % 500 == 0:
            print(f"[branch2:reuse] {i}/{len(todo)} done", flush=True)
    print(f"[branch2:reuse] complete: {len(todo)} re-looked-up", flush=True)


# ── STAGE 4: outreach (gated; real disclaimer flag) ──
DIRECTION = {"P+LP": "to_pathogenic", "B+LB": "to_benign", "VUS": "to_vus", "CONFLICTING": "to_conflicting"}


def stage_branch2_archive(conn, run_id, breaker, ids=None):
    """Archived-release lookup (optional; --stage branch2_archive, or --archive-anchor with --stage all).
    For every resolved Branch-2 row, ClinVar's OVERALL classification at the as-of date from the local
    archive of monthly releases (src/agents/clinvar_archive.py; run its `sync` first). Written to its own
    table, so pipeline_branch2 (the run-of-record single-submission anchor) is never changed."""
    from datetime import date as _date
    from src.agents.clinvar_archive import aggregate_as_of
    conn.execute("""CREATE TABLE IF NOT EXISTS pipeline_branch2_archive (
        post_id TEXT PRIMARY KEY, clinvar_id TEXT, as_of_date TEXT, release TEXT, aggregate_raw TEXT,
        aggregate_bucket TEXT, archive_status TEXT, run_id TEXT, ts TEXT)""")
    rc, rp = _restrict_clause(ids)
    rows = conn.execute(f"""
        SELECT b.post_id, b.clinvar_id, b.as_of_date FROM pipeline_branch2 b JOIN raw_posts r ON r.id=b.post_id
        WHERE b.clinvar_id IS NOT NULL AND b.as_of_date IS NOT NULL
          AND b.post_id NOT IN (SELECT post_id FROM pipeline_branch2_archive) {rc}
        ORDER BY b.post_id""", rp).fetchall()
    print(f"[branch2_archive] {len(rows)} resolved rows to do", flush=True)
    if not rows:
        return
    res = aggregate_as_of([(vid, _date.fromisoformat(d[:10])) for _, vid, d in rows])
    conn.executemany("INSERT OR REPLACE INTO pipeline_branch2_archive VALUES (?,?,?,?,?,?,?,?,?)",
                     [(pid, vid, d[:10], r["release"], r["aggregate_raw"], r["aggregate_bucket"], r["status"],
                       run_id, _now()) for (pid, vid, d), r in zip(rows, res)])
    conn.commit()
    print(f"[branch2_archive] wrote {len(rows)} rows", flush=True)


def _persist_outreach(conn, run_id, breaker, branch, agent, ctx, pid, direction=None):
    from src.agents.outreach import DISCLAIMER
    try:
        o = Runner.run_sync(agent, ctx).final_output
    except Exception as e:
        breaker.fail(f"outreach {pid}: {type(e).__name__}: {e}"); return False
    raw = (o.text or "").strip()
    appended = DISCLAIMER not in raw
    msg = raw if not appended else (raw + "\n\n" + DISCLAIMER).strip()
    conn.execute("""INSERT OR REPLACE INTO pipeline_outreach
        (post_id,branch,transition_direction,agent_name,message,reasoning,confidence,
         disclaimer_was_appended,context_string,run_id,ts,raw_json)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (pid, branch, direction, agent.name, msg, (o.reasoning or "").strip(), float(o.confidence),
                  1 if appended else 0, ctx, run_id, _now(),
                  json.dumps({"raw_text": raw, "disclaimer_was_appended": appended}, default=str)))
    conn.commit(); breaker.ok(); return True


def stage_outreach(conn, run_id, breaker, ids=None):
    from src.agents.outreach import build_branch1_context, build_branch2_context
    from src.agents.outreach_agent import b1_outreach_agent, b2_outreach_agent
    rc, rp = _restrict_clause(ids)
    # optional source_set filter (mixed control+real Step-2 DB): draft only e.g. the real pool.
    src = f" AND r.source_set = '{_CFG['source']}'" if _CFG.get("source") else ""
    # B1: indicated AND outreach_focus present. SKIPPED under --b2-only (B1 outreach never runs).
    if not _CFG["b2_only"]:
        b1 = conn.execute(f"""
            SELECT b.post_id, r.title, r.full_text, b.phenotypic_features, b.condition_candidates,
                   b.outreach_focus, b.indication_reasoning
            FROM pipeline_branch1 b JOIN raw_posts r ON b.post_id=r.id
            WHERE b.genetic_testing_indicated=1 AND b.outreach_focus IS NOT NULL AND b.outreach_focus!=''
              AND b.post_id NOT IN (SELECT post_id FROM pipeline_outreach) {rc.replace('r.id','b.post_id')} ORDER BY b.post_id""", rp).fetchall()
        print(f"[outreach-B1] {len(b1)} to do", flush=True)
        for i, (pid, title, text, pf, cc, focus, ir) in enumerate(b1, 1):
            post = {"title": title, "text": text, "phenotypic_features": json.loads(pf),
                    "condition_candidates": json.loads(cc), "outreach_focus": focus, "indication_reasoning": ir}
            if _persist_outreach(conn, run_id, breaker, "BRANCH_1", b1_outreach_agent, build_branch1_context(post), pid):
                print(f"  [B1 {i}/{len(b1)}] {pid} drafted", flush=True)
    else:
        print("[outreach-B1] skipped (--b2-only)", flush=True)
    # B2: real transition only (historical != current, both non-null)
    b2 = conn.execute(f"""
        SELECT b.post_id, r.title, r.full_text, b.gene_name, b.variant_hgvs, b.variant_rsid,
               b.clinvar_classification, b.historical_bucket, b.current_bucket, b.finding
        FROM pipeline_branch2 b JOIN raw_posts r ON b.post_id=r.id
        WHERE b.historical_bucket IS NOT NULL AND b.current_bucket IS NOT NULL
          AND b.historical_bucket != b.current_bucket
          AND b.post_id NOT IN (SELECT post_id FROM pipeline_outreach){src} {rc.replace('r.id','b.post_id')} ORDER BY b.post_id""", rp).fetchall()
    print(f"[outreach-B2] {len(b2)} to do (real transitions only)", flush=True)
    for i, (pid, title, text, gene, hgvs, rsid, cc, hb, cb, finding) in enumerate(b2, 1):
        post = {"title": title, "text": text, "gene_name": gene, "variant_hgvs": hgvs, "variant_rsid": rsid,
                "clinvar_classification": cc, "historical_bucket": hb, "current_bucket": cb, "finding": finding}
        if _persist_outreach(conn, run_id, breaker, "BRANCH_2", b2_outreach_agent,
                             build_branch2_context(post), pid, DIRECTION.get(cb)):
            print(f"  [B2 {i}/{len(b2)}] {pid} {hb}->{cb} ({DIRECTION.get(cb)}) drafted", flush=True)


def smoke_ids(conn):
    q = lambda sql, a=(): [r[0] for r in conn.execute(sql, a).fetchall()]
    ids = q("SELECT post_id FROM e2e_answer_key WHERE set_name='B1' ORDER BY post_id LIMIT 5")
    ids += q("SELECT post_id FROM e2e_answer_key WHERE set_name='IRR' ORDER BY post_id LIMIT 5")
    ids += q("SELECT post_id FROM e2e_answer_key WHERE set_name='B2' AND tier=2 ORDER BY post_id LIMIT 2")
    ids += q("SELECT post_id FROM e2e_answer_key WHERE set_name='B2' AND tier=4 ORDER BY post_id LIMIT 2")
    ids += q("SELECT post_id FROM e2e_answer_key WHERE set_name='B2' AND tier=5 ORDER BY post_id LIMIT 1")  # decline
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(EVAL / "control_e2e.db"))
    ap.add_argument("--stage", choices=["triage", "branch1", "branch2", "branch2_archive", "outreach", "all"],
                    default="all")
    ap.add_argument("--archive-anchor", action="store_true",
                    help="With --stage all: also run branch2_archive (ClinVar's overall classification at the "
                         "test date from the local archived releases) after branch2. Off by default, so the "
                         "run-of-record behavior is unchanged.")
    ap.add_argument("--smoke", action="store_true", help="restrict to the 15-post stratified smoke set")
    ap.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--breaker", type=int, default=8)
    ap.add_argument("--b2-only", action="store_true",
                    help="B2-only run: triage (3-class) -> branch-2 -> B2 outreach; skip branch-1 + B1 outreach")
    ap.add_argument("--real", action="store_true",
                    help="Real-data mode: triage reads raw_posts directly (no e2e_answer_key join). "
                         "Control mode (default) keeps the answer-key join for grading. Server run = --b2-only --real")
    ap.add_argument("--reuse-extractions", default=None, metavar="SRC_DB",
                    help="Branch-2 LOOKUP-ONLY re-run: reuse the stored extractions from SRC_DB and re-run only "
                         "the ClinVar lookup with the current resolver (no agent, no OpenAI). Use with "
                         "--stage branch2 --db OUT_DB. Reproduces the reported numbers deterministically.")
    ap.add_argument("--shuffle-seed", type=int, default=None, metavar="SEED",
                    help="Branch-2: process posts in a seeded-random order (reproducible) instead of by id -- "
                         "for the real+spike run where control is interleaved with real.")
    ap.add_argument("--source", default=None, metavar="SET",
                    help="Restrict a stage to raw_posts.source_set=SET (e.g. 'real'), for the mixed "
                         "control+real Step-2 DB -- so outreach drafts only the real pool, not control.")
    args = ap.parse_args()
    _CFG["b2_only"] = args.b2_only
    _CFG["real"] = args.real
    _CFG["reuse_from"] = args.reuse_extractions
    _CFG["shuffle_seed"] = args.shuffle_seed
    if args.source is not None and not args.source.isalnum():
        sys.exit("--source must be alphanumeric")
    _CFG["source"] = args.source
    if args.real and args.smoke:
        sys.exit("--real and --smoke are incompatible (smoke_ids reads the control answer key)")

    conn = sqlite3.connect(args.db)
    run_id = init_pipeline(conn)
    ids = smoke_ids(conn) if args.smoke else None
    print(f"run_id={run_id}  stage={args.stage}  {'SMOKE('+str(len(ids))+')' if ids else 'FULL'}"
          f"{'  [B2-ONLY]' if args.b2_only else ''}{'  [REAL]' if args.real else '  [CONTROL]'}", flush=True)
    if not args.no_preflight:
        preflight(reuse=bool(args.reuse_extractions))
    breaker = Breaker(args.breaker)

    if args.stage == "all":
        stages = ["triage", "branch2", "outreach"] if args.b2_only else ["triage", "branch1", "branch2", "outreach"]
        if args.archive_anchor:
            stages.insert(stages.index("branch2") + 1, "branch2_archive")
    else:
        stages = [args.stage]
    for s in stages:
        print(f"\n===== STAGE: {s} =====", flush=True)
        {"triage": stage_triage, "branch1": stage_branch1,
         "branch2": stage_branch2, "branch2_archive": stage_branch2_archive,
         "outreach": stage_outreach}[s](conn, run_id, breaker, ids)
    conn.close()
    print("\ndone.", flush=True)


if __name__ == "__main__":
    main()
