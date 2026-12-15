"""Content-only (subreddit-blinded) triage ablation: triage with the community name hidden.

Supports "Experiments and Results", Setting 2: Real data, "Concentrated in specialist communities",
and "Additional comparisons".

The main run triaged each post with the input
    "Subreddit: r/<name>\nTitle: <title>\n\nPost:\n<body>"
(scripts/v3/run_full_e2e.py::_build_msg), using src.agents.triage_agent (gpt-4o-mini) cloned to
temperature 0. This script re-triages a stratified sample with the same agent and settings in two arms:
  - blind:   identical input with the "Subreddit:" line removed
  - control: identical input with the subreddit line (measures run-to-run variation at temperature 0)
plus the 300 dual-annotated pilot posts in both arms (precision with and without the name, same day),
plus an extra sample of general-medical-advice posts the run did not label B2, in both arms (tightens
the bound on how many non-B2 posts become B2 without the name in the largest category).

Sample: for each of the 4 categories (scripts/v3/gen_manuscript_tables.py TAXONOMY), N posts the run
labelled B2 and N posts it did not, drawn with a fixed seed. Results go to a separate DB; the run DB is
opened read-only.

Stages:
  python scripts/v3/content_only_ablation.py sample [--n 250]
  python scripts/v3/content_only_ablation.py sample_extra [--n 3000]
  python scripts/v3/content_only_ablation.py run [--limit K] [--workers 8]
  python scripts/v3/content_only_ablation.py analyze"""
import argparse
import csv
import json
import random
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/v3"))
from gen_manuscript_tables import TAXONOMY  # noqa: E402

RUN_DB = Path("runs/RealDataArcticShift_e2e.db")
OUT_DB = Path("runs/ablation_content_only.db")
PILOT = ROOT / "data/evaluation/Evalcheckpoint1_gptmini/eval_batch1_300_gptmini_master.csv"
OUT_JSON = ROOT / "eval/v3/revision/content_only_ablation.json"
SEED = 20261026
GROUP = {s.lower(): g for g, subs in TAXONOMY for s in subs}
NORM = {"BRANCH_1": "B1", "BRANCH_2": "B2", "IRRELEVANT": "IRRELEVANT"}


def now():
    return datetime.now(timezone.utc).isoformat()


def msg(subreddit, title, body, blind):
    core = f"Title: {title or ''}\n\nPost:\n{body or ''}"
    return core if blind else f"Subreddit: r/{subreddit or 'unknown'}\n" + core


def out_conn():
    c = sqlite3.connect(OUT_DB, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("""CREATE TABLE IF NOT EXISTS sample(post_id TEXT, arm_group TEXT, category TEXT,
                 subreddit TEXT, orig_label TEXT, PRIMARY KEY(post_id, arm_group))""")
    c.execute("""CREATE TABLE IF NOT EXISTS results(post_id TEXT, arm TEXT, label TEXT, confidence REAL,
                 reasoning TEXT, ts TEXT, PRIMARY KEY(post_id, arm))""")
    return c


def stage_sample(n):
    run = sqlite3.connect(f"file:{RUN_DB}?mode=ro", uri=True)
    rows = run.execute("""SELECT t.post_id, r.subreddit, t.triage_branch FROM pipeline_triage t
                          JOIN raw_posts r ON r.id=t.post_id WHERE t.run_id='triage_real'""").fetchall()
    by = {}
    for pid, sub, lab in rows:
        g = GROUP.get((sub or "").lower())
        if g is None:
            continue
        by.setdefault((g, NORM.get(lab, lab) == "B2"), []).append((pid, sub, NORM.get(lab, lab)))
    rng = random.Random(SEED)
    c = out_conn()
    for (g, isb2), lst in sorted(by.items()):
        lst.sort()
        pick = rng.sample(lst, min(n, len(lst)))
        c.executemany("INSERT OR IGNORE INTO sample VALUES (?,?,?,?,?)",
                      [(pid, "strat", g, sub, lab) for pid, sub, lab in pick])
        print(f"{g:28} {'B2' if isb2 else 'non-B2':7} pool {len(lst):>9,}  sampled {len(pick)}")
    pilot_ids = [x["post_id"] for x in csv.DictReader(open(PILOT, newline="", encoding="utf-8"))]
    lab = dict(run.execute("SELECT post_id, triage_branch FROM pipeline_triage WHERE run_id='triage_real'"))
    sub = dict(run.execute("SELECT id, subreddit FROM raw_posts"))
    c.executemany("INSERT OR IGNORE INTO sample VALUES (?,?,?,?,?)",
                  [(p, "pilot", GROUP.get((sub.get(p) or "").lower(), "unmapped"), sub.get(p),
                    NORM.get(lab.get(p), lab.get(p))) for p in pilot_ids])
    c.commit()
    print("pilot posts:", len(pilot_ids))


def stage_sample_extra(n, category="General medical advice"):
    run = sqlite3.connect(f"file:{RUN_DB}?mode=ro", uri=True)
    c = out_conn()
    taken = {p for (p,) in c.execute("SELECT post_id FROM sample")}
    lst = sorted((pid, sub, NORM.get(lab, lab)) for pid, sub, lab in run.execute(
        """SELECT t.post_id, r.subreddit, t.triage_branch FROM pipeline_triage t
           JOIN raw_posts r ON r.id=t.post_id WHERE t.run_id='triage_real'""")
        if GROUP.get((sub or "").lower()) == category and NORM.get(lab, lab) != "B2" and pid not in taken)
    pick = random.Random(SEED + 1).sample(lst, min(n, len(lst)))
    c.executemany("INSERT OR IGNORE INTO sample VALUES (?,?,?,?,?)",
                  [(pid, "extra", category, sub, lab) for pid, sub, lab in pick])
    c.commit()
    print(f"{category} non-B2: pool {len(lst):,}, extra sampled {len(pick)}")


def stage_run(limit, workers):
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=str(ROOT / ".env"))
    from agents import Runner, ModelSettings, set_default_openai_client
    from openai import AsyncOpenAI
    set_default_openai_client(AsyncOpenAI(timeout=60, max_retries=2))
    from src.agents.triage_agent import triage_agent
    agent = triage_agent.clone(model_settings=ModelSettings(temperature=0))

    run = sqlite3.connect(f"file:{RUN_DB}?mode=ro", uri=True, check_same_thread=False)
    c = out_conn()
    todo = []
    for pid, grp in c.execute("SELECT post_id, arm_group FROM sample ORDER BY arm_group DESC, post_id"):
        arms = ["blind", "control"]
        for arm in arms:
            todo.append((pid, arm))
    done = set(c.execute("SELECT post_id, arm FROM results"))
    todo = [t for t in dict.fromkeys(todo) if t not in done]
    if limit:
        todo = todo[:limit]
    text = {}
    ids = list({p for p, _ in todo})
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        q = ",".join("?" * len(chunk))
        for pid, sub, title, body in run.execute(
                f"SELECT id, subreddit, title, full_text FROM raw_posts WHERE id IN ({q})", chunk):
            text[pid] = (sub, title, body)
    print(f"{len(todo)} calls to make", flush=True)

    # One event loop for all calls, with an asyncio semaphore and wait_for. (Runner.run_sync in worker
    # threads, one loop per thread sharing one HTTP client, can hang with no open connections.)
    import asyncio

    async def one(pid, arm, sem):
        sub, title, body = text[pid]
        err = None
        async with sem:
            for attempt in range(4):
                try:
                    r = await asyncio.wait_for(
                        Runner.run(agent, msg(sub, title, body, blind=(arm == "blind"))), timeout=90)
                    o = r.final_output
                    return pid, arm, NORM.get(str(getattr(o.branch, "value", o.branch)).upper(), str(o.branch)), \
                        getattr(o, "confidence", None), getattr(o, "reasoning", None)
                except Exception as e:  # noqa: BLE001 (includes asyncio.TimeoutError)
                    err = e
                    await asyncio.sleep(2 * (attempt + 1))
        raise RuntimeError(f"{pid}/{arm}: {err!r}")

    async def main():
        nonlocal_counts = {"ok": 0, "fail": 0}
        sem = asyncio.Semaphore(workers)
        for fut in asyncio.as_completed([one(p, a, sem) for p, a in todo]):
            try:
                pid, arm, lab, conf, why = await fut
                c.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?)",
                          (pid, arm, lab, conf, why, now()))
                nonlocal_counts["ok"] += 1
                if nonlocal_counts["ok"] % 20 == 0:
                    c.commit()
                if nonlocal_counts["ok"] % 100 == 0:
                    print(f"  {nonlocal_counts['ok']} done", flush=True)
            except Exception as e:  # noqa: BLE001
                nonlocal_counts["fail"] += 1
                print("FAIL", e, flush=True)
        return nonlocal_counts["ok"], nonlocal_counts["fail"]

    n_ok, n_fail = asyncio.run(main())
    c.commit()
    print(f"done: {n_ok} ok, {n_fail} failed")


def upper95(k, n):
    """Exact one-sided 95% upper bound on a binomial proportion (Clopper-Pearson), by bisection."""
    from math import comb
    if n == 0 or k == n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(comb(n, j) * mid ** j * (1 - mid) ** (n - j) for j in range(k + 1)) > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def stage_analyze():
    c = out_conn()
    run = sqlite3.connect(f"file:{RUN_DB}?mode=ro", uri=True)
    # category totals and original B2 rates from the full run
    tot, b2 = {}, {}
    for sub, lab, n in run.execute("""SELECT r.subreddit, t.triage_branch, COUNT(*) FROM pipeline_triage t
                                      JOIN raw_posts r ON r.id=t.post_id WHERE t.run_id='triage_real'
                                      GROUP BY 1, 2"""):
        g = GROUP.get((sub or "").lower())
        if g is None:
            continue
        tot[g] = tot.get(g, 0) + n
        if NORM.get(lab, lab) == "B2":
            b2[g] = b2.get(g, 0) + n
    res = {"categories": {}, "notes": [
        "Stratified sample: per category, posts the run labelled B2 and posts it did not.",
        "Estimated rate = P(orig B2) * P(B2 kept | orig B2) + P(orig non-B2) * P(B2 gained | orig non-B2).",
        "control arm = same input WITH the subreddit line, rerun now (temperature 0): measures run-to-run variation.",
        "Extra non-B2 posts (arm_group 'extra') are pooled with the stratified non-B2 posts of their category.",
        "gained_upper95_pct = exact one-sided 95% upper bound (Clopper-Pearson) on P(B2 gained | orig non-B2).",
        "est_B2_rate_upper95_pct plugs that bound into the estimated rate."]}
    rows = c.execute("""SELECT s.post_id, s.category, s.orig_label, rb.label, rc.label FROM sample s
                        LEFT JOIN results rb ON rb.post_id=s.post_id AND rb.arm='blind'
                        LEFT JOIN results rc ON rc.post_id=s.post_id AND rc.arm='control'
                        WHERE s.arm_group IN ('strat', 'extra')""").fetchall()
    for g in [t[0] for t in TAXONOMY]:
        R = [r for r in rows if r[1] == g and r[3] and r[4]]
        pos = [r for r in R if r[2] == "B2"]
        neg = [r for r in R if r[2] != "B2"]

        def keep(lst, i):
            return sum(1 for r in lst if r[i] == "B2") / len(lst) if lst else None

        p_orig = b2.get(g, 0) / tot[g]
        out = {"posts_in_category": tot[g], "orig_B2_rate_pct": round(100 * p_orig, 3),
               "n_sampled_B2": len(pos), "n_sampled_nonB2": len(neg)}
        for arm, i in (("blind", 3), ("control", 4)):
            k, gain = keep(pos, i), keep(neg, i)
            n_gain = sum(1 for r in neg if r[i] == "B2")
            gup = upper95(n_gain, len(neg))
            out[arm] = {
                "B2_kept_n": sum(1 for r in pos if r[i] == "B2"), "B2_gained_n": n_gain,
                "B2_gained_upper95_pct": round(100 * gup, 3),
                "est_B2_rate_upper95_pct": round(100 * (p_orig * k + (1 - p_orig) * gup), 3) if k is not None else None,
                "B2_kept_pct": round(100 * k, 1) if k is not None else None,
                "B2_gained_from_nonB2_pct": round(100 * gain, 2) if gain is not None else None,
                "est_B2_rate_pct": round(100 * (p_orig * k + (1 - p_orig) * gain), 3) if k is not None and gain is not None else None,
                "label_unchanged_pct": round(100 * sum(1 for r in R if r[i] == r[2]) / len(R), 1) if R else None,
            }
        res["categories"][g] = out
    # pooled B2-kept across the 4 categories (equal 250 B2 posts each)
    for arm, i in (("blind", 3), ("control", 4)):
        pos = [r for r in rows if r[2] == "B2" and r[3] and r[4]]
        res.setdefault("pooled_B2_kept_pct", {})[arm] = round(100 * sum(1 for r in pos if r[i] == "B2") / len(pos), 1)
    # pilot precision with and without the name (same day), against the annotator consensus
    lab = {x["post_id"]: (x["senior_author_label"].strip().upper(), x["research_fellow_label"].strip().upper())
           for x in csv.DictReader(open(PILOT, newline="", encoding="utf-8"))}
    res["pilot_B2_precision_vs_consensus"] = {"original_run_with_name": "83.7% (82/98)"}
    for arm in ("blind", "control"):
        pred = dict(c.execute("SELECT post_id, label FROM results WHERE arm=?", (arm,)))
        agreed = [(pid, a) for pid, (a, b) in lab.items() if a == b and pid in pred]
        tp = sum(1 for pid, g in agreed if pred[pid] == "B2" and g == "B2")
        fp = sum(1 for pid, g in agreed if pred[pid] == "B2" and g != "B2")
        res["pilot_B2_precision_vs_consensus"][arm] = {
            "tp": tp, "fp": fp, "precision_pct": round(100 * tp / (tp + fp), 1) if tp + fp else None,
            "n_agreed_scored": len(agreed)}
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "sample_extra", "run", "analyze"])
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"sample": lambda: stage_sample(a.n), "sample_extra": lambda: stage_sample_extra(a.n), "run": lambda: stage_run(a.limit, a.workers),
     "analyze": stage_analyze}[a.stage]()
