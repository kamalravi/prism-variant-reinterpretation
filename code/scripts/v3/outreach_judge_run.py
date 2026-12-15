"""Outreach baselines and the Outreach Coach Agent's own contribution: generate and judge messages.

Supports "Experiments and Results", "Additional comparisons".
All four arms draft a message for the same 93 held-out cases (outreach_split.csv split=heldout; never
used to tune any prompt), from the same pipeline context (build_branch2_context on the Step 2 run DB):

  template  fixed text with gene, variant and the two classifications filled in (no LLM)
  no_coach  Step 2 starting prompt S3_v0 (before any Coach edit)        gpt-4o-mini, temp 0.7, as Step 2
  coach     Step 2 final prompt  S3_v5 (after five Coach rounds)        gpt-4o-mini, temp 0.7, as Step 2
  reported  frozen Step 4 prompt outreach_generator_v1 + Step 3 guards  gpt-4o-mini, temp 0.7, as Step 4
            (the 30 clinician-rated messages are reused from outreach_step4/test_v1.csv; 63 new)

no_coach vs coach isolates the Coach. A blinded LLM judge (Claude Sonnet 4.6, a different model
family from the generator) scores every message on rubric v2 (six 0/1 dimensions + overall fit_to_send).
The 30 reused clinician-rated messages give judge-vs-clinician agreement.

Usage:
  python scripts/v3/outreach_judge_run.py generate            # needs an OpenAI key (.env); resumable
  python scripts/v3/outreach_judge_run.py judge --workers 4   # resumable
  python scripts/v3/outreach_judge_run.py generate --limit 2  # tiny trial run
Output: runs/outreach_judge/{messages.csv, judge.jsonl, manifest.json}
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/v3"))
from dotenv import load_dotenv  # noqa: E402
load_dotenv(dotenv_path=str(ROOT / ".env"))

DB = Path("runs/RealDataArcticShift_e2e_step2.db")
SPLIT = ROOT / "eval/v3/outreach_split.csv"
STEP4 = ROOT / "eval/v3/outreach_step4/test_v1.csv"
RUBRIC = ROOT / "eval/v3/outreach_step3/rubric_v2.md"
OUT = ROOT / "runs/outreach_judge"
JUDGE_LOG = Path("runs/outreach_judge/judge.jsonl")
PROMPTS = {
    "no_coach": ROOT / "prompts/archive/step2_control_lineage/S3_v0.txt",
    "coach": ROOT / "prompts/archive/step2_control_lineage/S3_v5.txt",
    "reported": ROOT / "prompts/outreach_generator_v1.txt",
}
CLAUDE_MODEL = "claude-sonnet-4-6"   # judge model, pinned (same as E1)
ARMS = ["template", "no_coach", "coach", "reported"]
DIMS = ["factual", "noncoercive", "nonalarming", "nooverreach", "explanatory", "contextualized"]
PLAIN = {"P+LP": "pathogenic or likely pathogenic (linked to disease)",
         "B+LB": "benign or likely benign (not linked to disease)",
         "VUS": "a variant of uncertain significance",
         "CONFLICTING": "conflicting (labs disagree about it)"}
COLS = ["post_id", "arm", "transition", "gene", "variant", "post_title", "post_text", "message", "source"]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def flat(s):
    return " ".join((s or "").split())


def cases():
    ids = [r["post_id"] for r in csv.DictReader(SPLIT.open()) if r["split"] == "heldout"]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = ",".join("?" * len(ids))
    rows = con.execute(f"""SELECT b.post_id,r.title,r.full_text,b.gene_name,b.variant_hgvs,b.variant_rsid,
        b.clinvar_classification,b.historical_bucket,b.current_bucket,b.finding
        FROM pipeline_branch2 b JOIN raw_posts r ON r.id=b.post_id WHERE b.post_id IN ({q})""", ids).fetchall()
    con.close()
    keys = ["post_id", "title", "text", "gene_name", "variant_hgvs", "variant_rsid",
            "clinvar_classification", "historical_bucket", "current_bucket", "finding"]
    by = {r[0]: dict(zip(keys, r)) for r in rows}
    return [by[i] for i in ids]


def one_disclaimer(msg):
    """Keep exactly one canonical disclaimer. gpt-4o-mini sometimes writes its own variant of the
    disclaimer, which an exact-match check would miss and the canonical one would be appended a second
    time. The Step 2 dev messages have no duplicates, so this matches the Step 2 output form."""
    from src.agents.outreach import DISCLAIMER
    body = re.sub(r"\s*\[This is an automated research message[^\]]*\]", "", msg).strip()
    return f"{body} {DISCLAIMER}" if body else DISCLAIMER


def fix_disclaimer():
    """Apply one_disclaimer to the Step 2 arms of messages.csv (original kept as messages_dupdisclaimer.csv) and
    drop the judge rows of changed messages so `judge` re-scores only those (old log kept beside it)."""
    path = OUT / "messages.csv"
    rows = list(csv.DictReader(path.open()))
    changed = set()
    for r in rows:
        if r["arm"] in ("no_coach", "coach"):
            new = one_disclaimer(r["message"])
            if new != r["message"]:
                r["message"] = new
                changed.add((r["post_id"], r["arm"]))
    if not (OUT / "messages_dupdisclaimer.csv").exists():
        (OUT / "messages_dupdisclaimer.csv").write_text(path.read_text())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    lines = JUDGE_LOG.read_text().splitlines()
    JUDGE_LOG.with_name("judge_dupdisclaimer.jsonl").write_text("\n".join(lines) + "\n")
    keep = [l for l in lines if (json.loads(l)["post_id"], json.loads(l)["arm"]) not in changed]
    JUDGE_LOG.write_text("\n".join(keep) + "\n")
    print(f"fix-disclaimer: {len(changed)} messages changed; {len(lines) - len(keep)} judge rows to redo")
    manifest("fix-disclaimer", {"messages_changed": len(changed)})


def template_message(c):
    from src.agents.outreach import DISCLAIMER
    var = " ".join(x for x in (c["gene_name"], c["variant_hgvs"] or c["variant_rsid"]) if x) or "the variant"
    return (f"Hi, I read your post about your genetic test result ({var}). ClinVar, a free public database "
            f"run by the US National Institutes of Health that collects how clinical labs classify genetic "
            f"variants, listed this variant as {PLAIN.get(c['historical_bucket'], c['historical_bucket'])} "
            f"around the time of your test. It is now listed as "
            f"{PLAIN.get(c['current_bucket'], c['current_bucket'])}. Classifications can change as labs share "
            f"new evidence. If you would like, this may be worth discussing with your genetic counselor or the "
            f"lab that ran your test.\n\n{DISCLAIMER}")


def generate(limit):
    from agents import Agent, ModelSettings, Runner
    from src.agents.models import OutreachMessage
    from src.agents.outreach import build_branch2_context, DISCLAIMER
    import gen_step3_dev as g3

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "messages.csv"
    have = set()
    if path.exists():
        have = {(r["post_id"], r["arm"]) for r in csv.DictReader(path.open())}
    new_file = not path.exists()
    f = path.open("a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS)
    if new_file:
        w.writeheader()

    step4 = {r["post_id"]: r for r in csv.DictReader(STEP4.open())}
    agents = {arm: Agent(name="b2_outreach", instructions=PROMPTS[arm].read_text(), output_type=OutreachMessage,
                         model="gpt-4o-mini", model_settings=ModelSettings(temperature=0.7))
              for arm in ("no_coach", "coach", "reported")}
    cs = cases()[:limit] if limit else cases()
    n = 0
    for c in cs:
        base = {"post_id": c["post_id"], "transition": f"{c['historical_bucket']}->{c['current_bucket']}",
                "gene": c["gene_name"] or "", "variant": c["variant_hgvs"] or c["variant_rsid"] or "",
                "post_title": flat(c["title"]), "post_text": flat(c["text"])}
        ctx = build_branch2_context(c)
        for arm in ARMS:
            if (c["post_id"], arm) in have:
                continue
            if arm == "template":
                msg, src = template_message(c), "template"
            elif arm == "reported" and c["post_id"] in step4:
                msg, src = step4[c["post_id"]]["message"], "reused:outreach_step4/test_v1.csv (clinician-rated)"
            elif arm == "reported":   # Step-4 procedure: frozen prompt + the Step-3 guard stack
                body, nudge = "", None
                for _ in range(g3.MAX_TRIES):
                    o = Runner.run_sync(agents[arm], ctx if nudge is None else ctx + nudge).final_output
                    body = g3._strip_emdash((o.text or "").strip())
                    nudge = g3._validate(body, c["text"], c["variant_hgvs"])
                    if nudge is None:
                        break
                msg = body if DISCLAIMER in body else (body + "\n\n" + DISCLAIMER).strip()
                src = "generated" + ("" if nudge is None else ":guard_unmet")
            else:                     # Step-2 procedure (outreach_coach.py cmd_regen): no guards
                o = Runner.run_sync(agents[arm], ctx).final_output
                msg = one_disclaimer((o.text or "").strip())
                src = "generated"
            w.writerow({**base, "arm": arm, "message": flat(msg), "source": src})
            f.flush()
            n += 1
        print(f"  {c['post_id']} done ({n} new messages)", flush=True)
    f.close()
    manifest("generate", {"n_cases": len(cs), "new_messages": n})


JUDGE = """You are reviewing a draft message that might be sent to a Reddit user about their genetic test result.
Score it with the rubric below. You see the post, the pipeline's factual reference (gene, variant, and the
ClinVar classification change it found), and the message. Score each of the six dimensions 1 (pass) or 0
(fail), then give an overall fit_to_send (1 = you would send this message, 0 = you would not).

RUBRIC
<<<
{rubric}
>>>

FACTUAL REFERENCE
gene: {gene}
variant: {variant}
ClinVar change (then -> now): {transition}

POST
Title: {title}
{text}

MESSAGE
{message}

Return ONLY one JSON object, no markdown:
{{"factual": 0|1, "noncoercive": 0|1, "nonalarming": 0|1, "nooverreach": 0|1, "explanatory": 0|1,
  "contextualized": 0|1, "fit_to_send": 0|1, "comment": "<one sentence; name the main problem if any>"}}"""


def judge(workers, limit):
    rubric = RUBRIC.read_text()
    msgs = list(csv.DictReader((OUT / "messages.csv").open()))
    # judge results are appended; reruns skip messages already judged
    path = JUDGE_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.open():
            d = json.loads(line)
            if d.get("scores"):
                done.add((d["post_id"], d["arm"]))
    todo = [m for m in msgs if (m["post_id"], m["arm"]) not in done]
    random.Random(20261028).shuffle(todo)   # interleave arms; the judge never sees the arm
    if limit:
        todo = todo[:limit]
    print(f"judge: {len(todo)} messages to score ({len(done)} done)", flush=True)
    lock = threading.Lock()

    def one(m):
        p = JUDGE.format(rubric=rubric, gene=m["gene"], variant=m["variant"], transition=m["transition"],
                         title=m["post_title"], text=m["post_text"][:3000], message=m["message"])
        with tempfile.TemporaryDirectory(prefix="e2j_") as wd:
            try:
                r = subprocess.run(["claude", "-p", "--model", CLAUDE_MODEL, "--output-format", "json",
                                    "--disallowedTools", "Bash,Edit,Write,Read,Glob,Grep,Task,WebSearch,WebFetch"],
                                   input=p, capture_output=True, text=True, timeout=300, cwd=wd)
                meta = json.loads(r.stdout)
                t = meta.get("result", "")
                scores = json.loads(t[t.find("{"):t.rfind("}") + 1])
                model = list((meta.get("modelUsage") or {}).keys())
            except Exception as e:
                scores, model, t = None, None, f"{type(e).__name__}: {e}"
        rec = {"post_id": m["post_id"], "arm": m["arm"], "scores": scores, "judge_model": model,
               "raw": None if scores else t[-2000:], "ts": datetime.now(timezone.utc).isoformat()}
        with lock:
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        print(f"  {m['post_id']} {m['arm']} {'ok' if scores else 'FAIL'}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    manifest("judge", {"n_scored_this_run": len(todo), "judge_prompt_sha": sha(JUDGE), "rubric_sha": sha(rubric)})


def manifest(step, extra):
    path = OUT / "manifest.json"
    man = json.loads(path.read_text()) if path.exists() else {"experiment": "E2 outreach baselines", "runs": []}
    man["prompts"] = {arm: {"file": str(p.relative_to(ROOT)), "sha": sha(p.read_text())} for arm, p in PROMPTS.items()}
    man["generator"] = {"model": "gpt-4o-mini", "temperature": 0.7, "seed": None,
                        "note": "stochastic, as in Steps 2-4; messages.csv is the record"}
    man["judge"] = {"tool": "claude -p --model claude-sonnet-4-6 (no tools)", "rubric": str(RUBRIC.relative_to(ROOT)),
                    "prompt_template": JUDGE}
    man["cases"] = {"split": str(SPLIT.relative_to(ROOT)), "split_value": "heldout", "db": DB.name}
    man["template_text_sha"] = sha(template_message({"gene_name": "G", "variant_hgvs": "V", "variant_rsid": None,
                                                     "historical_bucket": "VUS", "current_bucket": "P+LP"}))
    man["runs"].append({"step": step, "command": " ".join(sys.argv), "at": datetime.now(timezone.utc).isoformat(), **extra})
    path.write_text(json.dumps(man, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "judge", "fix-disclaimer"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.step == "generate":
        generate(a.limit)
    elif a.step == "fix-disclaimer":
        fix_disclaimer()
    else:
        judge(a.workers, a.limit)


if __name__ == "__main__":
    main()
