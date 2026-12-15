"""Off-the-shelf agents vs PRISM on the same posts.

Supports "Experiments and Results", "Additional comparisons".

Each agent gets ONE instruction per post: the pipeline's own triage instructions and Branch-2 extraction
rules (verbatim, imported from src/agents), plus a request to report the ClinVar classification at the
test date and now, using its own means. What differs from PRISM: one agent call instead of separate
steps, and no programmatic ClinVar lookup.

Posts (420 unique = 300 + 123 with 3 in both; a shared post is run once and scored in both sets):
  pilot      the 300 dual-annotated pilot posts (annotator labels; triage precision)
  candidate  the 123 outreach candidates (variant + ClinVar then/now)

Arms:
  claude  Claude Code CLI as a baseline, `claude -p --model claude-sonnet-4-6`, tools WebSearch + WebFetch only
  codex   Codex CLI as a baseline, `codex exec`, read-only sandbox, live web search
  qwen    qwen3:14b via local Ollama, no tools, answers from memory

Usage:
  python scripts/v3/baseline_agents_run.py --arm claude --limit 3      # small trial run
  python scripts/v3/baseline_agents_run.py --arm claude --workers 4    # full run (resumable)
Output: runs/baseline_agents/<arm>.jsonl (one JSON object per post; reruns skip completed posts)
"""
import argparse
import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.agents.triage_agent import TRIAGE_INSTRUCTIONS  # noqa: E402

PILOT = ROOT / "data/evaluation/Evalcheckpoint1_gptmini/eval_batch1_300_gptmini_master.csv"
SPLIT = ROOT / "eval/v3/outreach_split.csv"
DB = Path("runs/RealDataArcticShift_e2e_step2.db")
OUTDIR = Path("runs/baseline_agents")
TIMEOUT = 600
CLAUDE_MODEL = "claude-sonnet-4-6"   # what `--model sonnet` resolved to in Claude Code 2.1.175 on 2026-10-28
CODEX_MODEL = "gpt-6-astra"   # Codex CLI v0.157.1 default model on 2026-10-28, pinned for reruns

# Branch-2 field definitions and case-type rules, verbatim from src/agents/branch2_agent.py (the tool
# section is replaced by the ClinVar request below, since the agent has no PRISM lookup tool).
from src.agents.branch2_agent import BRANCH2_INSTRUCTIONS  # noqa: E402
B2_RULES = BRANCH2_INSTRUCTIONS.split("Tool usage (secondary):")[0].rstrip()

TASK = f"""You will be given a Reddit post. Do the following two parts and return one JSON object.

PART 1. TRIAGE. Use these instructions exactly:
<<<
{TRIAGE_INSTRUCTIONS.split("Return ONLY valid JSON")[0].rstrip()}
>>>

PART 2. If and only if your triage branch is BRANCH_2, extract the genetic details using these rules:
<<<
{B2_RULES}
>>>
Then find the variant's ClinVar classification (the aggregate interpretation shown on the ClinVar
record) at two times: (a) at the patient's test date (use stated_test_date if given, otherwise the
date the post was written, given below), and (b) now. {{lookup_note}}
Use one of these buckets for each: "P+LP" (pathogenic or likely pathogenic), "B+LB" (benign or likely
benign), "VUS" (uncertain significance), "CONFLICTING" (conflicting interpretations), or null if you
cannot determine it. Then say whether the classification changed between (a) and (b).

Return ONLY one JSON object, no markdown, with these keys:
{{{{
  "branch": "BRANCH_1" | "BRANCH_2" | "IRRELEVANT",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<one sentence>",
  "gene_name": <string or null>,
  "variant_hgvs": <string or null>,
  "variant_rsid": <string or null>,
  "stated_test_date": <string or null>,
  "clinvar_variation_id": <string or null>,
  "classification_at_test_date": "P+LP" | "B+LB" | "VUS" | "CONFLICTING" | null,
  "classification_now": "P+LP" | "B+LB" | "VUS" | "CONFLICTING" | null,
  "changed": true | false | null
}}}}
For non-BRANCH_2 posts, set every Part 2 field to null.
"""

LOOKUP_NOTE = {
    "claude": "You may search the web (for example the ClinVar website) to find these.",
    "codex": "You may search the web (for example the ClinVar website) to find these.",
    "qwen": "You have no web access; answer from your own knowledge.",
}


def posts():
    rows = {}
    for r in csv.DictReader(PILOT.open()):
        rows[r["post_id"]] = {"post_id": r["post_id"], "subreddit": r["subreddit"], "title": r["title"],
                              "full_text": r["full_text"], "sets": ["pilot"]}
    cand = [r["post_id"] for r in csv.DictReader(SPLIT.open())]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = ",".join("?" * len(cand))
    for pid, sub, title, text, cutc in con.execute(
            f"SELECT id, subreddit, title, full_text, created_utc FROM raw_posts WHERE id IN ({q})", cand):
        if pid in rows:
            rows[pid]["sets"].append("candidate")
        else:
            rows[pid] = {"post_id": pid, "subreddit": sub, "title": title, "full_text": text,
                         "sets": ["candidate"]}
        rows[pid]["created_utc"] = cutc
    con.close()
    return list(rows.values())


def user_message(p):
    when = ""
    if p.get("created_utc"):
        when = datetime.fromtimestamp(float(p["created_utc"]), timezone.utc).strftime("%Y-%m-%d")
    return (f"Post written on: {when or 'unknown'}\n"
            f"Subreddit: r/{p.get('subreddit') or 'unknown'}\nTitle: {p.get('title') or ''}\n\n"
            f"Post:\n{(p.get('full_text') or '')[:3000]}")


def prompt_for(arm, p):
    return TASK.format(lookup_note=LOOKUP_NOTE[arm]) + "\n\n=== POST ===\n" + user_message(p)


def parse_json(text):
    t = (text or "").strip()
    if "```" in t:
        t = t.split("```")[1].removeprefix("json").strip() if t.count("```") >= 2 else t
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1]) if i >= 0 and j > i else None


def run_claude(prompt, workdir):
    cmd = ["claude", "-p", "--model", CLAUDE_MODEL, "--output-format", "json",
           "--allowedTools", "WebSearch,WebFetch", "--disallowedTools", "Bash,Edit,Write,Read,Glob,Grep,Task"]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=TIMEOUT, cwd=workdir)
    meta = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    usage = {k: meta.get(k) for k in ("total_cost_usd", "num_turns", "duration_ms", "session_id")}
    usage["model_usage"] = list((meta.get("modelUsage") or {}).keys())
    return meta.get("result", r.stdout[-4000:]), usage, r.stderr[-1000:]


def run_codex(prompt, workdir):
    out = Path(workdir) / "last.txt"
    cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-m", CODEX_MODEL,
           "-c", 'web_search="live"', "-C", workdir, "-o", str(out), "-"]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=TIMEOUT)
    text = out.read_text() if out.exists() else r.stdout[-4000:]
    header = (r.stderr or "").split("\nuser\n")[0][-600:]   # codex prints model, provider, effort here
    return text, {"codex_header": header, "web_search_calls": (r.stderr or "").count("web search")}, None


def run_qwen(prompt, workdir):
    body = json.dumps({"model": "qwen3:14b", "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "think": False, "format": "json",
                       "options": {"temperature": 0, "num_ctx": 8192}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        d = json.loads(resp.read())
    usage = {k: d.get(k) for k in ("model", "eval_count", "prompt_eval_count", "total_duration")}
    return d["message"]["content"], usage, ""


RUNNERS = {"claude": run_claude, "codex": run_codex, "qwen": run_qwen}
VERSION_CMD = {"claude": ["claude", "--version"], "codex": ["codex", "--version"], "qwen": ["ollama", "--version"]}


def write_manifest(a, out, allp):
    """Everything needed to rerun this arm: prompt template + hash, inputs, tool version, command."""
    template = TASK.format(lookup_note=LOOKUP_NOTE[a.arm])
    try:
        tool_version = subprocess.run(VERSION_CMD[a.arm], capture_output=True, text=True).stdout.strip()
    except OSError:
        tool_version = None
    man = {"experiment": "E1 off-the-shelf agents", "arm": a.arm, "started": datetime.now(timezone.utc).isoformat(),
           "command": " ".join(sys.argv), "tool_version": tool_version,
           "model": {"claude": f"{CLAUDE_MODEL} via Claude Code, WebSearch + WebFetch",
                     "codex": f"{CODEX_MODEL} via Codex CLI, live web search (lab OpenAI key)", "qwen": "qwen3:14b (Ollama), temperature 0"}[a.arm],
           "prompt_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
           "prompt_template": template,
           "inputs": {"pilot_csv": str(PILOT.relative_to(ROOT)), "candidate_split": str(SPLIT.relative_to(ROOT)),
                      "posts_db": DB.name, "n_posts": len(allp),
                      "post_ids": [[p["post_id"], p["sets"]] for p in allp]}}
    out.with_name(out.stem + "_manifest.json").write_text(json.dumps(man, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=RUNNERS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N posts only")
    a = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / (f"{a.arm}_smoke.jsonl" if a.limit else f"{a.arm}.jsonl")
    done = set()
    if out.exists():
        for line in out.open():
            try:
                d = json.loads(line)
                if d.get("parsed") is not None:
                    done.add(d["post_id"])
            except json.JSONDecodeError:
                pass
    allp = posts()
    todo = [p for p in allp if p["post_id"] not in done]
    if a.limit:  # small trial run: mix pilot and candidate posts
        cand = [p for p in todo if "candidate" in p["sets"]]
        todo = cand[:max(1, a.limit // 3)] + [p for p in todo if "candidate" not in p["sets"]][:a.limit]
        todo = todo[:a.limit]
    write_manifest(a, out, allp)
    print(f"[{a.arm}] {len(todo)} posts to run ({len(done)} already done) -> {out}", flush=True)
    lock = threading.Lock()
    t_start = time.time()
    n_ok = 0

    def one(p):
        nonlocal n_ok
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="e1_") as wd:
            try:
                text, usage, err = RUNNERS[a.arm](prompt_for(a.arm, p), wd)
                parsed = parse_json(text)
            except Exception as e:  # keep going; a rerun retries posts without a parsed result
                text, usage, err, parsed = "", {}, f"{type(e).__name__}: {e}", None
        rec = {"post_id": p["post_id"], "sets": p["sets"], "arm": a.arm, "parsed": parsed,
               "raw": text[-4000:] if parsed is None else None, "usage": usage, "stderr": err or None,
               "seconds": round(time.time() - t0, 1), "ts": datetime.now(timezone.utc).isoformat()}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            n_ok += parsed is not None
            k = n_ok
        print(f"  {p['post_id']} {'ok' if parsed else 'FAIL'} {rec['seconds']}s "
              f"[{k} ok, {time.time() - t_start:.0f}s elapsed]", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, todo))
    print(f"[{a.arm}] finished: {n_ok}/{len(todo)} parsed in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
