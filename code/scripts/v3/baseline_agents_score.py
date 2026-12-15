"""Scores the off-the-shelf agent baselines against PRISM.

Supports "Experiments and Results", "Additional comparisons".

Pilot (268 agreed posts): B2 precision and recall on sample vs the agreed annotator label; an unparsed answer
counts as not B2. Candidates (123 outreach candidates): share routed to B2; gene and gene+variant match with
PRISM's extraction; among gene+variant matches, agreement of the agent's ClinVar buckets with
  now       : aggregate in the latest monthly release available when scoring, by PRISM's VariationID
  test date : archived aggregate at the test date (dated_split_archive_check.csv; not_in_release kept apart)
  changed   : archive split (real_change = changed, no_change = unchanged)
PRISM's own buckets are scored against the same truth for the side-by-side.

Usage: python scripts/v3/baseline_agents_score.py [--release 2026-10]
Reads runs/baseline_agents/{claude,codex,qwen}.jsonl; writes eval/v3/revision/baseline_agents_score.json
"""
import argparse
import csv
import json
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v3"))
from clinvar_lookup import _lenient_bucket  # noqa: E402
from dated_split_archive_check import fetch_release  # noqa: E402
from keyword_baseline import wilson  # noqa: E402

PILOT = ROOT / "data/evaluation/Evalcheckpoint1_gptmini/eval_batch1_300_gptmini_master.csv"
SPLIT = ROOT / "eval/v3/outreach_split.csv"
ARCHIVE = ROOT / "eval/v3/revision/dated_split_archive_check.csv"
PRISM_TRIAGE = ROOT / "eval/v3/revision/triage_pilot_eval.json"
DB = Path("runs/RealDataArcticShift_e2e_step2.db")
E1 = ROOT / "runs/baseline_agents"
OUT = ROOT / "eval/v3/revision/baseline_agents_score.json"
ARMS = ["claude", "codex", "qwen"]


def var_tokens(hgvs, rsid):
    t = set()
    for s in (hgvs or "", rsid or ""):
        s = str(s).lower().replace(" ", "")
        t |= {m.rstrip(".") for m in re.findall(r"[cp]\.[^,;()\[\]/]+", s)}
        t |= set(re.findall(r"rs\d+", s))
    return t


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def agree(pairs):
    """pairs: (agent, truth). Abstentions (agent None) are counted, not dropped."""
    n = len(pairs)
    return {"n": n, "agree": sum(a == t for a, t in pairs), "abstain": sum(a is None for a, _ in pairs),
            **{"rate": rate(sum(a == t for a, t in pairs), n)["rate"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=f"{date.today():%Y-%m}", help="latest monthly ClinVar release")
    a = ap.parse_args()

    out = {"release_now": None, "prereg": "measures fixed before the full runs"}
    runs = {arm: {json.loads(l)["post_id"]: json.loads(l) for l in (E1 / f"{arm}.jsonl").open()} for arm in ARMS}

    # pilot precision
    pilot = [r for r in csv.DictReader(PILOT.open()) if r["senior_author_label"] and r["senior_author_label"] == r["research_fellow_label"]]
    out["pilot"] = {"n_agreed": len(pilot), "prism": json.loads(PRISM_TRIAGE.read_text())["B2_vs_agreed"]}
    p = out["pilot"]["prism"]
    p["precision_ci95"] = wilson(p["tp"], p["tp"] + p["fp"])
    for arm in ARMS:
        tp = fp = fn = unparsed = 0
        for r in pilot:
            got = (runs[arm].get(r["post_id"]) or {}).get("parsed")
            unparsed += got is None
            pred = bool(got) and got.get("branch") == "BRANCH_2"
            gold = r["senior_author_label"] == "B2"
            tp += pred and gold
            fp += pred and not gold
            fn += gold and not pred
        out["pilot"][arm] = {"tp": tp, "fp": fp, "fn": fn, "unparsed": unparsed,
                             "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                             "precision_ci95": wilson(tp, tp + fp), "recall_on_sample": round(tp / (tp + fn), 4)}

    # candidates: PRISM extraction, archive truth, latest-release truth
    cand = [r["post_id"] for r in csv.DictReader(SPLIT.open())]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = ",".join("?" * len(cand))
    prism = {r[0]: dict(zip(["post_id", "gene", "hgvs", "rsid", "vid", "then", "now"], r)) for r in con.execute(
        f"SELECT post_id, gene_name, variant_hgvs, variant_rsid, clinvar_id, historical_bucket, current_bucket "
        f"FROM pipeline_branch2 WHERE post_id IN ({q})", cand)}
    con.close()
    arch = {r["post_id"]: r for r in csv.DictReader(ARCHIVE.open())}
    rel, latest = fetch_release(a.release, {str(v["vid"]) for v in prism.values()})
    out["release_now"] = rel
    now_truth = {pid: _lenient_bucket((latest.get(str(v["vid"])) or [None])[0]) for pid, v in prism.items()}
    out["truth_now_found"] = sum(v is not None for v in now_truth.values())

    def scored(pid, then, now, changed):
        st = arch[pid]["status"]
        return {"now": (now, now_truth[pid]) if now_truth[pid] else None,
                "then": (then, arch[pid]["aggregate_then"]) if st != "not_in_release" else None,
                "changed": (changed, st == "real_change") if st != "not_in_release" else None,
                "status": st}

    def summarize(items):
        return {"now_vs_latest_release": agree([s["now"] for s in items if s["now"]]),
                "test_date_vs_archive": agree([s["then"] for s in items if s["then"]]),
                "changed_vs_archive_split": agree([s["changed"] for s in items if s["changed"]]),
                "changed_on_not_in_release": [s["status"] for s in items].count("not_in_release")}

    out["candidates"] = {"n": len(cand), "archive_status": {k: sum(r["status"] == k for r in arch.values())
                                                            for k in ("real_change", "no_change", "not_in_release")}}
    out["candidates"]["prism"] = summarize([scored(pid, v["then"], v["now"], True) for pid, v in prism.items()])
    for arm in ARMS:
        b2 = gene = var = 0
        items, same = [], []
        for pid in cand:
            g = (runs[arm].get(pid) or {}).get("parsed") or {}
            if g.get("branch") != "BRANCH_2":
                continue
            b2 += 1
            pv = prism[pid]
            if not (g.get("gene_name") and str(g["gene_name"]).strip().upper() == str(pv["gene"]).strip().upper()):
                continue
            gene += 1
            if not var_tokens(g.get("variant_hgvs"), g.get("variant_rsid")) & var_tokens(pv["hgvs"], pv["rsid"]):
                continue
            var += 1
            items.append(scored(pid, g.get("classification_at_test_date"), g.get("classification_now"),
                                g.get("changed")))
            same.append(scored(pid, pv["then"], pv["now"], True))
        out["candidates"][arm] = {"routed_B2": rate(b2, len(cand)), "gene_match": rate(gene, len(cand)),
                                  "gene_variant_match": rate(var, len(cand)), **summarize(items),
                                  "prism_on_same_variants": summarize(same)}

    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
