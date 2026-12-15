"""Score the Triage Agent's labels against the 300 dual-annotated pilot posts.

Supports "Setting 2: Real data", "Precision on real posts".
Reads the human labels (the senior clinical-genetics author and the research fellow, who annotated independently) from the pilot master CSV and the Triage Agent's
predictions (run_id 'triage_real') from the e2e run DB, read-only.

Reports, for the B2 class:
  - precision on posts where both annotators agree (the primary number),
  - recall on the same sample (not a population estimate: the sample was drawn per predicted class),
  - per-annotator precision, and a breakdown by community category.

Usage: python scripts/v3/triage_pilot_eval.py [--db PATH] [--out PATH]
"""
import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PILOT = REPO / "data/evaluation/Evalcheckpoint1_gptmini/eval_batch1_300_gptmini_master.csv"
DEFAULT_DB = Path("runs/RealDataArcticShift_e2e.db")
DEFAULT_OUT = REPO / "eval/v3/revision/triage_pilot_eval.json"
MAP = {"BRANCH_1": "B1", "BRANCH_2": "B2", "IRRELEVANT": "IRRELEVANT"}

sys.path.insert(0, str(REPO / "scripts/v3"))
from gen_manuscript_tables import TAXONOMY  # community -> category mapping used in the paper

GROUP_LC = {sub.lower(): g for g, subs in TAXONOMY for sub in subs}


def category_of(sub):
    return GROUP_LC.get((sub or "").lower(), "unmapped")


def prf(rows, gold_key, cls="B2"):
    tp = sum(1 for r in rows if r["pred"] == cls and r[gold_key] == cls)
    fp = sum(1 for r in rows if r["pred"] == cls and r[gold_key] != cls)
    fn = sum(1 for r in rows if r["pred"] != cls and r[gold_key] == cls)
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall_on_sample": r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()

    labels = list(csv.DictReader(open(PILOT, newline="", encoding="utf-8")))
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    pred = dict(con.execute(
        "SELECT post_id, triage_branch FROM pipeline_triage WHERE run_id='triage_real'").fetchall())

    rows, missing = [], 0
    for x in labels:
        p = pred.get(x["post_id"])
        if p is None:
            missing += 1
            continue
        rows.append({"post_id": x["post_id"], "sub": x["subreddit"], "pred": MAP.get(p, p),
                     "senior_author": x["senior_author_label"].strip().upper(), "research_fellow": x["research_fellow_label"].strip().upper(),
                     "pilot_mini": MAP.get(x["gptmini_label"].strip().upper(), x["gptmini_label"].strip().upper())})
    agreed = [r for r in rows if r["senior_author"] == r["research_fellow"]]
    for r in agreed:
        r["gold"] = r["senior_author"]

    res = {
        "n_pilot": len(labels), "n_with_run_prediction": len(rows), "missing_prediction": missing,
        "n_agreed": len(agreed),
        "run_matches_pilot_label": sum(1 for r in rows if r["pred"] == r["pilot_mini"]),
        "B2_vs_agreed": prf(agreed, "gold"),
        "B2_vs_senior_author": prf(rows, "senior_author"),
        "B2_vs_research_fellow": prf(rows, "research_fellow"),
        "by_category_vs_agreed": {},
        "caveat": ("Sample drawn 100 per predicted class (274 from an earlier Claude Sonnet-labelled "
                   "100/100/100 draw plus 26 random top-ups). Precision is defensible; recall on this "
                   "sample is not a population recall."),
    }
    cats = sorted({category_of(r["sub"]) for r in agreed})
    for c in cats:
        sub = [r for r in agreed if category_of(r["sub"]) == c]
        res["by_category_vs_agreed"][c] = {"n": len(sub), **prf(sub, "gold")}

    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
