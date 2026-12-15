"""Keyword triage baseline on the dual-annotated pilot posts.

Supports "Additional comparisons" (extended version, arXiv:2611.07054).
Rule: a post is B2 if it contains any of the 15 Branch-2 keywords below (case-insensitive substring),
which were chosen before the pilot labels existed. The rule is scored on the 268 posts where both
annotators agreed, beside the Triage Agent's predictions on the same posts (triage_pilot_eval.json).

Usage: python scripts/v3/keyword_baseline.py
Writes eval/v3/revision/keyword_baseline.json
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data/evaluation/Evalcheckpoint1_gptmini/eval_batch1_300_gptmini_master.csv"
PRISM = ROOT / "eval/v3/revision/triage_pilot_eval.json"
OUT = ROOT / "eval/v3/revision/keyword_baseline.json"

# The 15 Branch-2 keywords, fixed before the pilot labels existed
B2_TERMS = ["VUS", "variant of uncertain significance", "pathogenic variant", "likely pathogenic",
            "likely benign", "gene mutation", "dna results", "dna test", "genetic result", "ancestry dna",
            "reclassification", "reclassified", "ACMG", "ClinVar", "23andme result"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def main():
    rows = [r for r in csv.DictReader(PILOT.open()) if r["senior_author_label"] and r["senior_author_label"] == r["research_fellow_label"]]
    tp = fp = fn = 0
    for r in rows:
        text = f"{r['title']}\n{r['full_text']}".lower()
        pred = any(t.lower() in text for t in B2_TERMS)
        gold = r["senior_author_label"] == "B2"
        tp += pred and gold
        fp += pred and not gold
        fn += gold and not pred
    prism = json.loads(PRISM.read_text())["B2_vs_agreed"]
    res = {"n_agreed": len(rows), "terms": B2_TERMS,
           "keyword": {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                       "precision_ci95": wilson(tp, tp + fp), "recall_on_sample": round(tp / (tp + fn), 4)},
           "prism": {**prism, "precision_ci95": wilson(prism["tp"], prism["tp"] + prism["fp"])},
           "caveat": "Pilot drawn 100 per predicted class; recall on this sample is not a population recall."}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "terms"}, indent=1))


if __name__ == "__main__":
    main()
