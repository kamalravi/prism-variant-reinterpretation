"""Score the outreach baselines and the Outreach Coach Agent's contribution (judge results).

Supports "Experiments and Results", "Additional comparisons".
Per arm (93 held-out cases): judge fit_to_send rate, all-six-dimension pass rate (95% Wilson CI) and
per-dimension pass rates. Primary contrast: coach vs no_coach on fit_to_send, paired by case (exact
McNemar). Secondary: template vs reported. Judge validity: on the 30 clinician-rated Step 4 messages,
judge vs clinician fit_to_send (percent agreement, Cohen's kappa), using the same clinician file the
Step 4 numbers come from.

Usage: python scripts/v3/outreach_judge_score.py
Reads runs/outreach_judge/judge.jsonl; writes eval/v3/revision/outreach_judge_score.json
"""
import json
import sys
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v3"))
from keyword_baseline import wilson  # noqa: E402

JUDGE = ROOT / "runs/outreach_judge/judge.jsonl"
CLIN = ROOT / "eval/v3/outreach_step4/clinician_review_step4.xlsx"
OUT = ROOT / "eval/v3/revision/outreach_judge_score.json"
DIMS = ["factual", "noncoercive", "nonalarming", "nooverreach", "explanatory", "contextualized"]
ARMS = ["template", "no_coach", "coach", "reported"]


def mcnemar(a, b):
    """Exact two-sided McNemar on paired 0/1 outcomes; returns discordant counts and p."""
    b10 = sum(x == 1 and y == 0 for x, y in zip(a, b))
    b01 = sum(x == 0 and y == 1 for x, y in zip(a, b))
    n = b10 + b01
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b10, b01) + 1)) / 2 ** n) if n else 1.0
    return {"a_only": b10, "b_only": b01, "p_exact": float(f"{p:.3g}")}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"n": n, "agree": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else None}


def main():
    rows = [json.loads(l) for l in JUDGE.open()]
    s = {(r["arm"], r["post_id"]): r["scores"] for r in rows if r.get("scores")}
    out = {"n_scored": len(s), "arms": {}}
    for arm in ARMS:
        sc = [v for (a, _), v in s.items() if a == arm]
        n = len(sc)
        fit = sum(v["fit_to_send"] for v in sc)
        six = sum(all(v[d] for d in DIMS) for v in sc)
        out["arms"][arm] = {"n": n, "fit_to_send": {"k": fit, "rate": round(fit / n, 4), "ci95": wilson(fit, n)},
                            "all_six": {"k": six, "rate": round(six / n, 4), "ci95": wilson(six, n)},
                            "per_dim": {d: round(sum(v[d] for v in sc) / n, 4) for d in DIMS}}
    ids = sorted({p for a, p in s if a == "coach"} & {p for a, p in s if a == "no_coach"})
    out["coach_vs_no_coach"] = {"n_pairs": len(ids), **mcnemar([s["coach", p]["fit_to_send"] for p in ids],
                                                               [s["no_coach", p]["fit_to_send"] for p in ids])}
    ids = sorted({p for a, p in s if a == "template"} & {p for a, p in s if a == "reported"})
    out["reported_vs_template"] = {"n_pairs": len(ids),
                                   **mcnemar([s["reported", p]["fit_to_send"] for p in ids],
                                             [s["template", p]["fit_to_send"] for p in ids])}
    clin = pd.read_excel(CLIN)
    pairs = [(int(r.fit_to_send), s["reported", r.post_id]["fit_to_send"]) for r in clin.itertuples()
             if ("reported", r.post_id) in s]
    out["judge_vs_clinician_fit"] = {**kappa([c for c, _ in pairs], [j for _, j in pairs]),
                                     "clinician_fit": sum(c for c, _ in pairs), "judge_fit": sum(j for _, j in pairs)}
    out["judge_vs_clinician_dims"] = {
        d: kappa([int(getattr(r, d)) for r in clin.itertuples()],
                 [s["reported", r.post_id][d] for r in clin.itertuples()]) for d in DIMS}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
