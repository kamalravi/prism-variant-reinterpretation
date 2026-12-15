"""Monthly post volume and incremental-run cost.

Supports Discussion, "Path to deployment".
Counts real posts per month in the corpus DB and prices an incremental monthly triage run at the
per-post triage cost (\CostPerPost in results_macros.tex). The corpus ends 2026-06-27, so June 2026
is partial and excluded from the recent mean.

Usage: python scripts/v3/monthly_volume.py
Writes eval/v3/revision/monthly_volume.json
"""
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = Path("runs/RealDataArcticShift_e2e.db")
MACROS = ROOT / "docs/manuscript/paper/results_macros.tex"
OUT = ROOT / "eval/v3/revision/monthly_volume.json"


def macro(name):
    return float(re.search(r"\\newcommand\{\\" + name + r"\}\{([\d.]+)\}", MACROS.read_text()).group(1))


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    months = dict(con.execute("SELECT strftime('%Y-%m', created_utc, 'unixepoch') m, COUNT(*) FROM raw_posts "
                              "GROUP BY m ORDER BY m").fetchall())
    total = con.execute("SELECT COUNT(*) FROM raw_posts").fetchone()[0]
    con.close()
    per_post = macro("CostPerPost")
    recent = [months[m] for m in ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05")]
    last12 = [months[m] for m in sorted(months) if "2025-06" <= m <= "2026-05"]
    mean_recent = sum(recent) / len(recent)
    res = {"n_posts": total, "cost_per_post_usd": per_post,
           "full_triage_rerun_usd": round(total * per_post, 2),
           "mean_posts_per_month_2026_01_to_05": round(mean_recent),
           "mean_posts_per_month_last12_to_2026_05": round(sum(last12) / len(last12)),
           "incremental_monthly_triage_usd": round(mean_recent * per_post, 2),
           "months": months, "note": "2026-06 is partial (corpus ends 2026-06-27)."}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "months"}, indent=1))


if __name__ == "__main__":
    main()
