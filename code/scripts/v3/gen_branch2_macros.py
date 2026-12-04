#!/usr/bin/env python3
"""Generate the branch-2 paper artifacts from the pipeline-produced DBs -- so every
branch-2 number in the manuscript traces to `run_full_e2e.py`, not a hand-typed value
(reproducibility standing order).

Reads:
  - REAL pipeline DB   (pipeline_branch2)              -> funnel + per-status + outreach direction
  - CONTROL pipeline DB (pipeline_branch2 + e2e_answer_key) -> Setting-1 resolution accuracy
Writes:
  - eval/v3/branch2_funnel.csv                         (provenance)
  - docs/manuscript/paper/branch2_macros.tex          (funnel + direction + Setting-1)
  - docs/manuscript/paper/branch2_status_macros.tex   (per-status \St*; SKIPPED with --freeze-status)
  - docs/manuscript/paper/tables/b2_outreach_split.tex (outreach pool: from->to transitions)

  venv-prism/bin/python scripts/v3/gen_branch2_macros.py [REAL_DB] [CONTROL_DB] \
      [--source SET] [--freeze-status]
    --source SET     restrict the REAL branch-2 rows to raw_posts.source_set=SET
                     (e.g. 'real' for the mixed Step-2 control+real DB)
    --freeze-status  do NOT rewrite branch2_status_macros.tex (leave it frozen)
"""
import sys, sqlite3, csv, pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
argv = sys.argv[1:]
SOURCE = None
if "--source" in argv:
    i = argv.index("--source"); SOURCE = argv[i + 1]; del argv[i:i + 2]
FREEZE_STATUS = "--freeze-status" in argv
if FREEZE_STATUS:
    argv.remove("--freeze-status")
# Defaults are the RUN OF RECORD (see docs/manuscript/PROVENANCE.md). The step2 DB holds the
# real branch-2 pass AND the injected control spike, so the real-corpus numbers REQUIRE
# source_set='real'. The old default (..._pipeline.db, no source filter) silently produced
# \BTwoOutreach 120 instead of 123 -- do not reintroduce it.
REAL = argv[0] if len(argv) > 0 else "runs/RealDataArcticShift_e2e_step2.db"
CTRL = argv[1] if len(argv) > 1 else "runs/control_e2e_pipeline.db"
if SOURCE is None:
    SOURCE = "real"
print(f"[provenance] REAL={pathlib.Path(REAL).name}  CTRL={pathlib.Path(CTRL).name}  source_set={SOURCE}")

def tex(n):  # LaTeX thousands
    return f"{n:,}".replace(",", "{,}")

# ── REAL: funnel + per-status + direction (optionally restricted to one source_set) ──
con = sqlite3.connect(REAL)
if SOURCE:
    R = con.execute("""SELECT b.clinvar_status, b.historical_bucket, b.current_bucket
        FROM pipeline_branch2 b JOIN raw_posts r ON r.id=b.post_id
        WHERE r.source_set=?""", (SOURCE,)).fetchall()
else:
    R = con.execute("SELECT clinvar_status, historical_bucket, current_bucket FROM pipeline_branch2").fetchall()
sc = Counter(r[0] for r in R)
RESOLVED = ("confirmed", "resolved_unverified")
resolved = [r for r in R if r[0] in RESOLVED]
both = [r for r in resolved if r[1] and r[2]]
unchanged = [r for r in both if r[1] == r[2]]
outreach = [r for r in both if r[1] != r[2]]
no_hist = [r for r in resolved if (not r[1]) and r[2]]          # current known, no as-of anchor
unmapped_sig = [r for r in resolved if not r[2]]               # resolved but current has no bucket
direction = Counter(r[2] for r in outreach)                    # by the 'now' bucket
# % of resolved real posts whose CURRENT ClinVar bucket is CONFLICTING (same "% conflicting"
# definition as the master table's \MasterConflictingPct, for an apples-to-apples contrast).
resolved_bucketed = [r for r in resolved if r[2]]
real_conflicting_pct = 100.0 * sum(1 for r in resolved_bucketed if r[2] == "CONFLICTING") / len(resolved_bucketed)

# ── REAL: extraction case-type distribution (source-filtered) ──
if SOURCE:
    CT = dict(con.execute("""SELECT b.case_type, COUNT(*) FROM pipeline_branch2 b
        JOIN raw_posts r ON r.id=b.post_id WHERE r.source_set=? GROUP BY 1""", (SOURCE,)).fetchall())
else:
    CT = dict(con.execute("SELECT case_type, COUNT(*) FROM pipeline_branch2 GROUP BY 1").fetchall())
CASE_ACTIONABLE = ["gene_and_variant", "gene_only", "variant_rsid_only", "variant_hgvs_only"]
CASE_NOT = ["no_vus", "vus_no_details", "vus_inferred", "non_vus_pathogenic"]
actionable_n = sum(CT.get(k, 0) for k in CASE_ACTIONABLE)

# ── CONTROL: resolution accuracy vs the answer key ──
cc = sqlite3.connect(CTRL)
grade = cc.execute("""
    SELECT k.tier, COUNT(*),
           SUM(CASE WHEN b.clinvar_status IN ('confirmed','resolved_unverified')
                    AND b.historical_bucket=k.historical_bucket AND b.current_bucket=k.current_bucket
                    THEN 1 ELSE 0 END)
    FROM e2e_answer_key k LEFT JOIN pipeline_branch2 b ON b.post_id=k.post_id
    WHERE k.expected_branch='BRANCH_2' AND k.tier IN (2,4) GROUP BY k.tier""").fetchall()
g_n = sum(x[1] for x in grade); g_correct = sum(x[2] for x in grade)
g_resolved = cc.execute("""SELECT COUNT(*) FROM e2e_answer_key k JOIN pipeline_branch2 b ON b.post_id=k.post_id
    WHERE k.expected_branch='BRANCH_2' AND k.tier IN (2,4)
      AND b.clinvar_status IN ('confirmed','resolved_unverified')""").fetchone()[0]
recall = 100.0 * g_correct / g_n
precision = 100.0 * g_correct / g_resolved

# ── write provenance CSV ──
rows = [("status", s, sc[s], "") for s in sc]
rows += [
    ("funnel", "not_actionable", sc["not_actionable"], "pruned"),
    ("funnel", "not_resolvable", len(R) - sc["not_actionable"] - len(resolved), "declined"),
    ("funnel", "resolved", len(resolved), "confirmed + resolved_unverified"),
    ("funnel", "no_datable_history", len(no_hist), "current known, no as-of anchor"),
    ("funnel", "unmapped_significance", len(unmapped_sig), "resolved but no significance bucket"),
    ("funnel", "unchanged", len(unchanged), "as-of == current"),
    ("funnel", "changed_outreach", len(outreach), "as-of != current -> OUTREACH"),
    ("direction", "to_conflicting", direction["CONFLICTING"], ""),
    ("direction", "to_pathogenic", direction["P+LP"], ""),
    ("direction", "to_vus", direction["VUS"], ""),
    ("direction", "to_benign", direction["B+LB"], ""),
    ("control", "recall_pct", round(recall, 1), "resolvable tiers 2+4, both-bucket match"),
    ("control", "precision_pct", round(precision, 1), "of resolved"),
    ("source", "real_db", pathlib.Path(REAL).name, "pipeline_branch2"),
    ("source", "control_db", pathlib.Path(CTRL).name, "pipeline_branch2 + e2e_answer_key"),
]
with (ROOT / "eval/v3/branch2_funnel.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["category", "label", "n", "note"]); w.writerows(rows)

# ── write LaTeX macros ──
M = f"""% =====================================================================
% branch2_macros.tex -- GENERATED by scripts/v3/gen_branch2_macros.py from the
% pipeline-produced DBs ({pathlib.Path(REAL).name} + {pathlib.Path(CTRL).name}).
% Do NOT hand-edit; re-run the generator after any branch-2 re-run.
% =====================================================================

% ---- funnel stages ----
\\newcommand{{\\BTwoActionable}}{{{tex(actionable_n)}}}
\\newcommand{{\\BTwoNotActionable}}{{{tex(sc['not_actionable'])}}}
\\newcommand{{\\BTwoNotResolvable}}{{{tex(len(R)-sc['not_actionable']-len(resolved))}}}
\\newcommand{{\\BTwoResolvedCV}}{{{tex(len(resolved))}}}
\\newcommand{{\\BTwoUnmappedSig}}{{{tex(len(unmapped_sig))}}}
\\newcommand{{\\BTwoNoHistory}}{{{tex(len(no_hist))}}}
\\newcommand{{\\BTwoUnchanged}}{{{tex(len(unchanged))}}}
\\newcommand{{\\BTwoOutreach}}{{{tex(len(outreach))}}}

% ---- outreach pool by direction of change ----
\\newcommand{{\\RealConflictingPct}}{{{real_conflicting_pct:.0f}}}
\\newcommand{{\\OutToConflicting}}{{{tex(direction['CONFLICTING'])}}}
\\newcommand{{\\OutToPathogenic}}{{{tex(direction['P+LP'])}}}
\\newcommand{{\\OutToVus}}{{{tex(direction['VUS'])}}}
\\newcommand{{\\OutToBenign}}{{{tex(direction['B+LB'])}}}

% ---- Setting-1 control resolution accuracy (branch-2 lookup vs answer key) ----
\\newcommand{{\\BTwoControlRecall}}{{{recall:.1f}}}
\\newcommand{{\\BTwoControlPrecision}}{{{precision:.1f}}}
"""
(ROOT / "docs/manuscript/paper/branch2_macros.tex").write_text(M)

# ── per-status macros (supplement b2status table) -> separate file so the funnel
#    can be regenerated without disturbing a frozen b2status (--freeze-status) ──
S = f"""% =====================================================================
% branch2_status_macros.tex -- per-status (\\St*) counts for the supplement
% clinvar_status taxonomy table (tab:b2status). GENERATED by
% scripts/v3/gen_branch2_macros.py from {pathlib.Path(REAL).name}
% (source_set={SOURCE or 'all'}). Do NOT hand-edit.
% =====================================================================
\\newcommand{{\\StNotActionable}}{{{tex(sc['not_actionable'])}}}
\\newcommand{{\\StNoUsableId}}{{{tex(sc['no_usable_id'])}}}
\\newcommand{{\\StGeneOnly}}{{{tex(sc['gene_only_no_variant'])}}}
\\newcommand{{\\StConfirmed}}{{{tex(sc['confirmed'])}}}
\\newcommand{{\\StNoHit}}{{{tex(sc['no_hit'])}}}
\\newcommand{{\\StAmbigFilter}}{{{tex(sc['ambiguous_after_filter'])}}}
\\newcommand{{\\StAmbigRsid}}{{{tex(sc['ambiguous_rsid_multi_variant'])}}}
\\newcommand{{\\StResolvedUnver}}{{{tex(sc['resolved_unverified'])}}}
\\newcommand{{\\StNotInClinVar}}{{{tex(sc['not_in_clinvar'])}}}
\\newcommand{{\\StAmbigNoGene}}{{{tex(sc['ambiguous_no_gene'])}}}
\\newcommand{{\\StDroppedGarbage}}{{{tex(sc['dropped_garbage'])}}}
"""
if FREEZE_STATUS:
    print("--freeze-status: left branch2_status_macros.tex untouched")
else:
    (ROOT / "docs/manuscript/paper/branch2_status_macros.tex").write_text(S)

# ── outreach-pool transition split (from -> to) with dev/held-out columns: main-paper table ──
# Dev/held-out split from eval/v3/outreach_split.csv (dev = the development set; the held-out
# remainder is the disjoint Step-4 clinician test pool).
BUCKET_LBL = {"VUS": "VUS", "P+LP": "P/LP", "B+LB": "B/LB", "CONFLICTING": "Conflicting"}
import csv as _csv
_by = {}
for _r in _csv.DictReader((ROOT / "eval/v3/outreach_split.csv").open()):
    d = _by.setdefault(_r["transition"].strip(), {"dev": 0, "heldout": 0})
    d[_r["split"].strip()] = d.get(_r["split"].strip(), 0) + 1
# Test = the Step-4 clinician test set (a subset of the held-out remainder)
_test = {}
for _r in _csv.DictReader((ROOT / "eval/v3/outreach_step4/test_v1.csv").open()):
    _t = _r["transition"].strip(); _test[_t] = _test.get(_t, 0) + 1
_tot = lambda d: d["dev"] + d["heldout"]
_dev_all = sum(d["dev"] for d in _by.values())
_ho_all = sum(d["heldout"] for d in _by.values())
_test_all = sum(_test.values())
assert _dev_all + _ho_all == len(outreach), "outreach_split.csv total != DB outreach pool"
_URGENT = "VUS->P+LP"   # uncertain -> pathogenic, the clinically urgent move (shaded)
T = [f"% AUTO-GENERATED by scripts/v3/gen_branch2_macros.py (source_set={SOURCE or 'all'}); do not hand-edit",
     r"% Pool = full B2 outreach pool. Dev (Steps 2-3) + Test (Step-4 clinician review) are disjoint eval",
     r"% subsets; Test is drawn from the held-out remainder (eval/v3/outreach_step4/test_v1.csv) and",
     r"% oversamples the rare non-conflicting reclassifications. Urgent VUS->P/LP row shaded.",
     r"\begin{tabular}{llrrr}", r"\toprule",
     r"\textbf{From} & \textbf{To} & \textbf{Pool} & \textbf{Dev} & \textbf{Test} \\", r"\midrule"]
for _t, d in sorted(_by.items(), key=lambda kv: (-_tot(kv[1]), kv[0])):
    h, cur = _t.split("->")
    _row = r"%s & %s & %d & %d & %d \\" % (BUCKET_LBL.get(h, h), BUCKET_LBL.get(cur, cur),
                                           _tot(d), d["dev"], _test.get(_t, 0))
    if _t == _URGENT:
        _row = r"\rowcolor{gray!15} " + _row
    T.append(_row)
T += [r"\midrule", r"\textbf{Total} & & \textbf{%d} & \textbf{%d} & \textbf{%d} \\" % (_dev_all + _ho_all, _dev_all, _test_all),
      r"\bottomrule", r"\end{tabular}"]
(ROOT / "docs/manuscript/paper/tables/b2_outreach_split.tex").write_text("\n".join(T) + "\n")

# ── extraction case-type distribution: supplement table (Setting 2 provenance) ──
def _tt(s):
    return r"\texttt{%s}" % s.replace("_", r"\_")
T2 = [f"% AUTO-GENERATED by scripts/v3/gen_branch2_macros.py (source_set={SOURCE or 'all'}); do not hand-edit",
      r"\begin{tabular}{llr}", r"\toprule", r"case\_type & group & n \\", r"\midrule"]
for k in CASE_ACTIONABLE:
    T2.append(r"%s & actionable & %s \\" % (_tt(k), f"{CT.get(k, 0):,}"))
T2.append(r"\multicolumn{2}{l}{\emph{actionable subtotal}} & %s \\" % f"{actionable_n:,}")
T2.append(r"\midrule")
for k in CASE_NOT:
    T2.append(r"%s & not actionable & %s \\" % (_tt(k), f"{CT.get(k, 0):,}"))
T2.append(r"\multicolumn{2}{l}{\emph{not-actionable subtotal}} & %s \\" % f"{sum(CT.get(k, 0) for k in CASE_NOT):,}")
T2 += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "docs/manuscript/paper/tables/b2_casetype.tex").write_text("\n".join(T2) + "\n")

print(f"real: resolved {len(resolved)} | outreach {len(outreach)} "
      f"(to: conflicting {direction['CONFLICTING']}, pathogenic {direction['P+LP']}, "
      f"vus {direction['VUS']}, benign {direction['B+LB']})")
print(f"control Setting-1: recall {recall:.1f}%  precision {precision:.1f}%")
print("wrote eval/v3/branch2_funnel.csv + docs/manuscript/paper/branch2_macros.tex")
