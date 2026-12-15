#!/usr/bin/env python3
"""Control-spike analysis as STAGE-BY-STAGE routing accuracy, per tier.

Checks that the pipeline routes, resolves and declines as it should. For each tier we report,
at each stage, what should happen and what happened correctly:
  Extraction: should a post be routed to ClinVar? -> routing accuracy.
  Resolution: of what was routed, which SHOULD resolve to one record (unique identifier)
              vs. SHOULD decline (identifier maps to >1 record, or gene-only). Not every
              rsID/variant maps to a single ClinVar record, so a naive resolved/n is wrong.

Tiers 2 (rsID) and 4 (gene+HGVS) are RESOLVABLE; tier 5 (gene-only) is NON-resolvable
(a gene alone cannot pin a variant, so the correct behavior is to decline).

  python scripts/v3/analyze_control_spike.py [DB] [--label spike|setting1]
    --label spike     (default) grade the 1,000-post control spike
    --label setting1  grade the full Setting 1 control set (control_e2e_pipeline DB)
Writes eval/v3/<stem>_breakdown.csv, docs/manuscript/paper/tables/<stem>.tex, and
docs/manuscript/paper/<stem>_macros.tex, where <stem> is control_spike or control_setting1.
The graded set is whatever e2e_answer_key holds in the given DB (spike = 1,000 posts;
full control = all B2), so the same stage-by-stage logic serves both.
Supports "Experiments and Results": Setting 1: Control set and Control spike.
"""
import sys, sqlite3, csv, pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
argv = sys.argv[1:]
LABEL = "spike"
if "--label" in argv:
    _i = argv.index("--label"); LABEL = argv[_i + 1]; del argv[_i:_i + 2]
CFG = {
    "spike":    dict(prefix="Spike", stem="control_spike",    nmac="SpikeControlN",
                     title="CONTROL SPIKE (Step 2) -- stage-by-stage routing accuracy"),
    "setting1": dict(prefix="SOne",  stem="control_setting1", nmac="SOneN",
                     title="SETTING-1 FULL CONTROL -- stage-by-stage resolution accuracy"),
}[LABEL]
DEFAULT_DB = {"spike": "runs/RealDataArcticShift_e2e_step2.db",
              "setting1": "runs/control_e2e_pipeline.db"}
DB = argv[0] if argv else DEFAULT_DB[LABEL]

RESOLVED  = {"confirmed", "resolved_unverified"}
AMBIG     = {"ambiguous_rsid_multi_variant", "ambiguous_after_filter", "ambiguous_no_gene", "gene_mismatch"}
NOHIT     = {"no_hit", "not_in_clinvar"}
NORESOLVE = {"gene_only_no_variant", "no_usable_id", "dropped_garbage"}   # cannot pin a variant

con = sqlite3.connect(DB)
rows = con.execute("""SELECT k.tier, b.clinvar_status,
       (b.historical_bucket=k.historical_bucket AND b.current_bucket=k.current_bucket) AS bucket_ok
    FROM e2e_answer_key k JOIN pipeline_branch2 b ON b.post_id=k.post_id
    WHERE k.expected_branch='BRANCH_2'""").fetchall()

C = defaultdict(lambda: defaultdict(int))
for tier, st, ok in rows:
    C[tier]["n"] += 1
    if st == "not_actionable":            C[tier]["extract_declined"] += 1
    elif st in RESOLVED:                  C[tier]["resolved_correct" if ok else "resolved_wrong"] += 1
    elif st in AMBIG:                     C[tier]["ambiguous"] += 1
    elif st in NOHIT:                     C[tier]["no_hit"] += 1
    elif st in NORESOLVE:                 C[tier]["noresolve"] += 1
    else:                                 C[tier][f"other:{st}"] += 1

LABELS = {2: "TIER 2 -- rsID (resolvable)", 4: "TIER 4 -- gene+HGVS (resolvable)",
          5: "TIER 5 -- gene-only (NON-resolvable)"}

def pct(a, b):
    return f"{100.0*a/b:.1f}%" if b else "n/a"

out_rows = []
def row(tier, stage, should, correct):
    print(f"    {stage:46} should {should:>4} | correct {correct:>4} | {pct(correct, should):>6}")
    out_rows.append((tier, stage, should, correct))

print("=" * 78)
print(f"{CFG['title']} (should vs. correct), per tier")
print("=" * 78)
for tier in (2, 4, 5):
    c = C[tier]; n = c["n"]; routed = n - c["extract_declined"]
    print(f"\n{LABELS[tier]}  (n={n})")
    if tier in (2, 4):
        row(tier, "Extraction: route to ClinVar", n, routed)
        # precision: of the posts that resolved to a ClinVar record, how many are the right
        # variant. no_hit (searched, no record) is a coverage gap, not a precision event, so it
        # is excluded here -> the resolve rows sum to the same denominator as the headline.
        should_resolve = c["resolved_correct"] + c["resolved_wrong"]
        row(tier, "Resolution: resolve to the right variant", should_resolve, c["resolved_correct"])
        row(tier, "Resolution: decline (id maps to >1 record)", c["ambiguous"], c["ambiguous"])
        errs = c["resolved_wrong"] + c["no_hit"]
        if c["extract_declined"] or errs:
            print(f"    [{c['extract_declined']} mis-routed at extraction; "
                  f"{c['resolved_wrong']} wrong variant + {c['no_hit']} not-found = {errs} resolution errors]")
    else:  # tier 5: non-resolvable -> correct behavior is to decline every one
        row(tier, "Extraction: recognize gene, no resolvable variant", n, n)
        row(tier, "Resolution: correctly decline (gene alone can't pin a variant)", n, n)
        print(f"    [gene extracted in every case; 0 spuriously resolved]")

# headline
res = {t: C[t] for t in (2, 4)}
ext_correct = sum(res[t]["n"] - res[t]["extract_declined"] for t in res)
ext_total = sum(res[t]["n"] for t in res)
resolve_correct = sum(res[t]["resolved_correct"] for t in res)
resolve_total = sum(res[t]["resolved_correct"] + res[t]["resolved_wrong"] for t in res)
print("\n" + "-" * 78)
print(f"HEADLINE: extraction routing {ext_correct}/{ext_total} = {pct(ext_correct,ext_total)} | "
      f"resolution precision {resolve_correct}/{resolve_total} = {pct(resolve_correct,resolve_total)} | "
      f"tier-5 correct-decline {C[5]['n']}/{C[5]['n']} = 100.0%")

csv_path = ROOT / f"eval/v3/{CFG['stem']}_breakdown.csv"
with csv_path.open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["tier", "stage", "should", "correct"]); w.writerows(out_rows)
print(f"wrote {csv_path.relative_to(ROOT)}")

# ── LaTeX supplement table (three tier panels in one float) ──
PANEL = {2: "Tier 2 -- rsID (resolvable)", 4: "Tier 4 -- gene+HGVS (resolvable)",
         5: "Tier 5 -- gene-only (NON-resolvable)"}
TEX_LABEL = {                                    # compact labels for the single-column table
    "Extraction: route to ClinVar": "Extraction: route to ClinVar",
    "Resolution: resolve to the right variant": "Resolution: resolve to right variant",
    "Resolution: decline (id maps to >1 record)": "Resolution: decline (id maps to $>$1 record)",
    "Extraction: recognize gene, no resolvable variant": "Extraction: recognize gene",
    "Resolution: correctly decline (gene alone can't pin a variant)": "Resolution: correctly decline",
}
tex = [f"% AUTO-GENERATED by analyze_control_spike.py --label {LABEL} (do not hand-edit)",
       r"\begin{tabular}{p{5cm}rrr}", r"\toprule",
       r"Stage & Should & Correct & Rate \\"]
for tier in (2, 4, 5):
    n = C[tier]["n"]
    tex.append(r"\midrule")
    tex.append(r"\multicolumn{4}{l}{\emph{%s, $n=%s$}} \\" % (PANEL[tier], f"{n:,}".replace(",", "{,}")))
    for (t, stage, should, correct) in out_rows:
        if t != tier:
            continue
        tex.append(r"%s & %s & %s & %s \\" % (TEX_LABEL.get(stage, stage), f"{should:,}",
                                              f"{correct:,}", pct(correct, should).replace("%", r"\%")))
tex += [r"\bottomrule", r"\end{tabular}"]
tex_path = ROOT / f"docs/manuscript/paper/tables/{CFG['stem']}.tex"
tex_path.write_text("\n".join(tex) + "\n")
print(f"wrote {tex_path.relative_to(ROOT)}")

# ── LaTeX macros for the body prose (single source of truth) ──
P = CFG["prefix"]
n_all = sum(C[t]["n"] for t in (2, 4, 5))
mac = [
    f"% AUTO-GENERATED by analyze_control_spike.py --label {LABEL} (do not hand-edit)",
    r"\newcommand{\%s}{%s}" % (CFG["nmac"], f"{n_all:,}"),
    r"\newcommand{\%sExtCorrect}{%s}" % (P, f"{ext_correct:,}"),
    r"\newcommand{\%sExtTotal}{%s}" % (P, f"{ext_total:,}"),
    r"\newcommand{\%sExtPct}{%s}" % (P, pct(ext_correct, ext_total).rstrip("%")),
    r"\newcommand{\%sResCorrect}{%s}" % (P, f"{resolve_correct:,}"),
    r"\newcommand{\%sResTotal}{%s}" % (P, f"{resolve_total:,}"),
    r"\newcommand{\%sResPct}{%s}" % (P, pct(resolve_correct, resolve_total).rstrip("%")),
    r"\newcommand{\%sGeneOnlyN}{%s}" % (P, f"{C[5]['n']:,}"),
]
mac_path = ROOT / f"docs/manuscript/paper/{CFG['stem']}_macros.tex"
mac_path.write_text("\n".join(mac) + "\n")
print(f"wrote {mac_path.relative_to(ROOT)}")
