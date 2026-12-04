#!/usr/bin/env python3
"""Generate LaTeX tables + a temporal figure for the manuscript, straight from the
triage DB, so the paper's numbers never drift from ground truth.

Regenerate after ANY triage re-run:
    python scripts/v3/gen_manuscript_tables.py

Writes (all auto-generated, do not hand-edit):
    docs/manuscript/paper/tables/taxonomy.tex        4-group taxonomy tabular (main text)
    docs/manuscript/paper/tables/stratification.tex  full 32-community tabular (supplement)

Also prints reconciliation stats to compare against results_macros.tex.
"""
import sqlite3, pathlib, math, csv

ROOT = pathlib.Path(__file__).resolve().parents[2]
DB = "runs/RealDataArcticShift_e2e.db"
PAPER = ROOT / "docs/manuscript/paper"

# Clinical taxonomy (ordered by descending B2 rate). Every DB subreddit must map
# to exactly one group; a re-run that adds a subreddit raises below.
TAXONOMY = [
    ("Specialist genetics",
     ["BRCA", "NIPT", "ClinicalGenetics", "GeneticCounseling", "genetics",
      "genomics", "rarediseases", "raredisease", "marfans", "MuscularDystrophy",
      "mito", "Myositis", "MyastheniaGravis"]),
    ("Direct-to-consumer testing",
     ["23andme", "AncestryDNA"]),
    ("Chronic / complex illness",
     ["ehlersdanlos", "POTS", "dysautonomia", "ChronicIllness", "MCAS",
      "Autoimmune", "Epilepsy", "MultipleSclerosis", "Oncology"]),
    ("General medical advice",
     ["AskDocs", "medical_advice", "DiagnoseMe", "askneurology", "askCardiology",
      "mysterioushealth", "undiagnosed", "childrenshospital"]),
]
GROUP_OF = {sub: g for g, subs in TAXONOMY for sub in subs}


def esc(s):
    return s.replace("_", r"\_")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion, returned as (lo%, hi%)."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) * 100, (c + m) * 100


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path.relative_to(ROOT)}")


def main():
    conn = sqlite3.connect(DB)

    per_sub = conn.execute("""
        SELECT r.subreddit, COUNT(*) posts,
               SUM(CASE WHEN t.triage_branch='BRANCH_2' THEN 1 ELSE 0 END) b2
        FROM pipeline_triage t JOIN raw_posts r ON t.post_id = r.id
        GROUP BY r.subreddit
    """).fetchall()
    total_posts = sum(p for _, p, _ in per_sub)
    total_b2 = sum(b for _, _, b in per_sub)

    unknown = [s for s, _, _ in per_sub if s not in GROUP_OF]
    if unknown:
        raise SystemExit(f"Subreddits missing from TAXONOMY: {unknown}")

    # ---- 1) full 32-community table (supplement) ----
    srt = sorted(per_sub, key=lambda x: x[2] / x[1], reverse=True)
    body = "\n".join(
        f"{esc(s)} & {p:,} & {b:,} & {b / p * 100:.2f} \\\\" for s, p, b in srt)
    write(PAPER / "tables/stratification.tex",
          "\\begin{tabular}{lrrr}\n\\toprule\n"
          "Community & Posts & B2 & \\% \\\\\n\\midrule\n" + body +
          "\n\\bottomrule\n\\end{tabular}\n")

    # ---- 2) 4-group taxonomy table (main; single-column: 6 cols, short labels) ----
    SHORT = {"Specialist genetics": "Specialist genetics",
             "Direct-to-consumer testing": "Consumer testing",
             "Chronic / complex illness": "Chronic/complex",
             "General medical advice": "General advice"}
    agg = {}
    for s, p, b in per_sub:
        a = agg.setdefault(GROUP_OF[s], [0, 0, 0]); a[0] += 1; a[1] += p; a[2] += b
    rows = []
    for g, _ in TAXONOMY:
        n, p, b = agg[g]
        rows.append(f"{SHORT[g]} & {p:,} & {p / total_posts * 100:.1f} & "
                    f"{b:,} & {b / p * 100:.2f} & {b / total_b2 * 100:.1f} \\\\")
    tot = (f"\\midrule\nTotal & {total_posts:,} & 100.0 & "
           f"{total_b2:,} & {total_b2 / total_posts * 100:.3f} & 100.0 \\\\")
    write(PAPER / "tables/taxonomy.tex",
          "\\begin{tabular}{lrrrrr}\n\\toprule\n"
          "Group & Posts & \\%\\,corp. & B2 & B2\\,\\% & \\%\\,B2 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n" + tot + "\n\\bottomrule\n\\end{tabular}\n")

    # (Removed: figures/landscape_bars.tex and figures/scatter.tex were generated here
    # for the graphical-abstract teaser and a size-vs-rate scatter, but neither is
    # \input by the paper anymore. Recover from git history if a future figure needs them.)

    # ---- 4) corpus-statistics table (main) ----
    n_auth = conn.execute("SELECT COUNT(DISTINCT author_hash) FROM raw_posts "
                          "WHERE author_hash NOT IN ('deleted','')").fetchone()[0]
    mean_c = conn.execute("SELECT AVG(num_comments) FROM raw_posts").fetchone()[0]
    pct_reply = conn.execute("SELECT SUM(num_comments>=1)*100.0/COUNT(*) FROM raw_posts").fetchone()[0]
    write(PAPER / "tables/corpus_stats.tex",
          "\\begin{tabular}{lr}\n\\toprule\n"
          f"Posts & {total_posts:,} \\\\\n"
          f"Distinct authors & {n_auth:,} \\\\\n"
          f"Communities (subreddits) & {len(GROUP_OF)} \\\\\n"
          "Time span & 2008 to 2026 \\\\\n"
          f"Posts with $\\geq$1 reply & {pct_reply:.1f}\\% \\\\\n"
          f"Mean comments per post & {mean_c:.1f} \\\\\n"
          "\\bottomrule\n\\end{tabular}\n")

    # ---- 5) B2 rate over time figure (main) ----
    by_year = conn.execute("""
        SELECT CAST(strftime('%Y', datetime(r.created_utc,'unixepoch')) AS INT) yr,
               COUNT(*) n, SUM(CASE WHEN t.triage_branch='BRANCH_2' THEN 1 ELSE 0 END) b2
        FROM pipeline_triage t JOIN raw_posts r ON t.post_id = r.id
        GROUP BY yr
    """).fetchall()
    yrpts = [(yr, b / n * 100) for yr, n, b in by_year if yr and 2014 <= yr <= 2026 and n > 5000]
    coords = " ".join(f"({yr},{pct:.3f})" for yr, pct in yrpts)
    # ---- 6) control-set macros (from eval/v3/control_e2e.db + review CSV) ----
    cc = sqlite3.connect(ROOT / "eval/v3/control_e2e.db")
    setn = dict(cc.execute("SELECT expected_branch, COUNT(*) FROM e2e_answer_key "
                           "GROUP BY expected_branch").fetchall())
    q = lambda w: cc.execute("SELECT COUNT(*) FROM pipeline_triage WHERE " + w).fetchone()[0]
    b2t = q("expected_branch='BRANCH_2'"); b2r = q("triage_branch='BRANCH_2'")
    b2ok = q("expected_branch='BRANCH_2' AND triage_branch='BRANCH_2'")
    oc = q("expected_branch!='BRANCH_2' AND triage_branch='BRANCH_2'")
    negtot = setn.get('BRANCH_1', 0) + setn.get('IRRELEVANT', 0)
    # branch-2 finding accuracy on the control (current-bucket match vs answer key)

    def facc(w):
        r = cc.execute("SELECT COUNT(*), SUM(CASE WHEN b.current_bucket=k.current_bucket THEN 1 ELSE 0 END) "
                       "FROM e2e_answer_key k JOIN pipeline_branch2 b ON k.post_id=b.post_id "
                       "WHERE k.expected_branch='BRANCH_2' AND " + w).fetchone()
        return r[0], r[1] or 0
    t4n, t4ok = facc("k.tier=4"); t2n, t2ok = facc("k.tier=2")
    t5n = cc.execute("SELECT COUNT(*) FROM e2e_answer_key k JOIN pipeline_branch2 b "
                     "ON k.post_id=b.post_id WHERE k.expected_branch='BRANCH_2' AND k.tier=5").fetchone()[0]
    t5ok = cc.execute("SELECT COUNT(*) FROM e2e_answer_key k JOIN pipeline_branch2 b "
                      "ON k.post_id=b.post_id WHERE k.expected_branch='BRANCH_2' AND k.tier=5 "
                      "AND b.case_type='gene_only'").fetchone()[0]
    cc.close()
    rev = list(csv.DictReader(open(ROOT / "eval/v3/review_sample_200_verified_by_Ravi_and_added_afew_notes.csv")))
    npass = sum(1 for r in rev if (r['pass_fail'] or '').strip() == '1')
    nb2 = sum(1 for r in rev if r['branch'] == 'BRANCH_2')
    nb1 = sum(1 for r in rev if r['branch'] == 'BRANCH_1')
    ctrl = {
        'CtrlSetTotal': f"{sum(setn.values()):,}", 'CtrlBTwoSet': f"{setn.get('BRANCH_2', 0):,}",
        'CtrlBOneSet': f"{setn.get('BRANCH_1', 0):,}", 'CtrlIrrSet': f"{setn.get('IRRELEVANT', 0):,}",
        'CtrlNegTotal': f"{negtot:,}", 'CtrlBTwoRecall': f"{b2ok / b2t * 100:.1f}",
        'CtrlBTwoPrec': f"{b2ok / b2r * 100:.2f}", 'CtrlBTwoOK': f"{b2ok:,}",
        'CtrlBTwoTrue': f"{b2t:,}", 'CtrlBTwoRouted': f"{b2r:,}", 'CtrlOverCalls': f"{oc}",
        'CtrlReviewN': f"{len(rev)}", 'CtrlReviewPass': f"{npass}",
        'CtrlReviewBTwo': f"{nb2}", 'CtrlReviewBOne': f"{nb1}",
        'CtrlFindFour': f"{t4ok / t4n * 100:.1f}", 'CtrlFindTwo': f"{t2ok / t2n * 100:.1f}",
        'CtrlTierFiveHandle': f"{t5ok / t5n * 100:.1f}",
    }
    write(PAPER / "control_macros.tex",
          "% AUTO-GENERATED control-set macros (do not hand-edit)\n" +
          "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in ctrl.items()) + "\n")
    print(f"control: B2 recall={ctrl['CtrlBTwoRecall']}% prec={ctrl['CtrlBTwoPrec']}% "
          f"overcalls={oc}  review {npass}/{len(rev)} ({nb2} B2)")

    write(PAPER / "figures/b2_over_time.tex",
          "\\begin{tikzpicture}\n\\begin{axis}[\n"
          "  width=\\linewidth, height=4.5cm,\n"
          "  xlabel={Year}, ylabel={B2 rate (\\%)},\n"
          "  xmin=2013.5, xmax=2026.5, ymin=0,\n"
          "  xtick={2014,2016,2018,2020,2022,2024,2026},\n"
          "  xticklabel style={/pgf/number format/1000 sep={}, font=\\scriptsize},\n"
          "  yticklabel style={font=\\scriptsize}, label style={font=\\small},\n"
          "]\n"
          f"\\addplot+[mark=*, mark size=1.4pt] coordinates {{{coords}}};\n"
          "\\end{axis}\n\\end{tikzpicture}\n")

    # ---- reconciliation printout ----
    b2_auth = conn.execute("SELECT COUNT(DISTINCT r.author_hash) FROM pipeline_triage t "
                           "JOIN raw_posts r ON t.post_id=r.id WHERE t.triage_branch='BRANCH_2' "
                           "AND r.author_hash NOT IN ('deleted','')").fetchone()[0]
    b2_reply = conn.execute("SELECT SUM(r.num_comments>=1)*100.0/COUNT(*) FROM pipeline_triage t "
                            "JOIN raw_posts r ON t.post_id=r.id WHERE t.triage_branch='BRANCH_2'").fetchone()[0]
    print(f"corpus authors={n_auth:,}  B2 authors={b2_auth:,}  B2 %replied={b2_reply:.1f}  "
          f"pct_reply={pct_reply:.1f}  mean_comments={mean_c:.1f}")
    print(f"\ntotal posts={total_posts:,}  total B2={total_b2:,}  rate={total_b2 / total_posts * 100:.3f}%")
    for g, _ in TAXONOMY:
        n, p, b = agg[g]
        lo, hi = wilson(b, p)
        print(f"  {g:28s} posts={p:>9,} ({p / total_posts * 100:4.1f}%)  "
              f"B2={b:>6,} rate={b / p * 100:5.2f}%  95%CI=({lo:.2f}, {hi:.2f})  "
              f"%ofB2={b / total_b2 * 100:4.1f}")
    conn.close()


if __name__ == "__main__":
    main()
