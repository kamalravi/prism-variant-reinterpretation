#!/usr/bin/env python3
"""LaTeX macros for the "Additional comparisons" and related analyses of the extended version.

Reads the result files in eval/v3/revision/ (each written by its own script) and writes
eval/v3/revision/revision_macros.tex, so the manuscript cites these numbers only through macros.
Sources:
  triage_pilot_eval.json            real-post triage precision on the 300-post pilot (triage_pilot_eval.py)
  content_only_ablation.json        triage with the community name hidden           (content_only_ablation.py)
  dated_split_archive_check.json    archived ClinVar split of the 123 candidates    (dated_split_archive_check.py)
  baseline_agents_score.json        off-the-shelf agent baselines                   (baseline_agents_score.py)
  outreach_judge_score.json         outreach baselines and Coach ablation           (outreach_judge_score.py)
  keyword_baseline.json             keyword triage baseline                         (keyword_baseline.py)
  nipt_breakdown.json               NIPT share and rates without NIPT               (nipt_breakdown.py)
  monthly_volume.json               posts per month and incremental triage cost     (monthly_volume.py)
  eval/v3/outreach_step4/ clinician-reviewed sheet   Step 4 clinician verdicts
  runs/baseline_agents/claude.jsonl                  Claude agent cost per call (total_cost_usd)

Usage: python scripts/v3/gen_revision_macros.py
"""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "eval/v3/revision"
OUT = ROOT / "eval/v3/revision/revision_macros.tex"
E1_CLAUDE = Path("runs/baseline_agents/claude.jsonl")

# Fixed values with an external source (not in any result file).
CODEX_BILLED_USD = 129.95   # OpenAI usage dashboard, Oct 29, 2026 UTC, baseline Codex arm (420 calls)
TRIAGE_COST_PER_POST = 0.000178   # results_macros.tex \CostPerPost
BRANCH2_COST_USD, BRANCH2_REQUESTS = 3.46, 12265   # results_macros.tex \CostBranchTwoUSD (Jul 10 run)


def load(name):
    return json.loads((SRC / name).read_text())


def rnd(x, nd=1):
    """Round half up (Python's round and f-strings round half to even)."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def pct(x, nd=1):
    return rnd(100 * x, nd)


def prec(d, nd=1):
    """Precision from counts, not from the pre-rounded value in the result file."""
    return pct(d["tp"] / (d["tp"] + d["fp"]), nd)


def num(n):
    return f"{n:,}".replace(",", "{,}")


def main():
    m = {}  # macro name -> (value, comment)

    # Real-post triage precision (pilot, 268 agreed posts)
    t = load("triage_pilot_eval.json")
    a = t["B2_vs_agreed"]
    m["PilotBTwoTP"] = (a["tp"], "B2 true positives vs the annotators' consensus")
    m["PilotBTwoPredN"] = (a["tp"] + a["fp"], "posts the run labelled B2 among the agreed")
    m["PilotBTwoPrecision"] = (prec(a), "B2 precision vs consensus, %")
    m["PilotPrecisionSeniorAuthor"] = (prec(t["B2_vs_senior_author"]), "precision vs the senior author's labels alone, %")
    m["PilotPrecisionResearchFellow"] = (prec(t["B2_vs_research_fellow"]), "precision vs the research fellow's labels alone, %")
    s = t["by_category_vs_agreed"]["Specialist genetics"]
    m["PilotSpecTP"] = (s["tp"], "specialist genetics B2 true positives")
    m["PilotSpecPredN"] = (s["tp"] + s["fp"], "specialist genetics predicted B2")
    m["PilotSpecPrecision"] = (prec(s, 0), "specialist genetics precision, %")
    m["PilotSpecMissN"] = (s["fn"], "specialist B2 posts the run labelled non-B2")

    # Why recall cannot be estimated from a random sample:
    # expected B2 posts in 1,000 random posts, and the exact (Clopper-Pearson) two-sided 95% lower
    # bound on recall even if all of them were found (k = n gives lower = 0.025 ** (1 / n)).
    b2_rate = float((ROOT / "eval/v3/revision/results_macros.tex").read_text()
                    .split("\\newcommand{\\BTwoPct}{")[1].split("}")[0]) / 100
    n_random = 1000
    n_exp = round(b2_rate * n_random)
    m["RecallSampleN"] = (num(n_random), "random posts in the illustration")
    m["RecallExpectedBTwo"] = (n_exp, "expected B2 posts among them, at the corpus B2 rate")
    m["RecallCILo"] = (f"{100 * 0.025 ** (1 / n_exp):.0f}", "95% lower bound on recall if all are found")

    # Content-only ablation
    c = load("content_only_ablation.json")
    cat = c["categories"]
    m["AblSpecRate"] = (f"{cat['Specialist genetics']['blind']['est_B2_rate_pct']:.1f}", "specialist B2 rate without the subreddit name, %")
    m["AblGenAdvRate"] = (f"{cat['General medical advice']['blind']['est_B2_rate_pct']:.2f}", "general-advice B2 rate without the name, %")
    m["AblSpecRateCtl"] = (f"{cat['Specialist genetics']['control']['est_B2_rate_pct']:.1f}", "control rerun with the name, %")
    m["AblGenAdvRateCtl"] = (f"{cat['General medical advice']['control']['est_B2_rate_pct']:.2f}", "control rerun with the name, %")
    m["AblDTCRateOrig"] = (f"{cat['Direct-to-consumer testing']['control']['est_B2_rate_pct']:.2f}", "consumer testing, control, %")
    m["AblDTCRateBlind"] = (f"{cat['Direct-to-consumer testing']['blind']['est_B2_rate_pct']:.2f}", "consumer testing, no name, %")
    m["AblKeptBlind"] = (c["pooled_B2_kept_pct"]["blind"], "B2 labels kept without the name, pooled %")
    m["AblKeptControl"] = (c["pooled_B2_kept_pct"]["control"], "B2 labels kept on a same-input rerun, pooled %")
    m["AblSampleBTwo"] = (cat["Specialist genetics"]["n_sampled_B2"], "B2 posts sampled per category")

    # Archived ClinVar split of the 123 candidates
    an = load("dated_split_archive_check.json")
    st = an["groups"]["all"]["status"]
    m["ArchReleases"] = (an["n_releases"], "monthly ClinVar releases checked (2017 to 2026)")
    m["ArchChanged"] = (st["real_change"], "aggregate changed after the test date")
    m["ArchNotYet"] = (st["not_in_release"], "variant not yet in ClinVar at the test date")
    m["ArchDated"] = (st["real_change"] + st["not_in_release"], "changed or first appeared after the test date")
    m["ArchDatedPct"] = (f"{100 * (st['real_change'] + st['not_in_release']) / an['n']:.0f}", "% of 123")
    m["ArchUnchanged"] = (st["no_change"], "same aggregate then and at the query")
    m["ArchUnchangedPct"] = (f"{100 * st['no_change'] / an['n']:.0f}", "% of 123")
    m["ArchConflUnchanged"] = (an["groups"]["to_CONFLICTING"]["status"]["no_change"], "of the 112 to-conflicting, unchanged")
    # The pipeline's "uncertain to P/LP" candidates against the archived aggregate at the test date
    rows = list(csv.DictReader((SRC / "dated_split_archive_check.csv").open()))
    vp = [r for r in rows if r["pipeline_from"] == "VUS" and r["current"] == "P+LP"]
    m["ArchVusPlpN"] = (len(vp), "pipeline single-submission VUS -> current P/LP")
    m["ArchVusPlpAlready"] = (sum(r["aggregate_then"] == "P+LP" for r in vp), "of these, aggregate already P/LP at the test date")
    m["ArchVusPlpFromConfl"] = (sum(r["aggregate_then"] == "CONFLICTING" for r in vp), "of these, aggregate conflicting at the test date")

    # E1 web-search agent baselines
    e1 = load("baseline_agents_score.json")
    p = e1["pilot"]
    for arm, key in (("Claude", "claude"), ("Codex", "codex"), ("Qwen", "qwen")):
        m[f"EOne{arm}Precision"] = (prec(p[key]), f"{key} B2 precision on the pilot, %")
    cl, cx = e1["candidates"]["claude"], e1["candidates"]["codex"]
    m["EOneClaudeNowN"] = (cl["now_vs_latest_release"]["n"], "variants the Claude agent matched")
    m["EOneClaudeNowAgree"] = (cl["now_vs_latest_release"]["agree"], "Claude: current classification correct")
    m["EOnePrismNowOnClaude"] = (cl["prism_on_same_variants"]["now_vs_latest_release"]["agree"], "PRISM on the same variants")
    m["EOneCodexNowN"] = (cx["now_vs_latest_release"]["n"], "variants the Codex agent matched")
    m["EOneCodexNowAgree"] = (cx["now_vs_latest_release"]["agree"], "Codex: current classification correct")
    m["EOneCodexNowAbstain"] = (cx["now_vs_latest_release"]["abstain"], "Codex abstentions")
    m["EOnePrismNowOnCodex"] = (cx["prism_on_same_variants"]["now_vs_latest_release"]["agree"], "PRISM on the same variants")
    m["EOneClaudeThenN"] = (cl["test_date_vs_archive"]["n"], "variants with an archived test-date label")
    m["EOneClaudeThenAgree"] = (cl["test_date_vs_archive"]["agree"], "Claude: test-date classification correct")
    m["EOnePrismThenOnClaude"] = (cl["prism_on_same_variants"]["test_date_vs_archive"]["agree"], "PRISM on the same variants")
    rows = [json.loads(l) for l in E1_CLAUDE.open()]
    claude_cost = sum(r["usage"]["total_cost_usd"] for r in rows) / len(rows)
    prism_cost = TRIAGE_COST_PER_POST + BRANCH2_COST_USD / BRANCH2_REQUESTS
    m["EOneClaudeCost"] = (f"{claude_cost:.2f}", f"USD per call, mean over {len(rows)} calls (list price)")
    m["EOneCodexCost"] = (f"{CODEX_BILLED_USD / len(rows):.2f}", "USD per call, billed")
    m["PrismCostPerBTwoPost"] = (f"{prism_cost:.4f}", "USD per post through triage and Branch-2")
    # Ratios from the displayed (rounded) costs, as reported in the paper.
    shown = [float(m[x][0]) for x in ("EOneClaudeCost", "EOneCodexCost", "PrismCostPerBTwoPost")]
    m["EOneCostRatioLo"] = (f"{shown[0] / shown[2]:.0f}", "Claude cost / PRISM cost (displayed values)")
    m["EOneCostRatioHi"] = (f"{shown[1] / shown[2]:.0f}", "Codex cost / PRISM cost (displayed values)")

    # Keyword triage baseline
    k = load("keyword_baseline.json")["keyword"]
    m["KeywordPrecision"] = (prec(k), "keyword-list B2 precision on the pilot, %")

    # Coach development acceptance as counts (from outreach_iters_macros.tex: percent of the dev set)
    it = (ROOT / "eval/v3/revision/outreach_iters_macros.tex").read_text()
    get = lambda k: float(it.split("\\newcommand{\\" + k + "}{")[1].split("}")[0])
    dev_n = int(get("OutreachDevN"))
    m["OutreachDevStartN"] = (round(get("OutreachDevStart") / 100 * dev_n), "dev messages acceptable at v0")
    m["OutreachDevEndN"] = (round(get("OutreachDevEnd") / 100 * dev_n), "dev messages acceptable at the frozen version")

    # E2 outreach baselines (automated judge, 93 held-out cases)
    e2 = load("outreach_judge_score.json")
    arms = e2["arms"]
    m["ETwoN"] = (arms["template"]["n"], "held-out cases per arm")
    m["ETwoTemplateFit"] = (arms["template"]["fit_to_send"]["k"], "fixed template judged fit to send")
    m["ETwoReportedFit"] = (arms["reported"]["fit_to_send"]["k"], "reported prompt judged fit to send")
    m["ETwoNoCoachFit"] = (arms["no_coach"]["fit_to_send"]["k"], "before Coach tuning")
    m["ETwoCoachFit"] = (arms["coach"]["fit_to_send"]["k"], "after Coach tuning")
    m["ETwoCoachP"] = (rnd(e2['coach_vs_no_coach']['p_exact'], 2), "exact McNemar p, Coach vs no Coach")
    m["ETwoJudgeKappa"] = (f"{e2['judge_vs_clinician_fit']['kappa']:.0f}", "judge vs clinician, fit to send")

    # NIPT
    n = load("nipt_breakdown.json")
    m["NIPTShareOfBTwo"] = (n["nipt"]["share_of_all_b2_pct"], "NIPT share of all B2, %")
    m["NIPTBTwoN"] = (num(n["nipt"]["b2"]), "NIPT posts labelled B2")
    m["NIPTPostsN"] = (num(n["nipt"]["posts"]), "NIPT posts")
    m["SpecRateNoNIPT"] = (f"{n['b2_rate_by_category_without_nipt']['Specialist genetics']['pct']:.1f}", "specialist B2 rate without NIPT, %")
    m["NIPTNotActionablePct"] = (f"{n['branch2_nipt']['not_actionable_pct']:.0f}", "NIPT B2 posts Branch-2 found not actionable, %")
    m["NIPTInCandidates"] = (n["branch2_nipt"]["in_123_candidates"], "NIPT posts among the 123")

    # Deployment: monthly volume and cost per incremental run
    mv = load("monthly_volume.json")
    m["MonthlyPostsApprox"] = (num(int(round(mv["mean_posts_per_month_last12_to_2026_05"], -4))), "posts added per month, last 12 months, rounded")
    m["MonthlyRunUSD"] = (f"{mv['incremental_monthly_triage_usd']:.0f}", "USD to triage one month of new posts")
    m["FullRerunUSD"] = (f"{round(mv['full_triage_rerun_usd'], -2):.0f}", "USD for a full triage rerun, rounded")

    # Step-4 clinician sheet: the two patterns the clinician flagged
    import openpyxl
    ws = openpyxl.load_workbook(ROOT / "eval/v3/outreach_step4/clinician_review_step4.xlsx",
                                read_only=True).worksheets[0]
    vals = list(ws.iter_rows(values_only=True))
    rows4 = [dict(zip(vals[0], r)) for r in vals[1:] if r[1]]
    hh = [r for r in rows4 if "harmful or harmless" in (r["message"] or "").lower()]
    assert all(not r["transition"].endswith("->VUS") for r in hh)
    m["HarmlessN"] = (len(hh), "drafts using 'harmful or harmless' (none a move to uncertain)")
    m["HarmlessFlaggedN"] = (sum("harmful or harmless" in (r["comment"] or "").lower() for r in hh), "of these, flagged by the clinician")
    vp4 = [r for r in rows4 if r["transition"] == "VUS->P+LP"]
    m["StepFourVusPlpN"] = (len(vp4), "held-out drafts on an uncertain-submission to P/LP difference")
    m["StepFourVusPlpFitN"] = (sum(r["fit_to_send"] == 1 for r in vp4), "of these, fit to send")
    m["StepFourVusPlpNoGeneN"] = (sum(not r["gene"] for r in vp4), "of these, variant named without its gene")

    lines = ["% revision_macros.tex: AUTO-GENERATED by scripts/v3/gen_revision_macros.py; do not edit by hand.",
             "% Numbers from the analyses in eval/v3/revision/*.json (released in data/revision/).", ""]
    bad = [x for x in m if not x.isalpha()]
    assert not bad, f"TeX macro names must be letters only: {bad}"
    for name, (val, note) in m.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}  % {note}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(m)} macros)")


if __name__ == "__main__":
    main()
