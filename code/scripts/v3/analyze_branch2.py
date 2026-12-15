#!/usr/bin/env python3
"""Branch-2 resolution funnel and a diagnosis of declined cases that a human could plausibly resolve,
with the stage where each originates (the extraction agent and prompt, or the resolver code).

Supports "Experiments and Results", Setting 1: Control set and Setting 2: Real data.
Reads only the stored pipeline_branch2 table (per-post extraction and lookup outcome). Each rule is
cited to file and line so it can be checked.

  python scripts/v3/analyze_branch2.py [DB_PATH]

Writes eval/v3/branch2_analysis.{json,csv}.
"""
from __future__ import annotations
import sqlite3, sys, re, json, csv, pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
DB = sys.argv[1] if len(sys.argv) > 1 else "runs/RealDataArcticShift_e2e.db"

con = sqlite3.connect(DB)
COLS = ["post_id", "case_type", "gene_name", "variant_hgvs", "variant_rsid",
        "clinvar_status", "current_bucket", "historical_bucket"]
R = [dict(zip(COLS, r)) for r in con.execute(f"SELECT {','.join(COLS)} FROM pipeline_branch2")]
N = len(R)

def g(r): return (r["gene_name"] or "").strip()
def h(r): return (r["variant_hgvs"] or "").strip()
def rs(r): return (r["variant_rsid"] or "").strip()

# ── notation classifier: what kind of string the agent put in variant_hgvs ──
HAS_CP  = re.compile(r'[cp]\.')                        # HGVS c./p. -> resolver CAN build a term
RSINH   = re.compile(r'^rs\d+', re.I)                  # rsID misplaced in the hgvs field
LEGACY  = re.compile(r'^[A-Za-z]\d+[A-Za-z*]+$|^[A-Za-z]{3}\d+[A-Za-z]{3}$')  # V617F / Gly883Ser (protein-change shorthand without c./p. prefix)
LEGACYIN = re.compile(r'\b[A-Za-z]\d{2,4}[A-Za-z*]\b') # a shorthand token embedded in a longer string
STRUCT  = re.compile(r'(del|dup|ins|exon|arr\[|copy|repeat|expansion|\d[pq]\d|t\(|x[13]\b|kb|band)', re.I)
VAGUE   = re.compile(r'(vus|not specified|unknown|normal|variable|missense$|deletion$)', re.I)

def kind(r):
    s = h(r)
    if not s:                       return "no_variant_extracted"
    if HAS_CP.search(s):            return "has_c_or_p"
    if RSINH.match(s):              return "rsid_in_hgvs_field"
    if LEGACY.match(s):             return "legacy_protein_clean"
    if STRUCT.search(s):            return "structural_cnv_cyto"
    if VAGUE.search(s):             return "vague_text"
    if LEGACYIN.search(s):          return "legacy_protein_embedded"
    return "other"

# recoverable = a specific point variant the resolver simply couldn't parse
RECOVERABLE_KINDS = {"legacy_protein_clean", "legacy_protein_embedded", "rsid_in_hgvs_field"}

def exs(sub, k=8):
    out = []
    for r in sub:
        v = h(r) or rs(r)
        out.append((g(r) or "(no gene)") + " " + v)
        if len(out) >= k: break
    return out

# ══════════════════════════════════════════════════════════════════════════
print(f"DB: {DB}\nbranch-2 rows: {N}\n")
sc = Counter(r["clinvar_status"] for r in R)
print("== per-status counts ==")
for s, c in sc.most_common(): print(f"  {s:30} {c}")

resolved = [r for r in R if r["clinvar_status"] in ("confirmed", "resolved_unverified")]
both = [r for r in resolved if r["current_bucket"] and r["historical_bucket"]]
changed = [r for r in both if r["current_bucket"] != r["historical_bucket"]]
print(f"\n== funnel ==\n  not_actionable {sc['not_actionable']} | declined {N - sc['not_actionable'] - len(resolved)}"
      f" | resolved {len(resolved)} | both-buckets {len(both)} | unchanged {len(both)-len(changed)}"
      f" | OUTREACH {len(changed)}")

# ── CONTROL GRADING: only when this DB carries an answer key (Setting-1 self-eval) ──
# Resolvable tiers (2, 4): correct = resolved AND both buckets match the key (the
# reclassification is recovered). Gene-only tier (5): correct = declined (no spurious
# resolution). This is the branch-2 resolution-accuracy number for Setting-1.
control_grade = None
if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='e2e_answer_key'").fetchone():
    print("\n" + "=" * 70)
    print("CONTROL GRADING -- branch-2 resolution vs answer key (Setting-1)")
    print("=" * 70)
    rows = con.execute("""
        SELECT k.tier AS tier, COUNT(*) AS n,
               SUM(CASE WHEN b.clinvar_status IN ('confirmed','resolved_unverified')
                        THEN 1 ELSE 0 END) AS resolved,
               SUM(CASE WHEN b.clinvar_status IN ('confirmed','resolved_unverified')
                        AND b.historical_bucket = k.historical_bucket
                        AND b.current_bucket   = k.current_bucket
                        THEN 1 ELSE 0 END) AS correct
        FROM e2e_answer_key k
        LEFT JOIN pipeline_branch2 b ON b.post_id = k.post_id
        WHERE k.expected_branch = 'BRANCH_2'
        GROUP BY k.tier ORDER BY k.tier
    """).fetchall()
    control_grade = {}
    LBL = {2: "tier 2 (rsID)", 4: "tier 4 (gene+HGVS)", 5: "tier 5 (gene-only)"}
    res_n = res_res = res_correct = 0
    for tier, n, resolved, correct in rows:
        lbl = LBL.get(tier, f"tier {tier}")
        if tier == 5:                                    # non-resolvable: correct = declined
            decline = n - resolved
            print(f"  {lbl:20} n={n:<5} resolved={resolved:<5} correct-decline={decline}/{n} ({decline/n:.1%})")
            control_grade[f"tier{tier}"] = {"n": n, "resolved": resolved,
                                            "correct_decline": decline, "rate": decline / n}
        else:                                            # resolvable: correct = right buckets
            recall = correct / n if n else 0.0
            prec = correct / resolved if resolved else 0.0
            print(f"  {lbl:20} n={n:<5} resolved={resolved:<5} correct={correct:<5} "
                  f"recall={recall:.1%} precision={prec:.1%}")
            control_grade[f"tier{tier}"] = {"n": n, "resolved": resolved, "correct": correct,
                                            "recall": recall, "precision": prec}
            res_n += n; res_res += resolved; res_correct += correct
    if res_n:
        print(f"  {'resolvable (2+4)':20} n={res_n:<5} resolved={res_res:<5} correct={res_correct:<5} "
              f"recall={res_correct/res_n:.1%} precision={res_correct/res_res:.1%}")
        control_grade["resolvable_2_4"] = {"n": res_n, "resolved": res_res, "correct": res_correct,
                                           "recall": res_correct / res_n,
                                           "precision": res_correct / res_res}

# ── diagnosis rows: (bucket, n, origin, recoverable?, note, examples) ──
D = []
def add(bucket, sub, origin, recoverable, note):
    D.append({"bucket": bucket, "n": len(sub), "origin": origin,
              "recoverable": recoverable, "note": note, "examples": exs(sub)})

nui = [r for r in R if r["clinvar_status"] == "no_usable_id"]
by = {k: [r for r in nui if kind(r) == k] for k in set(kind(r) for r in nui)}
add("no_usable_id: no variant extracted", by.get("no_variant_extracted", []),
    "agent (mislabel: gene_and_variant with no variant; belongs in gene_only)", "no",
    "no specific variant present -> not resolvable either way (clinvar_lookup.py:330)")
add("no_usable_id: legacy protein (clean)", by.get("legacy_protein_clean", []),
    "resolver code", "YES",
    "agent extracted variant faithfully (branch2_agent.py:58); resolver builds terms only "
    "from c./p. tokens (clinvar_lookup.py:319-320), so V617F-style yields no term. FIXABLE.")
add("no_usable_id: legacy protein (embedded/compound)", by.get("legacy_protein_embedded", []),
    "resolver code", "partial",
    "a legacy token sits inside a longer string (e.g. 'Y402H, A69S'); resolver never isolates it")
add("no_usable_id: rsID in the hgvs field", by.get("rsid_in_hgvs_field", []),
    "agent (rsID placed in variant_hgvs) + resolver (tier-4 ignores non-c./p.)", "YES",
    "if the rsID were in variant_rsid it would resolve; tier-4 parses only c./p. (clinvar_lookup.py:319)")
add("no_usable_id: structural / CNV / cytogenetic", by.get("structural_cnv_cyto", []),
    "out of scope", "no", "exon dels, arrays, translocations, repeat expansions; a point-variant resolver is not expected to handle these")
add("no_usable_id: vague text", by.get("vague_text", []),
    "genuine", "no", "'VUS', 'not specified', 'unknown' -- no identifier to search")
add("no_usable_id: other", by.get("other", []),
    "mixed", "review", "poly-T tracts, compound SNP genotypes, misc; case-by-case")
add("no_usable_id: has c./p. but declined", by.get("has_c_or_p", []),
    "resolver (edge)", "review", "malformed/complex c./p. (e.g. 'p.?', range dels) -- mostly genuine")

# gene-ignored: agent said 'no gene' but extracted one. rsID path DOES pass the gene
# (resolve_rsid gene=), so only the variant_hgvs_only path truly drops it.
hgvs_gene = [r for r in R if r["case_type"] == "variant_hgvs_only" and g(r)]
add("gene ignored (variant_hgvs_only + gene)", hgvs_gene,
    "agent (mislabel) + resolver (hgvs-only path does not use the gene)", "YES",
    "agent extracted a gene but tagged case as 'no gene named'; the quoted-name search "
    "(clinvar_tool.py:229-241) never uses it. rsID path is robust (passes gene). FIXABLE.")

rsid_gene = [r for r in R if r["case_type"] == "variant_rsid_only" and g(r)]
add("(not a miss) variant_rsid_only + gene", rsid_gene,
    "none -- resolver passes gene anyway (resolve_rsid gene=)", "n/a",
    f"{sum(1 for r in rsid_gene if r['clinvar_status']=='confirmed')} of these confirmed; gene was used")

aaf = [r for r in R if r["clinvar_status"] == "ambiguous_after_filter"]
aaf_p = [r for r in aaf if "p." in h(r)]
add("ambiguous_after_filter: had a p. token", aaf_p,
    "resolver (review -- possible over-declining)", "review",
    "resolver tries gene+c+p first (clinvar_lookup.py:321-325) yet still ambiguous; inspect")
add("ambiguous_after_filter: c. only", [r for r in aaf if r not in aaf_p],
    "genuine", "no", "only a c. token; genuinely maps to multiple records after gene filter")

arm = [r for r in R if r["clinvar_status"] == "ambiguous_rsid_multi_variant"]
add("ambiguous_rsid_multi_variant", arm,
    "genuine", "no",
    f"rsID-only, no gene ({sum(1 for r in arm if g(r))} had a gene); bare rsID maps to many variants "
    "(clinvar_lookup.py:439-446). gene-combo fallback fires whenever a gene exists.")

nh = [r for r in R if r["clinvar_status"] == "no_hit"]
add("no_hit", nh, "needs ClinVar re-check", "review",
    "searched, no record returned. Genuine-absent vs extraction-error can only be told by "
    "re-querying ClinVar; not decidable from stored fields alone (clinvar_lookup.py:372).")

nic = [r for r in R if r["clinvar_status"] == "not_in_clinvar"]
add("not_in_clinvar", nic, "same outcome as no_hit, different path", "review",
    "hgvs-only quoted-name search returned nothing (clinvar_tool.py:234); "
    f"{sum(1 for r in nic if g(r))} of these had a gene (overlaps gene-ignored).")

print("\n" + "=" * 78)
print(f"{'BUCKET':52}{'n':>5} {'recover':>8}  origin")
print("=" * 78)
for d in D:
    print(f"{d['bucket']:52}{d['n']:>5} {d['recoverable']:>8}  {d['origin']}")

recov_clean = sum(d["n"] for d in D if d["recoverable"] == "YES")
print("=" * 78)
print(f"clearly-recoverable misses (recoverable=YES): {recov_clean}")
print(f"under-review (recoverable=review/partial): "
      f"{sum(d['n'] for d in D if d['recoverable'] in ('review','partial'))}")

# ── artifacts (named by DB stem so control and real runs do not overwrite each other;
#    the real-data DB uses the plain name) ──
_stem = pathlib.Path(DB).stem
_sfx = "" if "RealDataArcticShift" in _stem else f"_{_stem}"
(ROOT / f"eval/v3/branch2_analysis{_sfx}.json").write_text(
    json.dumps({"n_rows": N, "status_counts": dict(sc),
                "recoverable_clean": recov_clean, "control_grade": control_grade,
                "buckets": D}, indent=2))
with (ROOT / f"eval/v3/branch2_analysis{_sfx}.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["bucket", "n", "origin", "recoverable", "note", "examples"])
    for d in D:
        w.writerow([d["bucket"], d["n"], d["origin"], d["recoverable"], d["note"], " | ".join(d["examples"])])
print(f"wrote eval/v3/branch2_analysis{_sfx}.{{json,csv}}")
