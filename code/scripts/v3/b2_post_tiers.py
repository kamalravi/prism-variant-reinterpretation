#!/usr/bin/env python3
"""B2 post tier categorisation: a reproducible local count of how identifiable each B2 post's variant is.

Supports "Experiments and Results", Setting 2: Real data. Input: the pilot master CSV
(controls/v3/source/eval_batch1_300_gptmini_master.csv).

Reads the posts both annotators labeled B2, decodes BOTH HTML entities
(&gt;) AND URL-encoding (%3E), since some scraped Reddit posts have both layers,
extracts every variant identifier, and assigns the highest tier the post
qualifies for:

  Tier 1  VCV accession             direct VID handle (most precise)
  Tier 2  rsID                      single bare query
  Tier 3  canonical NM_ HGVS        field-tagged exact phrase
  Tier 4  gene + c. or p. paired    field-tagged gene + variant
  Tier 5  gene only (no variant)    gene-level outreach candidate
  Tier 6  bare c./p. only           unverifiable: c.X alone returns hundreds
  Tier 7  no identifier             out of scope

Tier 6 posts may mention a gene that is not in the inline whitelist below; add it to GENES
and re-run to move them up a tier.

Outputs:
  eval/v3/b2_post_tiers.json    per-post detail + counts
  (also prints a summary table and per-tier breakdown to stdout)
Run: python scripts/v3/b2_post_tiers.py
"""
import csv
import html
import json
import pathlib
import re
import urllib.parse

CSV_PATH = pathlib.Path("controls/v3/source/eval_batch1_300_gptmini_master.csv")
OUT_PATH = pathlib.Path("eval/v3/b2_post_tiers.json")

# Hand-curated whitelist of common clinical-genetics genes appearing in
# the B2 posts (plus extras common in patient-facing genetic discussion).
# If a Tier 6 post mentions a gene that is not here, add it and re-run.
GENES = {
    "TNXB", "SLC26A2", "RFXANK", "RYR1", "BRCA1", "BRCA2", "TP53", "GAA", "GBA",
    "CFTR", "MTHFR", "FMR1", "PTEN", "APOE", "HBB", "DMD", "F8", "MUTYH", "MLH1",
    "MSH2", "MSH6", "PMS2", "APC", "STK11", "CDH1", "PALB2", "ATM", "CHEK2",
    "NF1", "NF2", "VHL", "RB1", "WT1", "MYH7", "MYBPC3", "TTN", "KCNQ1", "KCNH2",
    "SCN5A", "LDLR", "PCSK9", "APOB", "HFE", "SERPINA1", "G6PD", "FGFR3",
    "COL1A1", "COL1A2", "COL3A1", "FBN1", "TGFBR1", "TGFBR2", "HEXA", "SMN1",
    "FXN", "HTT", "LMNA", "SUFU", "SCN4A", "DES", "TG", "BBS1", "BBS10", "ALMS1",
    "LRRK2", "PARK2", "PINK1", "SNCA", "APP", "PSEN1", "PSEN2", "MAPT", "GRN",
    "TARDBP", "FUS", "DMPK", "NOTCH3", "PKD1", "PKD2", "PKHD1", "SOD1", "C9ORF72",
    # patients write gene names in either case; these four are also listed
    "LOX", "OPA1", "POLG", "NDUFAF6",
}

# Identifier patterns (apply AFTER decoding HTML + URL)
RE_NM  = re.compile(r"N[MGCRP]_\d+\.\d+(?:\([A-Z][A-Z0-9-]{0,10}\))?:[cp]\.\S+", re.I)
RE_C   = re.compile(r"\bc\.\d+\S*", re.I)
RE_P   = re.compile(r"\bp\.[A-Z][a-z]{2}\d+[A-Za-z0-9*=]*")
RE_RS  = re.compile(r"\brs\d{3,}\b", re.I)
RE_VCV = re.compile(r"\bVCV\d{9,}(?:\.\d+)?\b", re.I)
# case-insensitive: patients write "opa1", "Brca1", etc.
# the GENES whitelist intersection (after upper()) filters english-word noise.
RE_TOK = re.compile(r"\b([A-Za-z][A-Za-z0-9-]{1,9})\b")


def decode(body: str) -> str:
    """Strip both layers of encoding sometimes present in scraped Reddit text."""
    return urllib.parse.unquote(html.unescape(body))


def categorise(body: str) -> tuple[str, list[str], list[str]]:
    body = decode(body)
    genes = sorted({m.group(1).upper() for m in RE_TOK.finditer(body)} & GENES)
    canon = sorted(set(RE_NM.findall(body)))
    cdot  = sorted({m.group(0) for m in RE_C.finditer(body)})
    pdot  = sorted({m.group(0) for m in RE_P.finditer(body)})
    rsids = sorted({m.group(0).lower() for m in RE_RS.finditer(body)})
    vcvs  = sorted({m.group(0).upper() for m in RE_VCV.finditer(body)})

    if vcvs:                       return "1_vcv",                genes, vcvs
    if rsids:                      return "2_rsid",               genes, rsids
    if canon:                      return "3_canonical_hgvs",     genes, canon
    if genes and (cdot or pdot):   return "4_gene_plus_variant",  genes, cdot + pdot
    if genes:                      return "5_gene_only",          genes, []
    if cdot or pdot:               return "6_bare_cp_no_gene",    [],    cdot + pdot
    return "7_no_identifier", [], []


def main():
    with CSV_PATH.open() as f:
        posts = [r for r in csv.DictReader(f)
                 if r["senior_author_label"] == "B2" and r["research_fellow_label"] == "B2"]
    n = len(posts)

    detail, counts = [], {}
    for p in posts:
        tier, genes, ids = categorise(p["full_text"] or "")
        counts[tier] = counts.get(tier, 0) + 1
        detail.append({"post_id": p["post_id"], "subreddit": p["subreddit"],
                       "tier": tier, "genes": genes, "ids": ids})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"total": n, "counts": counts,
                                    "posts": detail}, indent=2))

    labels = {
        "1_vcv":               "Tier 1  VCV accession",
        "2_rsid":               "Tier 2  rsID",
        "3_canonical_hgvs":     "Tier 3  canonical NM_ HGVS",
        "4_gene_plus_variant":  "Tier 4  gene + c./p. paired",
        "5_gene_only":          "Tier 5  gene only (no variant)",
        "6_bare_cp_no_gene":    "Tier 6  bare c./p. only (no gene)",
        "7_no_identifier":      "Tier 7  no identifier",
    }
    print(f"\nTotal posts both annotators labeled B2: {n}\n")
    print(f"{'tier':38s}  {'n':>4s}  {'%':>6s}")
    print("-" * 60)
    for k in sorted(labels):
        c = counts.get(k, 0)
        bar = "█" * int(round(40 * c / n))
        print(f"{labels[k]:38s}  {c:>4d}  {100*c/n:>5.1f}%  {bar}")

    # Detail for the interesting tiers
    for t in ("4_gene_plus_variant", "5_gene_only", "6_bare_cp_no_gene"):
        rows = [d for d in detail if d["tier"] == t]
        if not rows:
            continue
        print(f"\n--- {labels[t]} ({len(rows)} posts) ---")
        for d in rows:
            print(f"  {d['post_id']:12s}  genes={d['genes']}  ids={d['ids']}")

    print(f"\nfull per-post detail written to: {OUT_PATH}")


if __name__ == "__main__":
    main()
