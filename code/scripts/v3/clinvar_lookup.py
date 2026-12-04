#!/usr/bin/env python3
"""
v3 ClinVar lookup — resolve an extracted identifier to a current classification.

Implements the locked spec in docs/v3/clinvar_api_io.md:
  identifier -> esearch (field-tagged, priority order, first hit wins)
            -> take the one UID (flag if >1)
            -> efetch (rettype=vcv, is_variationid=true)
            -> read 6 fields off the aggregate GermlineClassification
            -> map Description to bucket {P+LP, B+LB, VUS, CONFLICTING_current}

Germline only. No somatic. No per-condition / per-submission parsing.

NOTE: must be run where eutils is reachable (Ravi's machine, not the assistant
sandbox). Reads identifiers from eval/v3/b2_post_tiers.json (Tier 2 + Tier 4).
"""
from __future__ import annotations
import html
import json
import os
import pathlib
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()      # populate env so the lazy NCBI_API_KEY read in _params() works
except Exception:
    pass

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
# Be a good API citizen; fill these in if you have an NCBI key.
TOOL = "prism-genetics-v3"
EMAIL = ""          # optional
API_KEY = ""        # explicit override only; normally read lazily from $NCBI_API_KEY in _params()
SLEEP = 0.34        # ~3 req/s without a key; ~10 req/s with one


class EutilsError(Exception):
    """Raised when a eutils GET fails AFTER exhausting retries (transient
    timeout/429/5xx). Distinct from a real no-hit (a successful 200 with empty
    results, returned normally) so an exhausted-retry is NEVER silently committed
    as a no_hit — callers let it propagate so the post is retried on resume."""


def eutils_get(url: str, params: dict, timeout: int):
    """GET with retry + exponential backoff (4 tries: 1s, 2s, 4s).
    Retries on connection/timeout errors and HTTP 429/5xx. On a non-retryable
    HTTP error (e.g. 4xx other than 429) raises requests.HTTPError (callers treat
    as a genuine no-hit). On exhausted retries raises EutilsError."""
    last = None
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last = type(e).__name__
        else:
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
            else:
                r.raise_for_status()      # non-retryable 4xx -> HTTPError (genuine no-hit)
                return r
        if attempt < 3:
            time.sleep(2 ** attempt)      # 1s, 2s, 4s
    raise EutilsError(f"eutils GET failed after 4 tries ({last}): {url.rsplit('/', 1)[-1]}")

AGG_PATH = "./ClassifiedRecord/Classifications/GermlineClassification"

# --- bucket mapping (doc §6.3). ONE lenient rule used by EVERY path (extract's current
# classification AND scv_history's historical submissions), so a label is bucketed
# identically everywhere. Lowercase + substring, tolerant of case and of ';'/',' modifiers:
# "Pathogenic; risk factor", "Pathogenic, low penetrance", "likely pathogenic" all -> P+LP;
# "Conflicting classifications of pathogenicity; other" -> CONFLICTING. Mirrors
# outreach._to_bucket so historical and current buckets are computed the same way. ---
def _lenient_bucket(s) -> str | None:
    if not s:
        return None
    t = str(s).lower()
    if "conflict" in t:                          # check first ("...of pathogenicity")
        return "CONFLICTING"
    if "uncertain" in t or "vus" in t:
        return "VUS"
    if "pathogenic" in t:                         # also "likely pathogenic", "...; risk factor"
        return "P+LP"
    if "benign" in t:
        return "B+LB"
    return None


class UnmappedDescription(Exception):
    """A Description with no clinical-significance bucket (e.g. 'drug response',
    'risk factor', 'not provided') -- fail loudly, never default (doc §6.3)."""


def map_bucket(description: str) -> str:
    # Strict wrapper over the shared rule: RAISE on a value with no significance bucket,
    # so a genuinely non-significance current classification is caught, not defaulted.
    b = _lenient_bucket(description)
    if b is None:
        raise UnmappedDescription(description)
    return b


def _params(extra: dict) -> dict:
    p = {"db": "clinvar", "tool": TOOL}
    if EMAIL:
        p["email"] = EMAIL
    # Lazy, per-call read: env wins over the (normally empty) module constant, so
    # import order can never leave the key unset. Raises bulk traffic 3->10 req/s.
    api_key = API_KEY or os.getenv("NCBI_API_KEY", "")
    if api_key:
        p["api_key"] = api_key
    p.update(extra)
    return p


def decode_body(s: str) -> str:
    """doc §5 rule 4: undo both encoding layers before any regex/use."""
    return urllib.parse.unquote(html.unescape(s))


# --- query builders (doc §3 tier forms; field-tagged) ---
def term_rsid(rsid: str) -> str:
    return rsid                                   # bare
def term_vcv(vcv: str) -> str:
    return vcv                                    # bare
def term_canonical_hgvs(hgvs: str) -> str:
    return f'"{hgvs}"[variant name]'
def term_gene_c(gene: str, c: str) -> str:
    return f'{gene}[gene] AND "{c}"[variant name]'
def term_gene_p(gene: str, p: str) -> str:
    return f'{gene}[gene] AND "{p}"[variant name]'
def term_gene_c_p(gene: str, c: str, p: str) -> str:
    # most specific: both c. and p. constrained (doc §14 step 2)
    return f'{gene}[gene] AND "{c}"[variant name] AND "{p}"[variant name]'


# --- legacy variant labels (no c./p. prefix, e.g. V617F, R274Q, Gly883Ser) (Fix A) ---
def legacy_variant_token(s: str) -> str | None:
    """A patient may write a variant as a legacy short label with no c./p. prefix
    (V617F, R274Q, C282Y, Gly883Ser). These ARE searchable in the eutils API as a
    field-tagged variant-name phrase -- `gene[gene] AND "V617F"[variant name]` returns
    the ClinVar record (verified live; see docs/v3/clinvar_api_io.md sec 2.1). So we do
    NOT convert them to p.HGVS; we return the RAW token, and resolve() searches it as a
    [variant name] phrase. resolve()'s gene cross-check + single-hit rule is the safety
    net: a label that maps to 2+ records -> ambiguous_after_filter (declined); a label
    that maps to 0 (e.g. nucleotide legacy C677T, whose old numbering no longer matches)
    -> no_hit. Returns the raw token for a CLEAN single legacy label (1-letter V617F or
    3-letter Gly883Ser); None for compound/prose strings ('C282Y/H63D', 'del exons 1-3').
    """
    if not s:
        return None
    t = s.strip()
    if re.fullmatch(r'[A-Za-z]\d+[A-Za-z*]', t) or re.fullmatch(r'[A-Za-z]{3}\d+[A-Za-z]{3}', t):
        return t
    return None


def is_garbage_id(raw: str) -> bool:
    """doc §14 step 1: pre-drop only UNAMBIGUOUS garbage — a literal '?' marks a
    truncated extraction (e.g. c.1760?) that would otherwise produce a misleading
    partial-match query. OCR corruption (e.g. 'deITT' for 'delTT') is NOT
    pattern-matched here — it is not reliably detectable without risking
    false-positives on legitimate strings, and it fails correctly on its own
    (returns 0 hits -> recorded unresolved). Detecting it is not worth dropping a
    real variant by mistake."""
    return "?" in raw


def gene_of_vcv(variation_id: str) -> str | None:
    """Cheap gene lookup via esummary for gene-filtering multi-hit results."""
    try:
        r = eutils_get(f"{EUTILS}/esummary.fcgi",
                       _params({"id": variation_id, "retmode": "json"}), 20)
        rec = r.json()["result"][variation_id]
        # gene sits in variation_set[].genes[].symbol or in the title's first paren
        title = rec.get("title", "")
        return gene_from_variation_name(title)
    except EutilsError:
        raise                                   # transient exhaustion -> propagate, don't degrade to None
    except Exception:
        return None


def esearch(term: str) -> list[str]:
    r = eutils_get(f"{EUTILS}/esearch.fcgi",
                   _params({"term": term, "retmode": "json"}), 20)
    return r.json().get("esearchresult", {}).get("idlist", [])


def efetch_vcv(variation_id: str) -> str:
    r = eutils_get(f"{EUTILS}/efetch.fcgi",
                   _params({"id": variation_id, "rettype": "vcv",
                            "is_variationid": "true"}), 30)
    return r.text


def gene_from_variation_name(name):
    """
    Gene is the FIRST parenthetical in a canonical name:
      NM_004006.3(DMD):c.1724T>C (p.Leu575Pro)  -> DMD
    The trailing (p....) is the protein change, NOT the gene. (Caught in offline
    test: taking the last paren returned 'p.Leu575Pro'.)
    """
    if not name or "(" not in name:
        return None
    return name.split("(", 1)[1].split(")", 1)[0]


def extract(xml_text: str) -> dict:
    """Read the 6 fields off the aggregate GermlineClassification (doc §6.2)."""
    root = ET.fromstring(xml_text)
    va = root.find(".//VariationArchive")
    if va is None:
        raise ValueError("no VariationArchive — empty/invalid efetch result")
    agg = va.find(AGG_PATH)
    if agg is None:
        raise ValueError("no aggregate GermlineClassification node")
    desc = agg.findtext("Description")
    dh = agg.find("./DescriptionHistory")
    name = va.get("VariationName")
    return {
        "variation_id": va.get("VariationID"),
        "variation_name": name,
        "gene_from_name": gene_from_variation_name(name),
        "description": desc,
        "bucket": map_bucket(desc),
        "review_status": agg.findtext("ReviewStatus"),
        "date_last_evaluated": agg.get("DateLastEvaluated"),
        "num_submissions": agg.get("NumberOfSubmissions") or va.get("NumberOfSubmissions"),
        "prior_aggregate_one_step": dh.findtext("Description") if dh is not None else None,
    }


# --- Path B: as-of-date historical re-derivation (reuses build_master_resolved_db's
# exact logic: 4-bucket filter + dated, same-date-collapse -> CONFLICTING, backward
# anchor = most recent submission <= as_of_date). Validated 30/30 vs the answer key.
# Fix E (2026-07-09): buckets each submission via the shared _lenient_bucket (was a
# strict case-sensitive dict), so messy real labels ("likely pathogenic",
# "Pathogenic, low penetrance", "Pathogenic; risk factor") anchor correctly, exactly as
# the current-classification path already does. Clean synthetic labels are unaffected. ---
def scv_history(xml_text):
    """Dated per-SCV germline history from a VCV efetch -> a date-collapsed
    [(datetime, bucket)] timeline, same shape/logic as the master build's `history`
    (4-bucket + dated submissions only; same-date disagreement -> CONFLICTING)."""
    root = ET.fromstring(xml_text)
    by_date = {}
    for ca in (el for el in root.iter() if el.tag.endswith("ClinicalAssertion")):
        for cls in ca.iter():
            if cls.tag.endswith("Classification") and cls.get("DateLastEvaluated"):
                g = next(((ch.text or "").strip() for ch in cls.iter()
                          if ch.tag.endswith("GermlineClassification")), None)
                b = _lenient_bucket(g)
                try:
                    d0 = datetime.strptime(cls.get("DateLastEvaluated"), "%Y-%m-%d")
                except ValueError:
                    d0 = None
                if b and d0:
                    by_date.setdefault(d0, set()).add(b)
                break
    return [(d0, next(iter(bs)) if len(bs) == 1 else "CONFLICTING")
            for d0, bs in sorted(by_date.items())]


def asof_bucket(variation_id, as_of_date):
    """The as-of-date historical bucket, re-derived LIVE from ClinVar: the bucket of
    the most-recent submission with date <= as_of_date (backward anchor). Returns None
    if no submission is at/before as_of_date. as_of_date is a datetime."""
    anchor = None
    for d0, b in scv_history(efetch_vcv(variation_id)):
        if d0 <= as_of_date:
            anchor = b
        else:
            break
    return anchor


_ASOF_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}


def parse_asof(stated_test_date, created_utc):
    """as-of datetime for the Path-B historical lookup:
      'Month YYYY' -> the 15th of that month;  'YYYY' -> created_utc;
      Type-B / unparseable / no stated date -> created_utc.
    Returns None if there is no usable date at all (no stated month-year AND no
    created_utc), so the caller does NO as-of lookup -> historical stays NULL,
    preserving decline-on-no-anchor. created_utc is a unix timestamp."""
    s = (stated_test_date or "").strip()
    m = re.match(r"^([A-Za-z]{3,9})\s+(\d{4})$", s)
    if m and m.group(1).lower() in _ASOF_MONTHS:
        return datetime(int(m.group(2)), _ASOF_MONTHS[m.group(1).lower()], 15)
    if created_utc:
        return datetime.utcfromtimestamp(float(created_utc))
    return None


def _esearch_first_or_filter(term, genes):
    """esearch a term; return ('resolved', uid) | ('none',) | ('ambig', idlist).
    On >1 hits, gene-filter against ANY of the post's genes (doc §14 step 3)."""
    idlist = esearch(term)
    time.sleep(SLEEP)
    if len(idlist) == 0:
        return ("none",)
    if len(idlist) == 1:
        return ("resolved", idlist[0])
    # >1: gene-filter against any candidate gene
    genes_up = {g.upper() for g in (genes or []) if g}
    if genes_up:
        matches = []
        for uid in idlist:
            g = gene_of_vcv(uid)
            time.sleep(SLEEP)
            if g and g.upper() in genes_up:
                matches.append(uid)
        if len(matches) == 1:
            return ("resolved", matches[0])
        if len(matches) > 1:
            return ("ambig", matches)
    return ("ambig", idlist)


def resolve(tier: int, *, genes=None, ids=None) -> dict:
    """
    Build query terms for this post's tier in most-specific-first order
    (doc §14), esearch with gene-filter disambiguation against ANY post gene,
    efetch the single hit, extract. Records garbage drops and post-filter
    ambiguity honestly.
    """
    genes = [g for g in (genes or []) if g]
    primary_gene = genes[0] if genes else None
    ids = ids or []
    decoded = [decode_body(i) for i in ids]
    dropped = [d for d in decoded if is_garbage_id(d)]
    usable = [d for d in decoded if not is_garbage_id(d)]

    terms: list[str] = []
    if tier == 2:                                   # rsID
        terms = [term_rsid(i) for i in usable if i.lower().startswith("rs")]
    elif tier == 4:                                 # gene + c./p. (or a legacy label)
        c_ids = [i for i in usable if i.startswith("c.")]
        p_ids = [i for i in usable if i.startswith("p.")]
        # legacy short labels (V617F, R274Q, Gly883Ser) carry no c./p./rs prefix; they
        # search fine as a field-tagged [variant name] phrase, same form as term_gene_p.
        name_ids = [i for i in usable if not i.lower().startswith(("c.", "p.", "rs"))]
        for c in c_ids:
            for p in p_ids:
                terms.append(term_gene_c_p(primary_gene, c, p))
        terms += [term_gene_c(primary_gene, c) for c in c_ids]
        terms += [term_gene_p(primary_gene, p) for p in p_ids]
        terms += [term_gene_p(primary_gene, n) for n in name_ids]   # Fix A: raw legacy label
    else:
        return {"resolved": False, "status": "not_variant_resolving",
                "reason": f"tier {tier} not variant-resolving"}

    if not terms:
        return {"resolved": False,
                "status": "dropped_garbage" if dropped else "no_usable_id",
                "reason": "dropped_garbage" if dropped else "no usable id",
                "dropped": dropped}

    for term in terms:
        status = _esearch_first_or_filter(term, genes)
        if status[0] == "none":
            continue
        if status[0] == "ambig":
            return {"resolved": False, "status": "ambiguous_after_filter",
                    "reason": "ambiguous_after_filter",
                    "term": term, "idlist": status[1], "dropped": dropped}
        uid = status[1]
        out = extract(efetch_vcv(uid))
        time.sleep(SLEEP)
        out.update({"term": term, "queried_genes": genes, "dropped": dropped})
        vn = (out["variation_name"] or "").upper()

        if not genes:
            # Category 3: nothing to cross-check against. Resolved, but the
            # variant identity is unconfirmed (doc §15). Does NOT flow forward
            # as a confident finding; recorded for visibility.
            out["resolved"] = False
            out["status"] = "resolved_unverified"
            out["reason"] = "resolved_unverified (no gene to cross-check)"
            out["gene_crosscheck"] = "no_gene"
        elif any(g.upper() in vn for g in genes):
            # Category 1: resolved AND gene confirmed. The real finding.
            out["resolved"] = True
            out["status"] = "confirmed"
            out["gene_crosscheck"] = "ok"
        else:
            # Category 2: resolved to the WRONG gene — rsID/gene don't go
            # together. A wrong finding is worse than none (doc §15). Dropped
            # for outreach; recorded with what it wrongly hit, for audit.
            out["resolved"] = False
            out["status"] = "gene_mismatch"
            out["reason"] = "gene_mismatch (resolved variant gene not in post genes)"
            out["gene_crosscheck"] = "MISMATCH"
        return out
    return {"resolved": False, "status": "no_hit", "reason": "no hit on any term",
            "terms": terms, "dropped": dropped}


def resolve_rsid(rsid: str, gene: str | None = None) -> dict:
    """Resolve an rsID, optionally constrained by a gene from the post.

    Three cases (locked spec):
      CASE 1 — rsID + gene present: query the COMBO `{rsid}[rs] AND {gene}[gene]`.
               The gene constraint disambiguates server-side; this almost always
               resolves to exactly 1 VCV. 1 hit -> 'confirmed' (reach out).
               0 hits -> 'no_hit' (the rsID and gene may be incoherent, or the
               variant isn't in ClinVar).
      CASE 2 — rsID only, resolves to exactly 1 VCV: 'resolved_unverified' — the
               rsID uniquely identifies one variant so it is trustworthy enough
               to reach out, but tagged lower-confidence (no stated gene to
               cross-check). Reach out.
      CASE 3 — rsID only, resolves to >1 VCV or 0 hits: not resolved
               ('ambiguous_rsid_multi_variant' / 'no_hit'). No reach-out.

    Returns the resolve()-style dict (variation_id, description, bucket,
    date_last_evaluated, num_submissions, ...) plus 'status' and 'discovered_gene'.
    """
    rsid = (rsid or "").strip()
    if not rsid.lower().startswith("rs"):
        rsid = "rs" + rsid.lstrip("rsRS")
    gene = (gene or "").strip() or None

    # ── CASE 1: rsID + gene → combo query ────────────────────────────────────
    if gene:
        term = f"{rsid}[rs] AND {gene}[gene]"
        idlist = esearch(term); time.sleep(SLEEP)
        if len(idlist) == 1:
            out = extract(efetch_vcv(idlist[0])); time.sleep(SLEEP)
            out.update({
                "resolved": True, "status": "confirmed",
                "reason": "rsID+gene combo resolved to a single variant",
                "rsid": rsid, "queried_genes": [gene],
                "discovered_gene": out.get("gene_from_name") or gene,
                "gene_crosscheck": "combo", "term": term,
            })
            return out
        if len(idlist) == 0:
            return {"resolved": False, "status": "no_hit",
                    "reason": "rsID+gene combo returned no ClinVar records",
                    "rsid": rsid, "queried_genes": [gene], "term": term}
        # >1 even WITH the gene constraint → genuinely ambiguous at this locus
        return {"resolved": False, "status": "ambiguous_after_filter",
                "reason": f"rsID+gene combo maps to {len(idlist)} variants",
                "rsid": rsid, "queried_genes": [gene], "idlist": idlist, "term": term}

    # ── CASE 2 / 3: rsID only ────────────────────────────────────────────────
    idlist = esearch(term_rsid(rsid)); time.sleep(SLEEP)
    if len(idlist) == 0:
        return {"resolved": False, "status": "no_hit",
                "reason": "rsID returned no ClinVar records", "rsid": rsid}
    if len(idlist) == 1:
        out = extract(efetch_vcv(idlist[0])); time.sleep(SLEEP)
        disc = out.get("gene_from_name")
        if not disc:
            disc = gene_of_vcv(idlist[0]); time.sleep(SLEEP)
        out.update({
            "resolved": True, "status": "resolved_unverified",
            "reason": "rsID resolved to a single variant; no stated gene to cross-check",
            "rsid": rsid, "discovered_gene": disc, "gene_crosscheck": "no_gene",
        })
        return out
    # CASE 3: bare rsID maps to multiple variants
    cand = []
    for uid in idlist[:10]:
        g = gene_of_vcv(uid); time.sleep(SLEEP)
        if g: cand.append(g)
    return {"resolved": False, "status": "ambiguous_rsid_multi_variant",
            "reason": f"rsID maps to {len(idlist)} ClinVar variants — not uniquely resolvable",
            "rsid": rsid, "idlist": idlist, "candidate_genes": sorted(set(cand))}


def _tier_int(tier_val):
    """tier is stored as a label string e.g. '4_gene_plus_c' or '2_rsid'.
    Extract the leading integer. Accepts a bare int too."""
    if isinstance(tier_val, int):
        return tier_val
    if isinstance(tier_val, str) and tier_val[:1].isdigit():
        return int(tier_val.split("_", 1)[0])
    return None


def main():
    tiers_path = pathlib.Path("eval/v3/b2_post_tiers.json")
    data = json.loads(tiers_path.read_text())
    posts = data if isinstance(data, list) else data.get("posts", [])

    results = []
    for p in posts:
        tier = _tier_int(p.get("tier"))
        if tier not in (2, 4):
            continue
        genes = p.get("genes") or []
        try:
            res = resolve(tier, genes=genes, ids=p.get("ids") or [])
        except UnmappedDescription as e:
            res = {"resolved": False, "status": "unmapped_description",
                   "reason": f"UNMAPPED DESCRIPTION: {e}"}
        except Exception as e:                       # noqa: keep going, record it
            res = {"resolved": False, "status": "error",
                   "reason": f"error: {type(e).__name__}: {e}"}
        res["post_id"] = p.get("post_id")
        res["tier"] = tier
        results.append(res)
        flag = res.get("bucket") or res.get("status") or res.get("reason", "?")
        evaldate = res.get("date_last_evaluated", "") or ""
        print(f"{p.get('post_id'):10} t{tier}  {flag:24} {evaldate:12} "
              f"{res.get('variation_name','')}")

    # stage counter (doc §15) — same buckets work now and for the B2 agent
    from collections import Counter
    stages = Counter(r.get("status", "unknown") for r in results)
    confirmed = stages.get("confirmed", 0)
    unverified = stages.get("resolved_unverified", 0)
    usable = confirmed + unverified          # both have a variant + classification
    summary = {
        "total": len(results),
        "usable": usable,                    # confirmed + resolved_unverified (doc §15)
        "confirmed": confirmed,              # category 1 — gene double-checked
        "resolved_unverified": unverified,   # category 3 — variant found, gene unchecked
        "by_stage": dict(stages),
    }
    out = pathlib.Path("eval/v3/lookup_results.json")
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))

    print("\n--- stage counts (of {} variant-resolving posts) ---".format(len(results)))
    for stage, n in sorted(stages.items(), key=lambda kv: -kv[1]):
        print(f"  {stage:24} {n}")
    print(f"\nUSABLE (variant + classification in hand): {usable}/{len(results)}")
    print(f"  - confirmed (gene double-checked):        {confirmed}")
    print(f"  - resolved_unverified (gene unchecked):   {unverified}")
    print(f"set aside: gene_mismatch / ambiguous / no_hit / dropped_garbage")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
