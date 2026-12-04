"""
ClinVar lookup as an SDK function_tool for the Branch 2 agent.

This module wraps NCBI ClinVar lookups so the new `branch2_agent` can
invoke them autonomously during a Runner pass: the LLM extracts a gene
/ variant from a Reddit post, then calls `lookup_clinvar(...)` to fetch
the current ClinVar classification, then includes the result in its
final structured output.

Until H5b in-place migration, the legacy `src.agents.branch2_vus` keeps
its own copies of these functions and is unaffected by anything here.
H5b removes that duplication.

Block J relationship
--------------------
This is the *in-process* version of what eventually becomes Block J's
shippable variant-normalizer skill (Python library + MCP server). Block
J takes arbitrary variant strings (e.g. 'BRCA1 5382insC') and normalizes
upstream of the lookup. This file takes already-structured arguments
(gene + variant notation) — the LLM does the extraction. They share the
underlying ClinVar API call. See `docs/block_h_design.md` §3.2.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import requests
from agents import function_tool

log = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

CLINVAR_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")

# Single source of truth for the v3 clinvar_lookup module: the retry helper +
# transient-error type live there. Bound ONCE here (cached as _CL) and reused by
# every function below — re-importing per-call could create distinct module
# objects, which would give EutilsError two identities and break `except`.
try:
    from scripts.v3 import clinvar_lookup as _CL
except Exception:
    import importlib.util as _ilu, pathlib as _pl
    _p = _pl.Path(__file__).resolve().parents[2] / "scripts" / "v3" / "clinvar_lookup.py"
    _spec = _ilu.spec_from_file_location("clinvar_lookup_v3", _p)
    _CL = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_CL)
EutilsError = _CL.EutilsError
eutils_get  = _CL.eutils_get

# Case types where calling ClinVar is meaningful. For the other case types
# (vus_no_details, vus_inferred, non_vus_pathogenic, no_vus), the LLM
# should NOT call this tool — there's nothing to look up.
ACTIONABLE_CASES = {"gene_and_variant", "gene_only", "variant_hgvs_only", "variant_rsid_only"}


# ── Low-level NCBI Eutils helpers ─────────────────────────────────────────────

def clinvar_search(term: str) -> list[str]:
    """Search ClinVar and return a list of ClinVar IDs (up to 5)."""
    params: dict = {"db": "clinvar", "term": term, "retmax": 5, "retmode": "json"}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    try:
        resp = eutils_get(f"{CLINVAR_URL}/esearch.fcgi", params, 15)
        return resp.json().get("esearchresult", {}).get("idlist", [])
    except EutilsError:
        raise                       # transient exhaustion -> propagate (retried on resume), not silent []
    except Exception as e:
        log.warning(f"ClinVar search failed: {e}")
        return []


def clinvar_search_count(term: str) -> int:
    """Return the total count of ClinVar results for a search term."""
    params: dict = {"db": "clinvar", "term": term, "retmax": 0, "retmode": "json"}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    try:
        resp = requests.get(f"{CLINVAR_URL}/esearch.fcgi", params=params, timeout=15)
        resp.raise_for_status()
        return int(resp.json().get("esearchresult", {}).get("count", 0))
    except Exception as e:
        log.warning(f"ClinVar count failed: {e}")
        return 0


def clinvar_fetch(clinvar_id: str) -> dict:
    """Fetch ClinVar record details for one ID."""
    params: dict = {"db": "clinvar", "id": clinvar_id, "rettype": "clinvarset", "retmode": "json"}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    try:
        resp = eutils_get(f"{CLINVAR_URL}/esummary.fcgi", params, 15)
        result = resp.json().get("result", {}).get(clinvar_id, {})
        germline = result.get("germline_classification", {})
        scv_list = result.get("supporting_submissions", {}).get("scv", [])
        return {
            "clinvar_id":     clinvar_id,
            "classification": germline.get("description"),
            "last_updated":   germline.get("last_evaluated"),
            "submissions":    len(scv_list) if isinstance(scv_list, list) else 0,
        }
    except EutilsError:
        raise                       # transient exhaustion -> propagate (retried on resume), not silent {}
    except Exception as e:
        log.warning(f"ClinVar fetch failed for {clinvar_id}: {e}")
        return {}


# ── Internal implementation (not exposed as a tool) ───────────────────────────

def _asof(variation_id, as_of_date):
    """Path B: as-of-date historical bucket via the richer clinvar_lookup
    re-derivation. None unless BOTH a resolved variation_id and an as_of_date
    (a datetime) are present. Computed TOOL-SIDE; the LLM never passes a date."""
    if not (variation_id and as_of_date):
        return None
    try:
        return _CL.asof_bucket(str(variation_id), as_of_date)
    except EutilsError:
        raise                       # transient exhaustion -> propagate; do NOT degrade to None (would look like a real no-anchor)
    except Exception as e:
        log.info(f"asof_bucket error: {type(e).__name__}: {e}")
        return None


def _lookup_clinvar_impl(
    case_type: str,
    gene_name: Optional[str] = None,
    variant_hgvs: Optional[str] = None,
    variant_rsid: Optional[str] = None,
    as_of_date=None,
) -> dict:
    """The actual ClinVar lookup logic.

    Returns a dict with keys: clinvar_id, clinvar_classification,
    clinvar_last_updated, clinvar_submissions, clinvar_status. Any value may be
    None if the lookup didn't find / couldn't confidently resolve a record.
    """
    empty = {
        "clinvar_id":             None,
        "clinvar_classification": None,
        "clinvar_last_updated":   None,
        "clinvar_submissions":    None,
        "clinvar_status":         None,
        "historical_bucket_asof": None,
    }

    if case_type not in ACTIONABLE_CASES:
        return {**empty, "clinvar_status": "not_actionable"}

    # ── gene_only: NO specific variant exists in the post. We must NOT fabricate
    # a classification. The old code returned a hardcoded "Uncertain significance"
    # plus a gene-wide VUS count, which falsely looked like the patient's variant
    # was found. A gene alone cannot resolve the patient's variant -> flag only.
    if case_type == "gene_only":
        return {**empty, "clinvar_status": "gene_only_no_variant"}

    # ── rsID paths: resolve via rsID self-enrichment + disambiguation.
    # Tier-2 posts give an rsID but not the gene; resolve_rsid() esearches the
    # rsID, and if it maps to exactly ONE ClinVar variant, that variant (and its
    # own gene) is authoritative -> confirmed. If it maps to several, it's
    # genuinely ambiguous -> no confident finding (a wrong finding is worse than
    # none). This replaces the old blind ids[0] pick.
    import re as _re
    # Fix B (2026-07-09): an rsID may sit in variant_rsid, or the agent may have copied it
    # into variant_hgvs. Route to the rsID resolver whenever a usable rsID exists and the
    # HGVS field has no c./p. token (a genuine gene+HGVS still prefers tier-4 below).
    _rsid = variant_rsid
    if not _rsid and variant_hgvs:
        _mrs = _re.search(r'\brs\d+\b', variant_hgvs)
        if _mrs:
            _rsid = _mrs.group(0)
    _has_cp = bool(_re.search(r'[cp]\.', variant_hgvs or ""))
    if (case_type == "variant_rsid_only" and _rsid) or \
       (case_type == "gene_and_variant" and _rsid and not _has_cp):
        try:
            res = _CL.resolve_rsid(_rsid, gene=gene_name)
        except EutilsError:
            raise                   # transient exhaustion -> propagate (resume), not a wrong no_hit
        except Exception as e:
            log.info(f"resolve_rsid error: {type(e).__name__}: {e}")
            return {**empty, "clinvar_status": "no_hit"}
        # CASE 1 'confirmed' and CASE 2 'resolved_unverified' are BOTH usable
        # (both reach out; resolved_unverified is tagged lower-confidence).
        if res.get("status") in ("confirmed", "resolved_unverified"):
            return {
                "clinvar_id":             res.get("variation_id"),
                "clinvar_classification": res.get("description"),
                "clinvar_last_updated":   res.get("date_last_evaluated"),
                "clinvar_submissions":    (int(res["num_submissions"]) if res.get("num_submissions") else None),
                "clinvar_status":         res.get("status"),
                "discovered_gene":        res.get("discovered_gene"),
                "historical_bucket_asof": _asof(res.get("variation_id"), as_of_date),
            }
        # CASE 3: ambiguous / no_hit -> no confident classification, no reach-out
        return {**empty, "clinvar_status": res.get("status", "no_hit")}

    # ── gene + c./p. (tier 4): route through the richer, AMBIGUITY-AWARE resolver
    # (D9 fix, 2026-06-19). Symmetric with the rsID path: gene-filter the hits and
    # DECLINE on multi-VCV instead of blindly taking clinvar_fetch(ids[0]) — the old
    # first-hit pick silently resolved to a WRONG VCV when a c./p. mapped to 2+ records
    # (e.g. BRCA1 c.4833C>T -> 3 VCVs) and then drafted outreach on the wrong variant.
    # Also normalizes the LLM's verbose 'c.X (p.Y)' into separate c./p. tokens.
    # Fix C (2026-07-09): a variant_hgvs_only case that DID carry a gene (agent mislabel)
    # should use the gene to resolve, exactly like gene_and_variant -> route it here too.
    if gene_name and variant_hgvs and case_type in ("gene_and_variant", "variant_hgvs_only"):
        toks = []
        mc = _re.search(r'c\.[^\s()]+', variant_hgvs or "")
        mp = _re.search(r'p\.[A-Za-z0-9*()=]+', variant_hgvs or "")
        if mc: toks.append(mc.group(0))
        if mp: toks.append(mp.group(0))
        if not toks:                      # Fix A: recover legacy variant labels (V617F, R274Q)
            _lt = _CL.legacy_variant_token(variant_hgvs or "")
            if _lt:
                toks.append(_lt)          # searched raw as a [variant name] phrase in resolve()
        try:
            res = _CL.resolve(4, genes=[gene_name], ids=toks)
        except EutilsError:
            raise                   # transient exhaustion -> propagate (resume), not a wrong no_hit
        except Exception as e:
            log.info(f"tier4 resolve error: {type(e).__name__}: {e}")
            return {**empty, "clinvar_status": "no_hit"}
        if res.get("resolved") and res.get("description"):
            vid = res.get("variation_id")
            return {
                "clinvar_id":             vid,
                "clinvar_classification": res.get("description"),
                "clinvar_last_updated":   res.get("date_last_evaluated"),
                "clinvar_submissions":    (int(res["num_submissions"]) if res.get("num_submissions") else None),
                "clinvar_status":         res.get("status"),        # 'confirmed' (gene cross-checked)
                "historical_bucket_asof": _asof(vid, as_of_date),
            }
        # ambiguous_after_filter / no_hit / gene_mismatch -> DECLINE (no blind pick)
        return {**empty, "clinvar_status": res.get("status") or "no_hit"}

    # ── variant_hgvs_only (no gene): rare, not in the resolved control set — keep the
    # simple quoted-name search (unchanged).
    if case_type == "variant_hgvs_only" and variant_hgvs:
        term = f'"{variant_hgvs}"[variant name]'
        time.sleep(0.34)
        ids = clinvar_search(term)
        if not ids:
            return {**empty, "clinvar_status": "not_in_clinvar"}
        if len(ids) > 1:
            # No gene to cross-check, and a non-gene-specific notation (esp. an intronic
            # c.N+M splice variant) matches the same position across MULTIPLE genes ->
            # genuinely ambiguous. DECLINE instead of blind-picking ids[0] (the last
            # surviving first-hit pick; a cross-gene wrong-VCV otherwise). Symmetric with
            # the rsID (ambiguous_rsid_multi_variant) and tier-4 (ambiguous_after_filter) paths.
            return {**empty, "clinvar_status": "ambiguous_no_gene"}
        time.sleep(0.34)
        record = clinvar_fetch(ids[0])
        return {
            "clinvar_id":             record.get("clinvar_id"),
            "clinvar_classification": record.get("classification"),
            "clinvar_last_updated":   record.get("last_updated"),
            "clinvar_submissions":    record.get("submissions"),
            "clinvar_status":         "resolved_unverified",
            "historical_bucket_asof": _asof(record.get("clinvar_id"), as_of_date),
        }

    return {**empty, "clinvar_status": "no_usable_id"}


# ── SDK function tool ─────────────────────────────────────────────────────────

@function_tool
def lookup_clinvar(
    case_type: str,
    gene_name: Optional[str] = None,
    variant_hgvs: Optional[str] = None,
    variant_rsid: Optional[str] = None,
) -> dict:
    """Look up a genetic variant in NCBI ClinVar to get its current classification.

    Call this tool AFTER you have extracted the gene name and/or variant
    notation from the post. Only call it for these actionable case types:

      - gene_and_variant      (have both gene + HGVS or rsID)
      - gene_only             (have gene name only)
      - variant_hgvs_only     (have HGVS notation only)
      - variant_rsid_only     (have rsID only)

    Do NOT call this tool for: vus_no_details, vus_inferred,
    non_vus_pathogenic, no_vus — there's nothing to look up.

    Args:
        case_type: Which case type applies to this post.
        gene_name: HGNC gene symbol (e.g. 'BRCA2'). Required for
            gene_and_variant and gene_only.
        variant_hgvs: HGVS notation (e.g. 'c.5946delT'). Required for
            variant_hgvs_only; useful for gene_and_variant.
        variant_rsid: dbSNP rsID (e.g. 'rs80358999'). Required for
            variant_rsid_only; useful as a fallback.

    Returns:
        A dict with these keys (any may be None if the lookup didn't find a record):
            clinvar_id              ClinVar VCV ID for the first matching record
            clinvar_classification  e.g. 'Pathogenic', 'Likely pathogenic',
                                    'Uncertain significance', 'Conflicting
                                    classifications', 'Benign', or null
            clinvar_last_updated    Last-evaluated date string or null
            clinvar_submissions     Integer count of submissions for the record,
                                    or null
    """
    return _lookup_clinvar_impl(
        case_type=case_type,
        gene_name=gene_name,
        variant_hgvs=variant_hgvs,
        variant_rsid=variant_rsid,
    )
