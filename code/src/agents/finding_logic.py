"""
Finding-code generation for Branch 2 results (transition model).

Computes `finding` from the reclassification TRANSITION:
  transition_finding(canonical(historical), canonical(current))
where historical = what the patient says they were originally told
(Branch2Result.patient_reported_classification) and current = the ClinVar
lookup. `transition_finding` + `canonical_significance` are copies of
`src/control_set/build_b2_pool.py` and reproduce the pool's expected_finding
for all 1351 entries.

ORDERING NOTE (fix, 2026-05-20)
The transition is attempted FIRST, before any case_type short-circuit. An
earlier version returned `non_vus_pathogenic` whenever case_type was
`non_vus_pathogenic`, on the assumption that such posts had no variant to look
up. That assumption is false: the agent sometimes labels a post
`non_vus_pathogenic` even though it extracted a variant and the ClinVar lookup
succeeded — and the short-circuit then discarded a valid transition. The
control set never expects `non_vus_pathogenic` as a finding, so trusting the
transition whenever both endpoints exist only ever helps; `non_vus_pathogenic`
is reserved for the genuine no-current-classification case.
"""
from __future__ import annotations

from typing import Optional


# ── Canonicalization + transition logic (copied from build_b2_pool.py) ─────────
SIGNIFICANCE_CANONICAL = {
    "benign": "B",
    "likely benign": "LB",
    "uncertain significance": "VUS",
    "likely pathogenic": "LP",
    "pathogenic": "P",
    "pathogenic/likely pathogenic": "P_LP",
    "benign/likely benign": "B_LB",
    "conflicting interpretations of pathogenicity": "CONFLICT",
    "conflicting classifications of pathogenicity": "CONFLICT",
}


def canonical_significance(sig: Optional[str]) -> str:
    s = (sig or "").strip().lower()
    for key, val in SIGNIFICANCE_CANONICAL.items():
        if key in s:
            return val
    return "OTHER"


def transition_finding(early: str, late: str) -> str:
    """Finding from a (historical -> current) canonical-significance transition.
    Copy of build_b2_pool.expected_finding (+ early==late 'no_change' guard)."""
    if early == late:
        return "no_change"
    if early == "VUS" and late in ("P", "LP", "P_LP"):
        return "reclassified_pathogenic"
    if early == "VUS" and late in ("B", "LB", "B_LB"):
        return "reclassified_benign"
    if early in ("P", "LP", "P_LP") and late == "VUS":
        return "conflicting_classifications"
    if early in ("P", "LP", "P_LP") and late in ("B", "LB", "B_LB"):
        return "reclassified_benign"
    if early == "LP" and late == "P":
        return "reclassified_pathogenic"
    if early == "LB" and late == "B":
        return "reclassified_benign"
    if late in ("P", "LP", "P_LP"):
        return "reclassified_pathogenic"
    return "reclassified_benign"


# ── Core logic ──────────────────────────────────────────────────────────────
def generate_finding(
    case_type: Optional[str],
    gene_name: Optional[str] = None,
    clinvar_classification: Optional[str] = None,
    clinvar_submissions: Optional[int] = None,
    clinvar_last_updated: Optional[str] = None,
    patient_reported_classification: Optional[str] = None,
) -> tuple[str, str]:
    gene = gene_name or "unknown gene"
    cl = (clinvar_classification or "").lower()
    last_updated = clinvar_last_updated or "unknown date"
    subs = clinvar_submissions or 0
    reported = patient_reported_classification or None

    if case_type == "no_vus":
        return "no_vus", "Post does not contain a VUS or uncertain genetic result."

    if case_type in ("vus_no_details", "vus_inferred"):
        return "vus_no_details", (
            "VUS confirmed but no gene or variant identified. "
            "Recommend periodic re-evaluation with genetics provider."
        )

    # gene_only: a gene was named but NO specific variant. ClinVar cannot resolve
    # the patient's variant from a gene alone, so we do NOT fabricate a
    # classification or a gene-wide VUS count (which would falsely look like the
    # patient's variant was found). Flag only; no reach-out.
    if case_type == "gene_only":
        return "gene_only_no_variant", (
            f"Post names {gene} but no specific variant — ClinVar cannot resolve "
            f"the patient's variant. No variant-level finding."
        )

    # ── TRANSITION FIRST ─────────────────────────────────────────────────────
    # Whenever we have BOTH a patient-reported historical classification AND a
    # current ClinVar classification, compute the (historical -> current)
    # transition regardless of case_type. Do NOT let a case_type short-circuit
    # discard a valid transition. Literal `conflicting` aggregates are handled
    # below (transition_finding doesn't model CONFLICT as an endpoint).
    early = canonical_significance(reported)
    late = canonical_significance(clinvar_classification)
    if reported and cl and "conflicting" not in cl and early != "OTHER" and late != "OTHER":
        finding = transition_finding(early, late)
        return finding, _transition_detail(
            finding, gene, reported, clinvar_classification, last_updated, subs
        )

    # ── No usable transition from here ───────────────────────────────────────
    # Patient reports a Pathogenic/Likely Pathogenic result but there is no
    # current classification to compare against (no extractable variant, or the
    # lookup was not performed / returned nothing).
    if case_type == "non_vus_pathogenic":
        return "non_vus_pathogenic", (
            "Post reports a Pathogenic/Likely Pathogenic result but no specific "
            "variant could be verified against current ClinVar status."
        )

    if not cl:
        return "not_in_clinvar", (
            f"No ClinVar record found for {gene}. Variant may be novel — "
            f"recommend genetics provider consultation."
        )

    # Literal 'conflicting' aggregate from ClinVar (0 in the control pool).
    if "conflicting" in cl:
        return "conflicting_classifications", (
            f"{gene} variant has conflicting classifications in ClinVar "
            f"(last updated: {last_updated}, {subs} submissions) — labs disagree "
            f"on pathogenicity. Recommend re-contacting your genetics provider "
            f"for an updated interpretation."
        )

    # gene_only: VUS entries in this gene but not the user's specific variant.
    if case_type == "gene_only":
        if "uncertain" in cl:
            return "new_evidence", (
                f"{gene} has {subs} Variant(s) of Uncertain Significance in ClinVar. "
                f"Evidence on {gene} VUS may have been updated since your test — "
                f"recommend re-contacting your genetics provider for an updated "
                f"interpretation."
            )
        return "vus_no_details", (
            f"ClinVar data found for {gene} but could not determine VUS status "
            f"without specific variant."
        )

    # ── FALLBACK: current-state mapping (no usable historical) ───────────────
    if "pathogenic" in cl and "likely" not in cl and "benign" not in cl:
        return "reclassified_pathogenic", (
            f"{gene} variant is Pathogenic in ClinVar "
            f"(last updated: {last_updated}, {subs} submissions). "
            f"Urgent: recommend immediate genetics provider contact."
        )
    if "likely pathogenic" in cl:
        return "reclassified_pathogenic", (
            f"{gene} variant is Likely Pathogenic in ClinVar "
            f"(last updated: {last_updated}, {subs} submissions). "
            f"Recommend contacting genetics provider."
        )
    if "benign" in cl:
        return "reclassified_benign", (
            f"{gene} variant is Benign/Likely Benign in ClinVar "
            f"(last updated: {last_updated}, {subs} submissions). "
            f"Recommend confirming with genetics provider."
        )
    if "uncertain" in cl and subs > 1:
        return "new_evidence", (
            f"{gene} VUS has {subs} ClinVar submissions "
            f"(last updated: {last_updated}). New evidence may be available — "
            f"recommend re-evaluation."
        )
    if "uncertain" in cl:
        return "no_change", (
            f"{gene} VUS remains uncertain in ClinVar "
            f"(last updated: {last_updated}). Periodic re-evaluation recommended."
        )
    return "no_change", f"{gene} variant status in ClinVar: {cl} (last updated: {last_updated})."


def _transition_detail(finding, gene, reported, current, last_updated, subs) -> str:
    base = (f"(originally reported as {reported}; ClinVar now {current}, "
            f"last updated {last_updated}, {subs} submissions)")
    if finding == "reclassified_pathogenic":
        return (f"{gene} variant reclassified toward pathogenic {base}. "
                f"Recommend contacting your genetics provider promptly.")
    if finding == "reclassified_benign":
        return (f"{gene} variant reclassified toward benign {base}. "
                f"Recommend confirming with your genetics provider.")
    if finding == "conflicting_classifications":
        return (f"{gene} variant's earlier classification is now in question {base} — "
                f"the prior result may no longer hold. Recommend re-contacting your "
                f"genetics provider for an updated interpretation.")
    if finding == "no_change":
        return (f"{gene} variant classification is unchanged {base}. "
                f"Periodic re-evaluation recommended.")
    return f"{gene} variant {finding} {base}."


# ── Path B: as-of-date historical (the lookup, never the patient's stated value) ──
_BUCKET_TO_SIG = {"P+LP": "pathogenic", "B+LB": "benign", "VUS": "uncertain significance",
                  "CONFLICTING": "conflicting classifications of pathogenicity"}


def generate_finding_asof(
    case_type: Optional[str],
    gene_name: Optional[str],
    clinvar_classification: Optional[str],
    found_historical_bucket: Optional[str],
    patient_reported_classification: Optional[str] = None,
    clinvar_submissions: Optional[int] = None,
    clinvar_last_updated: Optional[str] = None,
) -> tuple[str, str, Optional[bool]]:
    """Path B finding: historical = `found_historical_bucket` (the as-of-date LIVE
    ClinVar re-derivation), ALWAYS — never the patient's stated value. Computes
    finding = found_historical -> current.

    Returns (finding, finding_detail, stated_vs_found) where `stated_vs_found` is a
    REPORTED consistency signal (does the patient's stated classification agree with
    the as-of lookup?) — never used for grading. Additive; the patient-stated
    `generate_finding` path is unchanged for production until explicitly flipped.
    """
    gene = gene_name or "variant"
    found_sig = _BUCKET_TO_SIG.get(found_historical_bucket)
    early = canonical_significance(found_sig)
    late = canonical_significance(clinvar_classification)
    cl = (clinvar_classification or "").lower()
    last_updated = clinvar_last_updated or "unknown date"
    subs = clinvar_submissions or 0

    def _stated_bucket(s):
        s = (s or "").lower()
        if "conflict" in s: return "CONFLICTING"
        if "pathogenic" in s: return "P+LP"          # also "likely pathogenic"
        if "benign" in s: return "B+LB"              # also "likely benign"
        if "vus" in s or "uncertain" in s or "unknown significance" in s: return "VUS"
        return None
    stated_vs_found = None
    if patient_reported_classification and found_historical_bucket:
        sb = _stated_bucket(patient_reported_classification)
        stated_vs_found = (sb is not None and sb == found_historical_bucket)

    # No as-of historical (lookup found nothing at/before the date) -> current-state
    # fallback (same mapping as the patient-omit path), so we never invent a transition.
    if not found_historical_bucket:
        f, d = generate_finding(case_type, gene_name, clinvar_classification,
                                clinvar_submissions, clinvar_last_updated, None)
        return f, d, stated_vs_found

    # Current aggregate is CONFLICTING -> the prior clean call is now contested.
    if "conflicting" in cl:
        return "conflicting_classifications", _transition_detail(
            "conflicting_classifications", gene, found_sig, clinvar_classification,
            last_updated, subs), stated_vs_found

    # No current to compare against -> can't form a transition.
    if early == "OTHER" or late == "OTHER" or not cl:
        f, d = generate_finding(case_type, gene_name, clinvar_classification,
                                clinvar_submissions, clinvar_last_updated, None)
        return f, d, stated_vs_found

    finding = transition_finding(early, late)
    return finding, _transition_detail(
        finding, gene, found_sig, clinvar_classification, last_updated, subs), stated_vs_found


# ── Adapters ──────────────────────────────────────────────────────────────────
def generate_finding_from_dicts(extraction: dict, clinvar: dict) -> tuple[str, str]:
    return generate_finding(
        case_type=extraction.get("case_type"),
        gene_name=extraction.get("gene_name"),
        clinvar_classification=clinvar.get("clinvar_classification"),
        clinvar_submissions=clinvar.get("clinvar_submissions"),
        clinvar_last_updated=clinvar.get("clinvar_last_updated"),
        patient_reported_classification=extraction.get("patient_reported_classification"),
    )


def generate_finding_from_branch2_result(result) -> tuple[str, str]:
    return generate_finding(
        case_type=result.case_type,
        gene_name=result.gene_name,
        clinvar_classification=result.clinvar_classification,
        clinvar_submissions=result.clinvar_submissions,
        clinvar_last_updated=getattr(result, "clinvar_last_updated", None),
        patient_reported_classification=getattr(result, "patient_reported_classification", None),
    )
