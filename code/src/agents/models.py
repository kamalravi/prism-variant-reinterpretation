"""
Pydantic output types for the Block H agent pipeline.

Each LLM-calling agent in src/agents/*_agent.py has its output constrained
to one of these types. The SDK enforces the schema on the agent's final
answer — no more manual JSON parsing in each agent.

These types flow through:
  - the Runner (which enforces them on every agent run)
  - on_handoff hooks (read the structured output and persist to DB tables)
  - tracing spans (output values appear in trace JSONL for audit)
  - the Block I scorecard runner (asserts on these field values)

The types intentionally mirror the field shapes that the existing v1.0
agents in triage.py / branch1_phenotype.py / branch2_vus.py / outreach.py
currently produce as dicts. V0 of the SDK refactor (this H1–H8) preserves
the shapes byte-for-byte; refinements come in later phases (Block C prompt
iteration).
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ─── Triage ──────────────────────────────────────────────────────────────────

TriageBranch = Literal["BRANCH_1", "BRANCH_2", "IRRELEVANT"]


class TriageResult(BaseModel):
    """Output of the triage agent. Determines pipeline routing.

    branch:
      BRANCH_1   — phenotype-only candidate (no prior genetic testing)
      BRANCH_2   — variant-reclassification candidate (has VUS or genetic result)
      IRRELEVANT — not a genetic-testing candidate
    """
    branch: TriageBranch = Field(
        description="Which branch this post should be routed to."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in this triage decision, 0.0 to 1.0."
    )
    reasoning: str = Field(
        description="One-to-two-sentence rationale for the branch decision."
    )


# ─── Branch 1 ────────────────────────────────────────────────────────────────

ConditionConfidence = Literal["low", "moderate", "high"]


class ConditionCandidate(BaseModel):
    """A single condition candidate produced by Branch 1."""
    category: str = Field(
        description="Broad category, e.g. 'hereditary cancer syndrome', "
                    "'connective tissue disorder'."
    )
    candidate_conditions: list[str] = Field(
        description="Specific conditions consistent with the phenotype. "
                    "Real, recognized clinical entities only."
    )
    candidate_genes: list[str] = Field(
        default_factory=list,
        description="HGNC gene symbols. Only included if strongly suggested."
    )
    confidence: ConditionConfidence = Field(
        description="Confidence in this candidate."
    )


class Branch1Result(BaseModel):
    """Output of the Branch 1 (phenotype-only) agent."""
    phenotypic_features: list[str] = Field(
        default_factory=list,
        description="HPO-style clinical features extracted from the post."
    )
    genetic_testing_indicated: bool = Field(
        description="Whether the post warrants genetics evaluation per "
                    "ACMG-style referral criteria."
    )
    indication_reasoning: str = Field(
        description="One-sentence rationale for the genetic_testing_indicated decision."
    )
    condition_candidates: list[ConditionCandidate] = Field(
        default_factory=list,
        description="Condition candidates. Empty list if no testing indicated."
    )
    outreach_focus: Optional[str] = Field(
        default=None,
        description="Short phrase for personalizing outreach. Null if no testing "
                    "indicated."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Overall confidence in the Branch 1 assessment, 0.0 to 1.0."
    )


# ─── Branch 2 ────────────────────────────────────────────────────────────────

VUSCaseType = Literal[
    "gene_and_variant",      # patient knows both gene and specific variant
    "gene_only",             # gene mentioned without specific variant
    "variant_hgvs_only",     # HGVS mentioned without clear gene context
    "variant_rsid_only",     # rsID mentioned
    "vus_no_details",        # mentions VUS but no specific details
    "vus_inferred",          # gene inferable from disease context, not explicit
    "no_vus",                # no VUS mentioned (shouldn't reach B2)
    "non_vus_pathogenic",    # mentions a pathogenic variant, not VUS
]


class Branch2Result(BaseModel):
    """Output of the Branch 2 (variant reclassification) agent.

    Combines extraction (gene/variant from text) with the ClinVar lookup
    result (current classification). In H5+ the agent calls `lookup_clinvar`
    as a tool during its run, so clinvar_classification / clinvar_submissions
    are populated from the tool's return value.

    The `finding` and `finding_detail` fields are typically populated by
    deterministic post-processing on (case_type, clinvar_classification)
    rather than by the LLM itself. See block_h_design.md §3.2.
    """
    has_vus: bool = Field(
        description="Whether the post mentions a Variant of Uncertain Significance "
                    "or an uncertain genetic result."
    )
    case_type: VUSCaseType = Field(
        description="What kind of VUS-related information the post contains."
    )
    gene_name: Optional[str] = Field(
        default=None,
        description="HGNC gene symbol if mentioned (e.g. 'BRCA1')."
    )
    variant_hgvs: Optional[str] = Field(
        default=None,
        description="HGVS variant notation if mentioned (e.g. 'c.5266dupC')."
    )
    variant_rsid: Optional[str] = Field(
        default=None,
        description="dbSNP rsID if mentioned (e.g. 'rs80357906')."
    )
    patient_reported_classification: Optional[str] = Field(
        default=None,
        description="The classification the patient says they were ORIGINALLY told "
                    "(the historical result), verbatim-ish from the post — e.g. "
                    "'uncertain significance', 'pathogenic', 'likely pathogenic', "
                    "'likely benign', 'benign'. This is the HISTORICAL endpoint of "
                    "the reclassification; finding_logic compares it against the "
                    "current ClinVar classification to compute the transition. "
                    "Extract it regardless of whether it matches the current status. "
                    "Null only if the post states no prior classification."
    )
    stated_test_date: Optional[str] = Field(
        default=None,
        description="If the post states an ABSOLUTE date the patient was TESTED "
                    "(e.g. 'October 2024', '2024'), extract it verbatim. Anchors the "
                    "as-of-date historical ClinVar lookup (Path B). Null if none stated "
                    "(the pipeline then falls back to the post's created_utc)."
    )
    vus_context: Optional[str] = Field(
        default=None,
        description="Short context phrase about the VUS situation."
    )
    clinvar_classification: Optional[str] = Field(
        default=None,
        description="Current ClinVar classification (e.g. 'Pathogenic', "
                    "'Uncertain significance'). Populated by lookup_clinvar tool."
    )
    clinvar_submissions: Optional[int] = Field(
        default=None,
        description="Count of ClinVar submissions. Populated by lookup_clinvar tool."
    )
    clinvar_last_updated: Optional[str] = Field(
        default=None,
        description="Date the ClinVar germline classification was last evaluated "
                    "(e.g. '2024-03-15'). Populated by lookup_clinvar tool. Used by "
                    "finding_logic to produce informative outreach detail strings; "
                    "the finding code itself does not depend on this field."
    )
    finding: str = Field(
        default="",
        description="Finding code (e.g. 'reclassified_pathogenic', 'still_vus'). "
                    "Typically computed by post-processing on (case_type, "
                    "clinvar_classification)."
    )
    finding_detail: str = Field(
        default="",
        description="Human-readable detail of the finding for outreach context."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Overall confidence in the Branch 2 assessment, 0.0 to 1.0."
    )


# ─── Outreach ────────────────────────────────────────────────────────────────

class OutreachMessage(BaseModel):
    """Output of either the b1_outreach_agent or b2_outreach_agent."""
    text: str = Field(
        description="The 3-to-5-sentence Reddit-shaped outreach message."
    )
    reasoning: str = Field(
        description="One-sentence rationale for why this message and its framing fit this person (tone chosen, what was keyed on)."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the message's appropriateness, 0.0 to 1.0."
    )
