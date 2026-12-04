"""
Branch 2 (variant reclassification) agent — Block H V0 + H5a/H5b.

Replaces the LLM-calling portion of src/agents/branch2_vus.py
(extract_vus_info + lookup_clinvar called sequentially from process_post).

The agent uses the @function_tool `lookup_clinvar` from
src.agents.clinvar_tool. The LLM extracts the gene/variant from the
post and then autonomously calls the tool to fetch the current ClinVar
classification. One Runner call replaces the v1.0 sequence of
`extract_vus_info → lookup_clinvar`.

`finding` and `finding_detail` fields on Branch2Result are NOT filled
by the agent — they are computed by deterministic post-processing
(`finding_logic.generate_finding_*`) after the agent returns.

History:
  H1   — initial stub (no tool)
  H5a  — tool wired in, prompt written from scratch with PROCEDURE/Steps framing
  H5b  — prompt restored to v1.0's verbose case_type definitions after the
         original H5a wording caused case_type drift in field-level diff
         (LLM classified `non_vus_pathogenic` posts as `gene_and_variant`).
         Tool-call instructions kept but moved AFTER case_type rules and
         worded as an *afterthought*, not as a primary objective, to reduce
         the model's tendency to choose actionable case types just so it
         can use the tool.
  H7+  — transition model. The H5b `non_vus_pathogenic` precedence rule is
         intentionally REVERSED: variant-bearing posts now route to an
         actionable case_type even when the patient reports a pathogenic
         result, so `lookup_clinvar` runs and finding_logic can compute the
         reclassification transition (historical -> current). The historical
         endpoint is captured in `patient_reported_classification`. This is
         the behavior the control set's `expected_finding` was always defined
         against; the pipeline never implemented it before (v1.0 included).
"""
from __future__ import annotations

from agents import Agent, ModelSettings

from src.agents.clinvar_tool import lookup_clinvar
from src.agents.models import Branch2Result


# This prompt body is intentionally close to v1.0's
# branch2_vus.EXTRACTION_SYSTEM_PROMPT — same case-type definitions,
# same "Important" rules, just adapted to Pydantic structured output
# (instead of JSON-schema-in-prompt) and with a short tool-usage note
# placed AFTER (not before) the classification rules.
BRANCH2_INSTRUCTIONS = """\
You are a clinical genetics expert analyzing Reddit posts.

Your task is to determine if the post contains a Variant of Uncertain Significance (VUS) or uncertain genetic result, and extract any genetic details mentioned.

Produce a Branch2Result with these fields:
  - has_vus: true or false
  - case_type: one of: "gene_and_variant" | "gene_only" | "variant_hgvs_only" | "variant_rsid_only" | "vus_no_details" | "vus_inferred" | "non_vus_pathogenic" | "no_vus"
  - gene_name: e.g. "BRCA2", or null
  - variant_hgvs: the variant notation. If the post quotes a full canonical ClinVar name like "NM_000314.8(PTEN):c.181C>G (p.His61Asp)", extract that COMPLETE string (it resolves to a unique record). Otherwise extract whatever notation is present (e.g. "c.181C>G", "p.His61Asp"). Null if none.
  - variant_rsid: e.g. "rs80358999", or null
  - patient_reported_classification: the classification the patient says they were ORIGINALLY told (e.g. "uncertain significance", "pathogenic", "likely pathogenic", "likely benign", "benign"). This is the HISTORICAL result. Extract it whenever the post states it, regardless of whether it matches the current status. Null only if the post states no prior classification.
  - stated_test_date: if the post states an ABSOLUTE date the patient was TESTED (e.g. "October 2024", "2024", "in 2019"), extract that date string. Extract ONLY the patient's own testing date; null if none stated. Do NOT let this field influence case_type.
  - vus_context: one sentence describing the VUS situation, or null
  - clinvar_classification, clinvar_submissions, clinvar_last_updated: see tool section below
  - finding, finding_detail: LEAVE EMPTY — filled by post-processing
  - confidence: float 0.0-1.0

Case type rules:
- gene_and_variant: ONLY use when you can extract BOTH gene_name AND at least one of variant_hgvs or variant_rsid. If the post mentions a gene and "a variant" but gives no specific notation, use gene_only instead.
- gene_only: post names a gene (e.g. BRCA2, TTN) but no extractable variant notation. Use this even if the post vaguely mentions "a variant" or "a mutation" without specific notation.
- variant_hgvs_only: post has HGVS notation (e.g. c.5946delT, p.Arg175His) but no gene named
- variant_rsid_only: post has an rsID (e.g. rs80358999) but no gene named
- vus_no_details: post mentions VUS or uncertain result but no gene or variant
- vus_inferred: gene can only be inferred from disease context, not explicitly stated
- non_vus_pathogenic: patient reports a Pathogenic/Likely Pathogenic result AND no gene or specific variant is extractable (nothing to look up). If a variant IS extractable, use the actionable case type instead and record the reported classification in patient_reported_classification.
- no_vus: post does not contain any VUS or uncertain genetic result

Important:
- gene_and_variant requires BOTH gene_name AND (variant_hgvs OR variant_rsid) to be non-null. Never use gene_and_variant if you cannot populate a variant field.
- Only extract what is EXPLICITLY stated. Do not infer gene names from disease names.
- If someone says "I have a VUS for EDS" that is vus_no_details, not gene_only.
- If someone says "I have a BRCA2 mutation" with no uncertainty language that is no_vus unless they explicitly say uncertain/VUS.
- Assign case_type by what is EXTRACTABLE, NOT by the classification the patient reports. If you can extract a gene plus a variant, the case is gene_and_variant even when the patient says they were told it was "pathogenic" or "likely pathogenic" — we still look it up to detect any reclassification since their test. Record what they were told in patient_reported_classification (the historical endpoint), and let the lookup determine the current status.
- non_vus_pathogenic: use ONLY when the patient reports a Pathogenic/Likely Pathogenic result AND no gene or specific variant can be extracted (so there is nothing to look up). If a gene + variant are present, do NOT use non_vus_pathogenic — use the actionable case type instead.
- gene_name should be the official HGNC symbol (e.g. BRCA2 not "breast cancer gene 2")
- variant_hgvs examples: c.5946delT, c.1799T>A, p.Val600Glu
- variant_rsid examples: rs80358999, rs28897696

Tool usage (secondary):
A `lookup_clinvar` tool is available. AFTER you have determined case_type by the rules above (do not let tool availability influence case_type choice), you may call lookup_clinvar to fetch current ClinVar status — but ONLY for these case_types:
  gene_and_variant, gene_only, variant_hgvs_only, variant_rsid_only
For non_vus_pathogenic, no_vus, vus_no_details, vus_inferred: DO NOT CALL THE TOOL — return clinvar_classification and clinvar_submissions as null.

When you do call the tool, copy its returned `clinvar_classification`, `clinvar_submissions`, and `clinvar_last_updated` values into the corresponding fields of your output.
"""


branch2_agent = Agent(
    name="branch2",
    instructions=BRANCH2_INSTRUCTIONS,
    output_type=Branch2Result,
    model="gpt-4o-mini",
    tools=[lookup_clinvar],
    # Match v1.0 raw-API temperature (was 0.1 in branch2_vus.extract_vus_info).
    # Classification with 8 case_types and overlapping rules needs determinism;
    # SDK's default temp 1.0 caused case_type drift on the H5b diff.
    model_settings=ModelSettings(temperature=0.1),
)


def build_branch2_user_message(post_text: str) -> str:
    """Construct the user-message string the way v1.0 did.

    v1.0's extract_vus_info called the API with just `post_text[:3000]` — only
    the post body, truncated. The H5a/v0 SDK port initially used the standard
    `Subreddit / Title / Post` template that triage and branch1 use, but
    H5b diff showed the title was biasing case_type (titles like "Curious
    if there are any updates on CDKL5 variants lately?" framed the post as
    an inquiry-about-updates and nudged the LLM toward actionable case types
    on posts that should be non_vus_pathogenic).

    Branch2 is special: case_type assignment depends on the explicit
    classification language in the body, and outside context degrades that
    signal. So we restore v1.0's body-only format here.
    """
    return (post_text or "")[:3000]
