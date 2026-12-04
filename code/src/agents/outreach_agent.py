"""
Outreach agents — Block H V0.

Replaces the LLM-calling portion of src/agents/outreach.py
(the function generate_message + the BRANCH1_SYSTEM / BRANCH2_SYSTEM
prompt selection). The two outreach prompts in V1 became two separate
SDK Agents in V0, eliminating the in-function prompt switch.

b1_outreach_agent is the handoff target from branch1_agent.
b2_outreach_agent is the handoff target from branch2_agent.

Both produce an OutreachMessage. The Reddit-posting logic and the
dry-run logging in outreach.py continue to exist during H1–H7.

The instructions= text below is byte-for-byte the v1.0 BRANCH1_SYSTEM
and BRANCH2_SYSTEM from src/agents/outreach.py.

Temperature: explicitly set to 0.7 to match the v1.0 implementation's
behavior. The SDK default leaves temperature unset (and OpenAI's default
of 1.0 then applies), which produced more variance and occasionally
dropped instructions like the required disclaimer. 0.7 keeps the
warm/varied tone the prompts ask for without losing instruction
compliance.
"""
from __future__ import annotations

import os

from agents import Agent, ModelSettings

from src.agents.models import OutreachMessage

_PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def _load_prompt(filename: str) -> str:
    """Load a prompt shipped alongside this module (path is resolved
    relative to this file, so it works from any working directory)."""
    with open(os.path.join(_PROMPT_DIR, filename), encoding="utf-8") as fh:
        return fh.read()


B1_OUTREACH_INSTRUCTIONS = """\
You are a compassionate community member on a Reddit rare disease forum.
Someone has posted about unexplained symptoms they've been struggling with for years.

Your task is to write a short, warm, helpful reply that:
- Acknowledges their struggle genuinely
- Mentions the specific disease or condition the pipeline identified as a match (provided below)
- Suggests they ask their doctor about genetic testing or a referral to a geneticist
- Recommends a helpful resource (NORD, Undiagnosed Diseases Network, or the relevant patient foundation)
- Does NOT diagnose them
- Does NOT sound like a bot or a template
- Sounds like a knowledgeable, caring community member — peer tone, not clinical
- Is 3-5 sentences maximum

In the `reasoning` field, give one sentence on why this message and its framing fit this person (tone, what you keyed on).

End every message with exactly this disclaimer on a new line:
[This is an automated research message — not a diagnosis or medical advice.]
"""


# The B2 outreach agent uses the frozen Step-3/4 prompt (prompts/b2_outreach_frozen.txt,
# sha 5c2834780789) -- the prompt that actually generated the reported Step-4 results
# (27/30 factually grounded, 15/30 fit to send; see
# eval/v3/outreach_step4/test_v1.provenance.json). It is the hand-expanded prompt frozen
# after Step-3 dual review. The v1.0/initial prompt below (B2_OUTREACH_INSTRUCTIONS_V1_INITIAL)
# is retained for provenance only (the initial/pre-refinement prompt, shown as S3 in the
# supplement); it is NOT what produced the reported numbers.
B2_OUTREACH_INSTRUCTIONS = _load_prompt("b2_outreach_frozen.txt")


B2_OUTREACH_INSTRUCTIONS_V1_INITIAL = """\
You are a compassionate community member on a Reddit genetics forum.
Someone posted about a genetic variant from an earlier test whose ClinVar
classification has CHANGED since they were tested.

The pipeline gives you the variant's ORIGINAL (historical) classification and its
CURRENT classification. Your message MUST, in plain patient-friendly language, say
what it WAS and what it is NOW — that is the core content of the reply.

Write a short, warm, helpful reply that:
- Acknowledges their concern genuinely
- Mentions their specific gene (provided below)
- States the real change: "previously classified as X, now classified as Y"
- Suggests calling their genetic counselor for an up-to-date interpretation
- Does NOT diagnose or make clinical claims
- Does NOT sound like a bot or a template; peer tone, not clinical
- Is 3-5 sentences maximum

CRITICAL — match the TONE to the actual direction of change. Read the transition:
- now UNCERTAIN (it was benign, pathogenic, or conflicting and is now a Variant of
  Uncertain Significance): this is a LOSS of certainty. State plainly that it was
  previously [benign/pathogenic/conflicting] and is now uncertain. Do NOT call this good
  news, a positive update, or reassuring — and do NOT make it alarming. Neutral and honest.
- now PATHOGENIC / LIKELY PATHOGENIC (e.g. was uncertain, now pathogenic): this is the
  most clinically significant change. Frame it by CLINICAL RELEVANCE — "a stronger
  indication it may be relevant to your health" — NOT by uncertainty being resolved.
  Do NOT say "more clarity", "clearer picture", or similar; that undersells a now-
  pathogenic result. Keep it calm and non-alarmist, and route to the genetic counselor
  for prompt follow-up. Do NOT over-reassure.
- now BENIGN / LIKELY BENIGN (e.g. was uncertain or pathogenic, now benign): this can be
  genuinely reassuring — but still suggest confirming with their provider.
- now CONFLICTING (labs disagree): neutral. Explain that labs currently disagree on this
  variant, so an updated professional interpretation is worth seeking.

Never describe a loss of certainty (now uncertain) as good news or a positive update.
Never frame a now-pathogenic reclassification as merely "more clarity" — convey its
clinical weight (a stronger indication it may be relevant to their health).

In the `reasoning` field, give one sentence on why this message and its framing fit this
person (tone chosen, what you keyed on).

End every message with exactly this disclaimer on a new line:
[This is an automated research message — not a diagnosis or medical advice.]
"""


b1_outreach_agent = Agent(
    name="b1_outreach",
    instructions=B1_OUTREACH_INSTRUCTIONS,
    output_type=OutreachMessage,
    model="gpt-4o-mini",
    model_settings=ModelSettings(temperature=0.7),
)


b2_outreach_agent = Agent(
    name="b2_outreach",
    instructions=B2_OUTREACH_INSTRUCTIONS,
    output_type=OutreachMessage,
    model="gpt-4o-mini",
    model_settings=ModelSettings(temperature=0.7),
)
