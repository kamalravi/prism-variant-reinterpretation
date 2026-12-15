"""
Outreach Agents: the Branch-1 and Branch-2 outreach message generators.

Supports Section "Method: The PRISM Pipeline" (Outreach Agent) and
Setting 2: Real data, "Step 4: outreach generator and clinician".

b1_outreach_agent and b2_outreach_agent each produce an OutreachMessage. The
Reddit-posting logic and the dry-run logging live in outreach.py.

Temperature is set explicitly to 0.7. The SDK default leaves temperature unset
(the provider default of 1.0 then applies), which produced more variance and
occasionally dropped instructions such as the required disclaimer. 0.7 keeps the
warm, varied tone the prompts ask for without losing instruction compliance.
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


# The B2 outreach agent uses the frozen prompt in prompts/b2_outreach_frozen.txt
# (sha 5c2834780789), the prompt that generated the reported Step 4 outreach results
# (Setting 2: Real data, "Step 4: outreach generator and clinician"). It is the
# prompt developed in Steps 2-3 and frozen before clinician review.
# B2_OUTREACH_INSTRUCTIONS_V1_INITIAL below is the initial prompt, kept for reference
# (the starting prompt of prompt development); it did not produce the reported numbers.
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
