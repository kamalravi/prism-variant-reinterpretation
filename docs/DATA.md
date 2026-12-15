# Data

## Included in this repository

| File | What it is |
|------|-----------|
| `data/control_set_synthetic/` | The full synthetic control set (6,940 posts): 4,500 B2 (identifier tiers 2, 4 and 5), 1,361 B1 and 1,079 irrelevant, each with its embedded answer key |
| `data/control_graded_results.json` | Cached pipeline outputs and answer keys for the 4,500-post B2 control set |
| `data/controlset_answer_key.json` | Answer keys |
| `data/control_sample_posts.json` | 12-post sample used by the demo trace |
| `data/triage_b2_rate_by_community.csv` | Triage-label distribution: B2 rate per community (32 communities) |
| `data/triage_b2_rate_by_year.csv` | Triage-label distribution: B2 rate per year (2014 to 2026) |
| `data/branch2_funnel.csv` | Variant-resolution distribution: the Branch-2 funnel down to the 123 candidates |
| `data/subreddit_metadata.json` | The 32-community list with community-level counts |
| `data/outreach_step4_clinician_ratings.csv` | The clinician's six-dimension ratings and fit-to-send verdicts for the 30 held-out Step-4 drafts (27 factually grounded, 15 fit to send) |
| `data/outreach_step4_messages_redacted.csv` | The same 30 drafts with fit-to-send labels, personal context replaced by placeholders (see below) |
| `data/revision/dated_split_archive_check.json` | Dated split: the 123 candidates against ClinVar's archived monthly releases at the test date (counts by status and transition) |
| `data/revision/dated_split_synthetic_demo.json` | The archived-release lookup run on 60 synthetic control posts (public demo of the dated split method) |
| `data/revision/dated_split_submission_check.json` | Dated split: whether the pipeline's earlier submission already disagreed with others at the test date (counts) |
| `data/revision/triage_pilot_eval.json` | Triage precision against the two annotators' pilot labels |
| `data/revision/content_only_ablation.json` | Triage with the community name hidden |
| `data/revision/baseline_agents_score.json` | Off-the-shelf agents compared with PRISM on the same posts |
| `data/revision/outreach_judge_score.json` | Template and no-Coach outreach baselines, scored by a blinded LLM judge and compared with the clinician |
| `data/revision/keyword_baseline.json` | Keyword triage baseline on the pilot posts |
| `data/revision/nipt_breakdown.json` | Prenatal screening (NIPT) posts in triage and Branch-2 |
| `data/revision/monthly_volume.json` | Monthly post volume and incremental triage cost |

The synthetic control posts are generated backward from real ClinVar variants; no real user text is included.
All files in `data/revision/` are aggregate summaries (counts, rates, intervals).

## Redacted messages

The 30 clinician-rated drafts were written for real posts and are personalized to them. To release them without
indirect identifiers, every detail that could help locate the original post is replaced by a placeholder. The
ClinVar explanation, tone, referral and disclaimer are kept as generated. No message shares an eight-word sequence
with its source post.

| Placeholder | Replaces |
|---|---|
| `[GENE]`, `[GENE2]`, `[GENE3]` | Gene symbols |
| `[VARIANT]`, `[VARIANT DETAIL]` | Variant names (HGVS, rsID) and exon-level detail |
| `[LAB]`, `[LAB 2]` | Testing laboratories and institutions |
| `[RELATIVE]` | Family members |
| `[CONDITION]`, `[CONDITION 2]` | Named diagnoses and syndromes |
| `[FAMILY HISTORY]` | Specific family medical history |
| `[PERSONAL HEALTH DETAIL]` | Symptoms, results and treatments specific to the poster |
| `[TEST]` | Named clinical tests |
| `[SPECIALIST]` | Medical specialties |
| `[TIME]` | Dates and months |
| `[ACTIVITY]`, `[TRAIT]`, `[TRAIT DETAIL]` | Personal activities and traits |

## Not released

- **Reddit post text.** Reddit's Terms of Use do not allow redistribution of post text.
- **The other 93 drafted outreach messages.** They paraphrase real posts and were not reviewed for redaction.
- **The clinician's free-text comments** and the unredacted message text.
- **The pilot annotation sheet** (it holds post text). Its results are in `data/revision/triage_pilot_eval.json`.
- **The full run databases** (several GB, with post text). Rebuild them as described in the main README.

## Privacy

Usernames are replaced by a one-way salted hash when posts are ingested and are never stored raw. Released files
carry no post text, no usernames and no post identifiers.

## Public sources

- Reddit posts: Arctic Shift archive, https://arctic-shift.photon-reddit.com/
- ClinVar: https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/ (the 2026-05-15 release for the bulk files,
  NCBI E-utilities for the lookups made on 2026-07-10, and the archived monthly releases under `archive/` for the
  dated split)
