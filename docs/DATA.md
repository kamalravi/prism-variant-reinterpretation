# Data

## Included in this repository

| File | What it is |
|------|-----------|
| `data/control_set_synthetic/` | The **full synthetic control set (6,940 posts)**: 4,500 B2 (tiers 2/4/5), 1,361 B1, 1,079 irrelevant, each with its embedded answer key |
| `data/control_graded_results.json` | Cached pipeline outputs + answer keys for the 4,500-post B2 control set |
| `data/controlset_answer_key.json` | Answer keys |
| `data/control_sample_posts.json` | 12-post sample used by the demo trace |
| `data/outreach_step4_clinician_ratings.csv` | **Headline artifact:** the clinician's six-dimension ratings and fit-to-send verdicts for the 30 held-out Step-4 messages (27 factual, 15 fit). Ratings only; message text is not released |
| `data/triage_b2_rate_by_community.csv` | Triage-label distribution: B2 rate per community (32 communities) |
| `data/triage_b2_rate_by_year.csv` | Triage-label distribution: B2 rate per year (2014–2026) |
| `data/branch2_funnel.csv` | Branch-2 resolution/outreach funnel |
| `data/subreddit_metadata.json` | The 32-community list with community-level counts |

The synthetic control posts are generated backward from real ClinVar variants; no real
user text is included.

## Not released

- **Reddit post text.** Reddit's Terms of Use do not allow redistribution of post text.
- **The 123 drafted outreach messages and the text of the 30 clinician-rated messages.** They
  paraphrase real posts. The clinician's ratings of the 30 messages are released
  (`data/outreach_step4_clinician_ratings.csv`).
- **The full run databases** (several GB). Rebuild them as described in the main README.

## Privacy

Usernames are replaced by a one-way salted hash when posts are ingested and are never stored
raw. Released tables carry no post text and no real post identifiers.

## Public sources

- Reddit posts: Arctic Shift archive, https://arctic-shift.photon-reddit.com/
- ClinVar: https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/ (we used the 2026-05-15 release for the bulk files, and NCBI E-utilities for the lookups made on 2026-07-10)
