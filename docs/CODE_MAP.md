# Code map: pipeline stages and paper sections

| Stage | Code | Paper |
|-------|------|-------|
| Community selection (seed + co-participation) | `code/scripts/v3/expand_subreddits.py`, `verify_subreddits.py`, `subreddit_metadata.py` | The PRISM Corpus |
| Corpus reconstruction (Arctic Shift) | `code/src/agents/scraper/` | The PRISM Corpus |
| Triage (3-way: B1 / B2 / irrelevant) | `code/src/agents/triage_agent.py` | Method (Triage), Setting 1 |
| Branch-2 variant extraction | `code/src/agents/branch2_agent.py` | Method (Branch-2) |
| ClinVar historical-vs-current resolution | `code/src/agents/clinvar_tool.py`, `code/scripts/v3/clinvar_lookup.py` | Method (Branch-2) |
| Outreach message generation | `code/src/agents/outreach_agent.py` (+ `prompts/b2_outreach_frozen.txt`, the frozen Step-3/4 prompt) | Method (Outreach), Step 4 |
| Control-set construction | `code/scripts/v3/build_b2_master_db.py`, `split_pool_tiers.py`, `gen_tier245_posts.py`, `gen_tier7_posts.py`, `gen_b1_posts.py`, `gen_irrelevant_posts.py`; `code/src/control_set/` | Control-Set Construction, Setting 1 |
| Analysis + manuscript tables/macros | `code/scripts/v3/gen_*.py`, `analyze_*.py`, `gen_worked_examples.py` | Experiments, tables/figures |

`code/src/agents/prompts/b2_outreach_frozen.txt` is the frozen Step-3/4 outreach prompt
(sha 5c2834780789) that generated the reported Step-4 results.
