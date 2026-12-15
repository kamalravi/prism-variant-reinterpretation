# Code map: pipeline stages and paper sections

| Stage | Code | Paper location |
|-------|------|----------------|
| Community selection (seed list and co-participation) | `code/scripts/v3/expand_subreddits.py`, `verify_subreddits.py`, `subreddit_metadata.py` | The PRISM Corpus |
| Corpus reconstruction (Arctic Shift archive) | `code/src/agents/scraper/` | The PRISM Corpus |
| Triage (B1 / B2 / irrelevant) | `code/src/agents/triage_agent.py` | Method: The Triage Agent |
| Branch-2 variant extraction | `code/src/agents/branch2_agent.py` | Method: The Branch-2 Agent |
| ClinVar classification at the test date vs now | `code/src/agents/clinvar_tool.py`, `code/scripts/v3/clinvar_lookup.py` | Method: The Branch-2 Agent |
| Archived-release lookup (ClinVar monthly releases) | `code/src/agents/clinvar_archive.py` | Setting 2: Dated split |
| Outreach message generation | `code/src/agents/outreach_agent.py`, `code/src/agents/outreach.py`, `code/src/agents/prompts/b2_outreach_frozen.txt` | Method: The Outreach Agent; Step 4 |
| End-to-end runner | `code/scripts/v3/run_full_e2e.py` | Experiments and Results |
| Synthetic control set | `code/scripts/v3/build_b2_master_db.py`, `split_pool_tiers.py`, `gen_tier245_posts.py`, `gen_tier7_posts.py`, `gen_b1_posts.py`, `gen_irrelevant_posts.py`; `code/src/control_set/` | Setting 1: Control set |
| Outreach evaluation sets and review summaries | `code/scripts/v3/build_outreach_eval_sets.py`, `gen_outreach_iters.py`, `gen_step3_macros.py`, `gen_step4_macros.py` | Setting 2: Steps 2-3 and Step 4 |
| Triage precision, community ablation, NIPT, keyword baseline | `code/scripts/v3/triage_pilot_eval.py`, `content_only_ablation.py`, `audit_triage_reasoning.py`, `nipt_breakdown.py`, `keyword_baseline.py` | Setting 2; Additional comparisons; extended version |
| Dated split | `code/scripts/v3/dated_split_archive_check.py`, `dated_split_submission_check.py`, `dated_split_synthetic_demo.py` | Setting 2: Dated split |
| Baseline comparisons | `code/scripts/v3/baseline_agents_run.py`, `baseline_agents_score.py`, `outreach_judge_run.py`, `outreach_judge_score.py` | Additional comparisons |
| Volume and cost | `code/scripts/v3/monthly_volume.py` | Discussion: Path to deployment |
| Tables, figures and LaTeX macros | `code/scripts/v3/gen_*.py`, `analyze_*.py` | Experiments and Results |

`code/src/agents/prompts/b2_outreach_frozen.txt` is the frozen outreach prompt (sha 5c2834780789) that generated
the drafts reviewed by the clinician in Step 4.

The README table "Reproducing the paper" maps each reported result to its script and released file.
