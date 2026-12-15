# PRISM: Surfacing Variant Reinterpretation Need in Online Health Communities

Code and data for **Reclassification Is All You Missed: Surfacing Variant Reinterpretation Need in Online Health
Communities at Population Scale**, AAAI-27 (AI for Social Impact track). Extended version:
[arXiv:2611.07054](https://arxiv.org/abs/2611.07054).

Kamalakkannan Ravi, Mengshu Nie, Annapurna Poduri, Cong Liu. Boston Children's Hospital and Harvard Medical School.

PRISM is an agentic language-model pipeline. It finds public posts that describe a genetic test result, compares
the variant's ClinVar classification at the time of testing with its current classification, and drafts a
non-advisory message that points the person to a genetic counselor. Messages are written to a file and never sent.

## Repository layout

```
code/src/agents/        pipeline agents: triage, Branch-2 (ClinVar resolution), outreach, archived-release lookup
code/src/control_set/   synthetic control-set construction
code/scripts/v3/        end-to-end runner and the analysis scripts behind every table and number in the paper
data/                   released data: synthetic control set, cached outputs, derived tables (see docs/DATA.md)
data/revision/          results of the analyses listed under "Reproducing the paper" (JSON summaries)
demo/                   offline demo
docs/                   code map and data notes
```

## Installation

```bash
bash setup.sh
source .venv/bin/activate
cp .env.example code/.env     # then fill in the keys
```

Python 3.10 or later. The keys in `.env` are `OPENAI_API_KEY` (the agents call OpenAI models), `NCBI_API_KEY`
(free, from an NCBI account, for ClinVar lookups) and `PRISM_AUTHOR_SALT` (any long random string, used to hash
usernames).

## Demo

```bash
python demo/run_demo.py
```

Runs offline in a few seconds with the Python standard library only. It replays the cached outputs on the synthetic
control set, reproduces the paper's control accuracy, and recomputes the clinician headline result (27/30 factually
grounded, 15/30 fit to send).

## Full run

Run from `code/`.

```bash
cd code

# 1. Collect the corpus (32 communities, full history) from the Arctic Shift archive.
python -m src.agents.scraper.phase3_arctic_shift --full

# 2. Triage, Branch-2 (ClinVar lookup) and outreach drafts.
python scripts/v3/run_full_e2e.py --db data/external/arctic_shift/collected.db \
    --stage all --b2-only --real
```

Both steps are resumable. Run databases are written under `code/runs/`. Results can differ slightly from the paper:
ClinVar changes over time and model outputs vary between runs.

## Reproducing the paper

Each row names the paper location, the script in `code/scripts/v3/` that computes it, and where the result is
released. Scripts write their outputs under `code/eval/v3/`; the released copies are in `data/`.

| Result | Paper location | Script | Released result |
|---|---|---|---|
| Community list and counts | The PRISM Corpus | `expand_subreddits.py`, `verify_subreddits.py`, `subreddit_metadata.py` | `data/subreddit_metadata.json` |
| Control-set accuracy, stage by stage | Experiments, Setting 1: Control set | `run_full_e2e.py`, `analyze_control_spike.py`, `gen_manuscript_tables.py` | `data/control_graded_results.json` |
| Triage rates by community and by year | Setting 2: Real data (Rare in aggregate; Concentrated in specialist communities; Growing over time) | `gen_manuscript_tables.py` | `data/triage_b2_rate_by_community.csv`, `data/triage_b2_rate_by_year.csv` |
| Precision on real posts (two-annotator pilot) | Setting 2: Precision on real posts | `triage_pilot_eval.py`, `gen_supplement_stats.py` | `data/revision/triage_pilot_eval.json` |
| Community-name ablation (content only) | Setting 2: Concentrated in specialist communities; Additional comparisons | `content_only_ablation.py`, `audit_triage_reasoning.py` | `data/revision/content_only_ablation.json` |
| Branch-2 funnel and the 123 candidates | Setting 2: Real pool | `analyze_branch2.py`, `gen_branch2_macros.py` | `data/branch2_funnel.csv` |
| Dated split (archived ClinVar releases) | Setting 2: Dated split | `dated_split_archive_check.py` (uses `code/src/agents/clinvar_archive.py`), `dated_split_submission_check.py` | `data/revision/dated_split_archive_check.json`, `data/revision/dated_split_submission_check.json` |
| Dated split method on synthetic posts (public demo) | Setting 2: Dated split | `dated_split_synthetic_demo.py` | `data/revision/dated_split_synthetic_demo.json` |
| Outreach prompt development | Setting 2: Steps 2-3 | `gen_outreach_iters.py`, `gen_step3_macros.py` | numbers in the paper and extended version |
| Clinician review of 30 held-out drafts | Setting 2: Step 4 | `gen_step4_macros.py` | `data/outreach_step4_clinician_ratings.csv`, `data/outreach_step4_messages_redacted.csv` |
| Off-the-shelf agents vs PRISM | Additional comparisons | `baseline_agents_run.py`, `baseline_agents_score.py` | `data/revision/baseline_agents_score.json` |
| Outreach baselines and LLM judge vs clinician | Additional comparisons | `outreach_judge_run.py`, `outreach_judge_score.py` | `data/revision/outreach_judge_score.json` |
| Keyword triage baseline | Extended version | `keyword_baseline.py` | `data/revision/keyword_baseline.json` |
| Prenatal screening (NIPT) posts | Extended version | `nipt_breakdown.py` | `data/revision/nipt_breakdown.json` |
| Monthly volume and incremental cost | Discussion: Path to deployment | `monthly_volume.py` | `data/revision/monthly_volume.json` |
| LaTeX macros for the numbers above | all sections | `gen_*_macros.py`, `gen_revision_macros.py` | |

The dated split reads ClinVar's archived monthly releases. Download the releases it needs with

```bash
cd code
python -m src.agents.clinvar_archive sync --releases 2017-03 2021-11     # any YYYY-MM list
python -m src.agents.clinvar_archive verify                              # re-checks each file's sha256
```

Files are stored under `data/external/clinvar_archive/` (override with `PRISM_CLINVAR_ARCHIVE`). The paper's
check used 59 monthly releases from 2017 to 2026 (about 11 GB). To see the method work end to end on public
data, `python scripts/v3/dated_split_synthetic_demo.py --releases 3 --per-release 20` runs the same lookup on
60 synthetic control posts using only releases already downloaded (about 30 seconds once the releases are local).

Some analyses read inputs that are not redistributed (the run database, which holds post text, and the pilot
annotation sheet). For those, the released JSON summary is the result of record, and the script documents exactly
how it was computed.

## Data and privacy

Reddit post text is not redistributed, in line with Reddit's Terms of Use. Usernames are replaced by a salted
one-way hash at ingestion and are never stored raw. Released files carry no post text, no usernames and no post
identifiers. The 30 clinician-rated messages are released with personal context replaced by placeholders such as
`[GENE]`, `[CONDITION]` and `[RELATIVE]`. Details are in `docs/DATA.md`.

## License

Code: MIT (`LICENSE`). Data in `data/`: CC BY 4.0 (`data/LICENSE`). ClinVar and the Reddit archive are public
sources with their own terms.

## Citation

```bibtex
@inproceedings{ravi2027prism,
  title     = {Reclassification Is All You Missed: Surfacing Variant Reinterpretation Need in Online Health Communities at Population Scale},
  author    = {Ravi, Kamalakkannan and Nie, Mengshu and Poduri, Annapurna and Liu, Cong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  note      = {Extended version: arXiv:2611.07054}
}
```

## Questions

Please open a GitHub issue. Contact details for the authors are in the paper.
