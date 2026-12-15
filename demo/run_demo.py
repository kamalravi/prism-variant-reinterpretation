#!/usr/bin/env python3
"""
PRISM offline demo.

Supports Setting 1: Control set and Setting 2: Real data, "Step 4: outreach generator and clinician".

Usage: python demo/run_demo.py

Default (offline, NO API key, NO network, < 5 s):
    python demo/run_demo.py
  Replays the pipeline's cached outputs on the synthetic control set (posts built
  backward from real ClinVar variants, each with a known answer key), checks them
  against the keys, and recomputes the clinician headline result from the released
  ratings. Reproduces the Setting 1: Control set accuracy.

Headline artifact: data/outreach_step4_clinician_ratings.csv -- the clinician's
ratings of the 30 held-out outreach messages (ratings only; the message text is not
released here), producing the paper's 27/30 factually grounded and 15/30 fit-to-send
result.
"""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_json(name):
    with open(DATA / name, encoding="utf-8") as fh:
        return json.load(fh)


def transition(g):
    return f"{g.get('historical_bucket')} -> {g.get('current_bucket')}"


def offline():
    graded = load_json("control_graded_results.json")
    sample = load_json("control_sample_posts.json")
    by_id = {g["post_id"]: g for g in graded}

    print("=" * 76)
    print("PRISM demo  (offline; synthetic control set; no API key, no network)")
    print("=" * 76)
    print(f"\nControl set: {len(graded)} synthetic B2 posts with known answer keys.")
    print("Every sample post below was triaged as reinterpretation-relevant (B2), then\n"
          "Branch-2 extracted its variant and resolved it against ClinVar.\n")

    for p in sample:
        g = by_id.get(p["post_id"])
        if not g:
            continue
        ok = "OK " if transition(g) == g.get("key_finding") else "XX "
        print(f"  [{ok}] r/{p.get('subreddit','?')}: {(p.get('title') or '').strip()[:60]}")
        print(f"        triage -> B2 | extract -> {g.get('gene_name')} "
              f"{g.get('variant_hgvs') or p.get('hgvs_c')}")
        print(f"        ClinVar -> {transition(g)}   (answer key: {g.get('key_finding')})")
        print()

    def resolved(g):
        h, c = g.get("historical_bucket"), g.get("current_bucket")
        return h not in (None, "", "None") and c not in (None, "", "None")

    n = len(graded)
    gene_ok = sum(1 for g in graded if g.get("gene_name") and g.get("key_gene")
                  and g["gene_name"].upper() == g["key_gene"].upper())
    res = [g for g in graded if resolved(g)]
    res_ok = sum(1 for g in res if transition(g) == g.get("key_finding"))
    print("-" * 76)
    print("Control-set accuracy (reproduces the paper's Setting-1 Branch-2):")
    print(f"  extraction: gene matches key         {gene_ok}/{n}  ({100*gene_ok/n:.1f}%)   [paper ~96.8%]")
    print(f"  resolution: transition matches key   {res_ok}/{len(res)}  ({100*res_ok/len(res):.1f}%)   [paper ~99.7%]")
    print(f"  correctly declined (gene-only etc.)  {n-len(res)}")
    print("-" * 76)

    # recompute the clinician headline result from the released ratings
    rated = list(csv.DictReader(open(DATA / "outreach_step4_clinician_ratings.csv")))
    fit = sum(1 for r in rated if str(r.get("fit_to_send", "")).strip() in ("1", "1.0"))
    fac = sum(1 for r in rated if str(r.get("factual", "")).strip() in ("1", "1.0"))
    print(f"\nClinician headline (Step 4, {len(rated)} held-out messages): "
          f"factually grounded {fac}/{len(rated)}, fit to send {fit}/{len(rated)}   [paper 27/30, 15/30]")
    print("\nDone. See README.md for the full run.")


if __name__ == "__main__":
    offline()
