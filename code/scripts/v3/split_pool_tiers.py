#!/usr/bin/env python3
"""
split_pool_tiers.py  (v2 — off the derived historical-anchor DB)
================================================================
Split the derived cleaned DB into THREE per-tier assignment DBs (tiers 2/4/5),
EXACTLY 1,000 variants each, DISJOINT (no variant in two tiers).

SUPERSEDES the v1 splitter, which (a) ran off the master DB, (b) deduped
CONFLICTING to a (gene,transition) survivor, and (c) targeted a 42% conflicting
mix. All three are obsolete: keep-all-conflicting (Cong+Paru), and the derived DB
already encodes the date-bracketed transition.

DESIGN (locked 2026-06-07, docs/v3/b2_control_design.md §7.11):
  * Input pool = eval/v3/b2_master_historicalAnchor_cleaned_db.json (108,933).
  * CLEAN transitions = the 6 non-conflicting findings (2,007 variants total).
    Use ALL of them. Split EQUALLY across the 3 tiers, STRATIFIED by transition
    (each tier gets ~1/3 of every transition). 2007/3 = 669 clean per tier.
  * CONFLICTING (106,926 available) FILLS each tier up to exactly 1,000
    (= 1000 - clean_in_that_tier, ~331), STRATIFIED across the 3 conflicting
    transitions proportional to their pool sizes.
  * DISJOINT: every variant assigned to exactly one tier.
  * Per-gene cap within each draw for diversity. Deterministic, seed = 42.

WHY EQUAL (not concentrated in 2/4): identical transition + clean/conflicting mix
per tier makes the tiers directly comparable, so per-tier accuracy differences are
attributable to IDENTIFIER FORMAT (rsID vs gene+c./p. vs gene-only) — the point of
tiers — not to a confounded class mix. The 33% conflicting per tier falls out of
the arithmetic (not a chosen floor), so there is no arbitrary parameter to defend.

OUTPUT (each carries the FULL variant record incl. the date-bracketed `finding`
answer key — internal source-of-truth for generation + grading, NOT agent-facing):
  eval/v3/b2_tier2_assignment_db.json   (1,000 -> render rsID)
  eval/v3/b2_tier4_assignment_db.json   (1,000 -> render gene + c./p.)
  eval/v3/b2_tier5_assignment_db.json   (1,000 -> render gene only)

Run locally where the cleaned derived DB exists.
"""
from __future__ import annotations
import json
import pathlib
import random
from collections import Counter, defaultdict

POOL = "eval/v3/b2_master_historicalAnchor_cleaned_db.json"
OUT_DIR = pathlib.Path("eval/v3")
SEED = 42
TIER_ORDER = ["tier2", "tier4", "tier5"]
N_TIERS = len(TIER_ORDER)
TIER_SIZE = 1000
PER_GENE_CAP_FRAC = 0.10
CONF_TRANSITIONS = {"VUS -> CONFLICTING", "B+LB -> CONFLICTING", "P+LP -> CONFLICTING"}


def split_even(n, k):
    """Split n into k near-equal integer parts summing to n (remainder to first parts)."""
    base, rem = divmod(n, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def draw_with_gene_cap(candidates, n, rng):
    """Draw n from candidates, capping a single gene to ~PER_GENE_CAP_FRAC of n (>=1);
    relax if needed to fill n. Consumes drawn items from candidates (disjoint)."""
    if n <= 0:
        return []
    cap = max(1, int(n * PER_GENE_CAP_FRAC))
    rng.shuffle(candidates)
    drawn, gene_count, leftovers = [], Counter(), []
    for d in candidates:
        if len(drawn) >= n:
            leftovers.append(d)
        elif gene_count[d["gene"]] < cap:
            drawn.append(d)
            gene_count[d["gene"]] += 1
        else:
            leftovers.append(d)
    if len(drawn) < n:
        for d in leftovers[:]:
            if len(drawn) >= n:
                break
            drawn.append(d)
            leftovers.remove(d)
    candidates[:] = leftovers
    return drawn


def main():
    rng = random.Random(SEED)
    pool = json.loads(pathlib.Path(POOL).read_text())
    print(f"pool (cleaned derived DB): {len(pool):,}")

    by_trans = defaultdict(list)
    for d in pool:
        by_trans[d["finding"]].append(d)

    clean_trans = {t: v for t, v in by_trans.items() if t not in CONF_TRANSITIONS}
    conf_trans = {t: v for t, v in by_trans.items() if t in CONF_TRANSITIONS}
    n_clean = sum(len(v) for v in clean_trans.values())
    n_conf = sum(len(v) for v in conf_trans.values())
    print(f"  clean transitions: {n_clean:,} across {len(clean_trans)} types")
    print(f"  conflicting:       {n_conf:,} across {len(conf_trans)} types")

    assignments = {t: [] for t in TIER_ORDER}

    # ---- 1) CLEAN: split each transition equally across the 3 tiers (stratified) ----
    print("\nCLEAN allocation per tier (stratified by transition, equal 3-way split):")
    clean_per_tier = [0, 0, 0]
    for t in sorted(clean_trans, key=lambda k: -len(clean_trans[k])):
        cands = list(clean_trans[t])
        parts = split_even(len(cands), N_TIERS)
        for i, tier in enumerate(TIER_ORDER):
            drawn = draw_with_gene_cap(cands, parts[i], rng)
            for d in drawn:
                rec = dict(d); rec["tier"] = int(tier[-1]); rec["class"] = "clean"
                assignments[tier].append(rec)
            clean_per_tier[i] += len(drawn)
        print(f"  {t:24} pool {len(clean_trans[t]):>4} -> {parts}")
    print(f"  clean per tier: {clean_per_tier}  (sum {sum(clean_per_tier)} = all clean)")

    # ---- 2) CONFLICTING: fill each tier to EXACTLY 1000, stratified across the 3 ----
    print("\nCONFLICTING fill per tier (to reach exactly 1,000):")
    conf_cands = {t: list(v) for t, v in conf_trans.items()}
    conf_pool_total = sum(len(v) for v in conf_cands.values())
    for i, tier in enumerate(TIER_ORDER):
        need = TIER_SIZE - clean_per_tier[i]
        sizes = {t: len(conf_cands[t]) for t in conf_cands}
        alloc = {t: round(need * sizes[t] / conf_pool_total) for t in conf_cands}
        diff = need - sum(alloc.values())
        if diff:
            alloc[max(alloc, key=alloc.get)] += diff
        got = 0
        for t in conf_cands:
            drawn = draw_with_gene_cap(conf_cands[t], alloc[t], rng)
            for d in drawn:
                rec = dict(d); rec["tier"] = int(tier[-1]); rec["class"] = "conflicting"
                assignments[tier].append(rec)
            got += len(drawn)
        # safety top-up if any stratum ran short
        if clean_per_tier[i] + got < TIER_SIZE:
            short = TIER_SIZE - clean_per_tier[i] - got
            allrem = [d for t in conf_cands for d in conf_cands[t]]
            extra = draw_with_gene_cap(allrem, short, rng)
            taken = {id(d) for d in extra}
            for t in conf_cands:
                conf_cands[t][:] = [d for d in conf_cands[t] if id(d) not in taken]
            for d in extra:
                rec = dict(d); rec["tier"] = int(tier[-1]); rec["class"] = "conflicting"
                assignments[tier].append(rec)
            got += len(extra)
        print(f"  {tier}: clean {clean_per_tier[i]} + conf {got} = {clean_per_tier[i]+got}")

    # ---- write + verify ----
    print("\nwritten:")
    all_vids = []
    for tier in TIER_ORDER:
        recs = assignments[tier]
        OUT_DIR.joinpath(f"b2_{tier}_assignment_db.json").write_text(json.dumps(recs, indent=2))
        all_vids += [r["variation_id"] for r in recs]
        tc = Counter(r["finding"] for r in recs)
        cs = sum(1 for r in recs if r["class"] == "conflicting") / max(len(recs), 1)
        print(f"  b2_{tier}_assignment_db.json: {len(recs)} variants | "
              f"{len(set(r['gene'] for r in recs))} genes | {len(tc)} transitions | "
              f"{cs*100:.0f}% conflicting")

    print(f"\nEXACT-1000 check: " +
          ", ".join(f"{t}={len(assignments[t])}" for t in TIER_ORDER))
    print(f"DISJOINT check: total {len(all_vids):,}, unique {len(set(all_vids)):,} -> "
          f"{'OK' if len(all_vids)==len(set(all_vids)) else 'OVERLAP!!'}")

    print("\nper-tier transition breakdown (should match across tiers):")
    for tier in TIER_ORDER:
        tc = Counter(r["finding"] for r in assignments[tier])
        line = "  ".join(f"{a[:4]}>{b[:4]}:{n}"
                         for (a, b), n in
                         sorted(((t.split(" -> "), n) for t, n in tc.items()),
                                key=lambda x: -x[1]))
        print(f"  {tier}: {line}")


if __name__ == "__main__":
    main()
