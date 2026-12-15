#!/usr/bin/env python3
"""Builds the outreach evaluation sets from the real-data pool (reproducible, seeded).

Supports "Experiments and Results", Setting 2: Real data ("Steps 2-3: prompt development" and
"Step 4: outreach generator and clinician").

The 123 real outreach messages (branch-2 finding = changed) are split into:
  - DEV pool (~30): used for prompt development (Steps 2 and 3). Stratified so all four framing
    branches (by current ClinVar class) are covered.
  - HELD-OUT (~93): never used during prompt development; the Step 4 generalization source.

Then a clinician set (Step 4) is composed: all rare (non-conflicting) cases, a block of held-out
conflicting cases and a few dev cases. Each row is tagged dev/heldout so the clinician's held-out
agreement measures generalization. Control posts are not used (real data only).

Every output row carries the drafted message (from pipeline_outreach) and is ready for review.
Deterministic given the seed.

Usage: python scripts/v3/build_outreach_eval_sets.py [DB] [--dev N] [--clin N] [--seed S]
Writes eval/v3/outreach_split.csv (master, all 123 + split), outreach_dev_set.csv,
outreach_clinician_set.csv (review-ready)."""
import sys, sqlite3, csv, random, pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
def arg(flag, default):
    return type(default)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
pos = [a for a in sys.argv[1:] if not a.startswith("--") and sys.argv[sys.argv.index(a) - 1] not in ("--dev", "--clin", "--seed")]
DB = pos[0] if pos else "runs/RealDataArcticShift_e2e_step2.db"
DEV_N, CLIN_N, SEED = arg("--dev", 30), arg("--clin", 30), arg("--seed", 42)
random.seed(SEED)

BRANCH = {"CONFLICTING": "to_conflicting", "P+LP": "to_pathogenic",
          "B+LB": "to_benign", "VUS": "to_vus"}
RARE = {"to_pathogenic", "to_benign", "to_vus"}       # the non-conflicting framing branches

def flat(s):
    return " ".join((s or "").split())

con = sqlite3.connect(DB)
rows = con.execute("""
    SELECT b.post_id, b.gene_name, b.variant_hgvs, b.variant_rsid,
           b.historical_bucket, b.current_bucket, o.message, r.title, r.full_text
    FROM pipeline_branch2 b JOIN raw_posts r ON b.post_id=r.id
    LEFT JOIN pipeline_outreach o ON o.post_id=b.post_id
    WHERE r.source_set='real' AND b.historical_bucket IS NOT NULL AND b.current_bucket IS NOT NULL
      AND b.historical_bucket != b.current_bucket
    ORDER BY b.post_id""").fetchall()

# group by framing branch (current bucket)
by_branch = defaultdict(list)
for pid, gene, hgvs, rsid, hb, cb, msg, title, text in rows:
    rec = dict(post_id=pid, gene=gene or "", variant=(hgvs or rsid or ""),
               historical_bucket=hb, current_bucket=cb, transition=f"{hb}->{cb}",
               framing_branch=BRANCH.get(cb, cb), is_rare=int(BRANCH.get(cb) in RARE),
               post_title=flat(title), post_text=flat(text), message=flat(msg))
    by_branch[rec["framing_branch"]].append(rec)

# ── DEV split: cover every branch; rare branches contribute up to 2 (leaving the rest held-out) ──
dev_ids = set()
for br in RARE:
    items = by_branch.get(br, [])
    k = min(2, max(1, len(items) // 2))        # >=1, up to 2, always leave some held-out
    for r in random.sample(items, min(k, len(items))):
        dev_ids.add(r["post_id"])
conf = by_branch.get("to_conflicting", [])
conf_dev_k = max(0, DEV_N - len(dev_ids))
for r in random.sample(conf, min(conf_dev_k, len(conf))):
    dev_ids.add(r["post_id"])

for br_items in by_branch.values():
    for r in br_items:
        r["split"] = "dev" if r["post_id"] in dev_ids else "heldout"

allrecs = [r for items in by_branch.values() for r in items]
allrecs.sort(key=lambda r: r["post_id"])

# ── clinician set (Step 4): all rare + held-out conflicting + a few dev conflicting ──
rare_recs = [r for r in allrecs if r["is_rare"]]
held_conf = [r for r in allrecs if r["framing_branch"] == "to_conflicting" and r["split"] == "heldout"]
dev_conf = [r for r in allrecs if r["framing_branch"] == "to_conflicting" and r["split"] == "dev"]
need = max(0, CLIN_N - len(rare_recs))
n_dev = min(len(dev_conf), max(0, round(need * 0.2)))     # ~20% dev, rest held-out
n_held = need - n_dev
clin = rare_recs + random.sample(held_conf, min(n_held, len(held_conf))) \
                 + random.sample(dev_conf, min(n_dev, len(dev_conf)))
clin_ids = {r["post_id"] for r in clin}

# ── write ──
# MAP = internal source-of-truth mapping (carries split, for metrics to re-join by post_id);
# REVIEW = the human-facing view: the post + the message + ONE fit_to_send (1/0) + comments.
# No per-dimension columns and no reviewer column (each reviewer has a separate file);
# the split column is left out so the clinician stays blinded (metrics re-join it from the map).
MAP_COLS = ["post_id", "split", "framing_branch", "transition", "gene", "variant", "message"]
REVIEW_COLS = ["post_id", "post_title", "post_text", "transition", "gene", "variant", "message"]
def write(path, recs, review=False):
    hdr = (REVIEW_COLS + ["fit_to_send", "comments"]) if review else MAP_COLS
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr)
        for r in recs:
            if review:
                w.writerow([r["post_id"], r["post_title"], r["post_text"], r["transition"],
                            r["gene"], r["variant"], r["message"], "", ""])
            else:
                w.writerow([r["post_id"], r["split"], r["framing_branch"], r["transition"],
                            r["gene"], r["variant"], r["message"]])
    print(f"wrote {path} ({len(recs)} rows)")

# The master sampling and the held-out reference are written to eval/v3/; the dev set
# (messages regenerated at each prompt iteration) is written to eval/v3/outreach_step2/dev_v0.csv.
write("eval/v3/outreach_split.csv", allrecs, review=False)
write("eval/v3/outreach_heldout.csv", [r for r in allrecs if r["split"] == "heldout"], review=False)
write("eval/v3/outreach_step2/dev_v0.csv", [r for r in allrecs if r["split"] == "dev"], review=True)
# Clinician set: the sampling is fixed; its messages are regenerated from the frozen prompt
# before Step 4 (the messages written here come from the stored pipeline_outreach table).
write("eval/v3/outreach_clinician_set.csv", sorted(clin, key=lambda r: r["post_id"]), review=True)

# ── summary ──
def tally(recs):
    d = defaultdict(lambda: defaultdict(int))
    for r in recs:
        d[r["framing_branch"]][r["split"]] += 1
    return d
print(f"\nseed={SEED}  total={len(allrecs)}  dev={sum(1 for r in allrecs if r['split']=='dev')}"
      f"  heldout={sum(1 for r in allrecs if r['split']=='heldout')}")
print("\nby framing branch (dev / heldout):")
for br in ("to_conflicting", "to_pathogenic", "to_benign", "to_vus"):
    t = tally(allrecs)[br]
    print(f"  {br:16} dev {t['dev']:>3} | heldout {t['heldout']:>3}")
nmiss = sum(1 for r in allrecs if not r["message"])
print(f"\nclinician set: {len(clin)} (rare {len(rare_recs)} + held-conf {min(n_held,len(held_conf))} + dev-conf {min(n_dev,len(dev_conf))})")
if nmiss:
    print(f"WARNING: {nmiss}/{len(allrecs)} cases have no drafted message yet "
          f"(run the outreach stage first, then re-run this).")
