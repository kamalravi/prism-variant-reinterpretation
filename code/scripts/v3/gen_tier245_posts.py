#!/usr/bin/env python3
"""
gen_tier245_posts.py
====================
Generate synthetic TIER-2 / TIER-4 / TIER-5 B2 control posts, GROUNDED in real
reclassified variants from the per-tier assignment DBs.

Unlike tier 7 (no identifier, no finding), tiers 2/4/5 each embed a SPECIFIC
variant's identifier and carry that variant's date-bracketed answer key:
  * tier 2 -> the rsID                       (e.g. "rs80359507")
  * tier 4 -> gene + c. and/or p.            (e.g. "BRCA2 c.6100delinsTA (p.Arg2034Ter)")
  * tier 5 -> gene only                      (e.g. "a variant in BRCA2")

REUSES the tier-7 "spiking" machinery (see gen_tier7_posts.py / docs §9.1):
  cell-steering (WHO/REGISTER/SHAPE), two-stage near-dup filter (n-gram Jaccard +
  MiniLM cosine), opener-variety cap, load_dotenv(override=True), gpt-4o-mini
  temp 1.0 + json_object. SAME method, grounded inputs.

KEY RULES (docs/v3/b2_control_design.md §9.2, decisions 2026-06-07):
  * IDENTIFIER FIDELITY: the post names EXACTLY its tier's identifier and NOT a
    higher-resolution one. tier 5 names the gene but NOT the rsID/c./p.; tier 2
    names the rsID but NOT the gene+c.; tier 4 names gene+c./p. but NOT the rsID.
    A post-hoc leak check enforces this; violations are rejected & regenerated.
  * HISTORICAL CLASSIFICATION ONLY: the post may state what the patient was TOLD
    at test time (the historical bucket, e.g. "they said it was a VUS"), but must
    NEVER state the current/reclassified status (that is what PRISM discovers).
  * DATES (Type A / Type B, 50/50 balanced to power date-extraction evaluation):
      Type A: states the test date in prose (month+year or year, derived from the
              row's test_date), and created_utc is set LATER than that date — so
              the post tests that the agent uses the IN-PROSE date.
      Type B: states no date in prose; created_utc only (tests the fallback).

OUTPUT: eval/v3/tier{2,4,5}_synthetic.json — one file per tier, each post:
  post_id, created_utc, subreddit, title, full_text   (agent-facing)
  + answer key: tier, variation_id, gene, rsid, hgvs_c, hgvs_p, finding,
    historical_bucket, current_bucket, historical_date, current_date,
    test_date, date_type (A/B), stated_date_str.
(The agent-facing fields are what the eval harness feeds; the answer key is the
internal source-of-truth for grading, never shown to the agent.)

USAGE:
  export OPENAI_API_KEY=...   (or rely on .env via load_dotenv)
  python gen_tier245_posts.py --tier 2 --n 30      # pilot
  python gen_tier245_posts.py --tier 2 --n 1000    # full
  (repeat for --tier 4 and --tier 5; run in parallel processes if desired)

Run locally (needs OPENAI_API_KEY + the assignment DBs from split_pool_tiers.py).
"""
from __future__ import annotations
import argparse
import json
import pathlib
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime

# ---- config ----
ASSIGN = {2: "eval/v3/b2_tier2_assignment_db.json",
          4: "eval/v3/b2_tier4_assignment_db.json",
          5: "eval/v3/b2_tier5_assignment_db.json"}
REF_CSV = "controls/v3/source/b2_real_reference_set.csv"
TIERS   = "eval/v3/b2_post_tiers.json"
MODEL   = "gpt-4o-mini"
NGRAM_N = 3
JACCARD_MAX = 0.30
COSINE_MAX  = 0.82
TYPE_A_FRAC = 0.50                  # 50/50 Type A / Type B (balanced for measurement)
# created_utc window (epoch). Type A test date is set EARLIER than created_utc.
DATE_MIN = 1672531200             # 2023-01-01
DATE_MAX = 1780790400             # 2026-06-07 (present)  [was 1749254400 = 2025-06-07, mislabeled; corrected 2026-06-09]

BUCKET_PHRASE = {                  # how a patient would phrase the HISTORICAL call
    "VUS":  ["a variant of uncertain significance", "a VUS", "an uncertain result",
             "a variant they couldn't classify"],
    "P+LP": ["pathogenic", "likely pathogenic", "a pathogenic variant",
             "disease-causing"],
    "B+LB": ["benign", "likely benign", "probably harmless", "a benign variant"],
    # CONFLICTING is a CURRENT aggregate state; as a HISTORICAL told-value it is
    # rare, but if it occurs we phrase it neutrally.
    "CONFLICTING": ["a variant with conflicting interpretations",
                    "a result the labs disagreed on"],
}


# ====================================================================== style
def load_real_examples():
    """Real tier-2/4/5 posts for STYLE seeding (aggregate use; rotated as examples)."""
    import csv
    tiers = json.loads(pathlib.Path(TIERS).read_text())
    posts = tiers.get("posts", tiers) if isinstance(tiers, dict) else tiers
    keep = {"2_rsid", "4_gene_plus_variant", "5_gene_only"}
    ids = {p["post_id"] for p in posts if p.get("tier") in keep}
    rows = {r["post_id"]: r for r in csv.DictReader(open(REF_CSV))}
    out = []
    for pid in ids:
        r = rows.get(pid)
        if r:
            out.append({"subreddit": r.get("subreddit", ""),
                        "title": r.get("title", ""),
                        "full_text": r.get("full_text", "")})
    return out


# ====================================================================== dedup
def ngrams(text, n=NGRAM_N):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return set(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class Dedup:
    """Two-stage near-dup filter (same as tier 7): lexical n-gram Jaccard always,
    semantic MiniLM cosine if sentence-transformers available."""
    def __init__(self, reals):
        self.real_grams = [ngrams(r["full_text"]) for r in reals]
        self.kept_grams = []
        self._emb = None
        self._pending_vec = None
        self.cosine_max = COSINE_MAX           # mutable per-pass (relaxed in later passes)
        self.jaccard_max = JACCARD_MAX         # mutable per-pass (relaxed in later passes)
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            self._np = np
            self._emb = SentenceTransformer("all-MiniLM-L6-v2")
            self.real_vecs = self._emb.encode([r["full_text"] for r in reals],
                                              normalize_embeddings=True) if reals else []
            self.kept_vecs = []
            print("  dedup: lexical + semantic active")
        except Exception as e:
            print(f"  dedup: lexical only ({e})")

    def is_duplicate(self, text):
        g = ngrams(text)
        for rg in self.real_grams:
            if jaccard(g, rg) > self.jaccard_max:
                return "lexical_vs_real"
        for kg in self.kept_grams:
            if jaccard(g, kg) > self.jaccard_max:
                return "lexical_vs_kept"
        if self._emb is not None:
            v = self._emb.encode([text], normalize_embeddings=True)[0]
            if len(self.real_vecs) and float(self._np.max(self.real_vecs @ v)) > self.cosine_max:
                return "semantic_vs_real"
            if len(self.kept_vecs):
                kv = self._np.vstack(self.kept_vecs)
                if float(self._np.max(kv @ v)) > self.cosine_max:
                    return "semantic_vs_kept"
            self._pending_vec = v
        return None

    def accept(self, text):
        self.kept_grams.append(ngrams(text))
        if self._emb is not None:
            self.kept_vecs.append(self._pending_vec)


# ====================================================================== identifiers
def render_identifier(tier, row):
    """The exact identifier string the post must contain for its tier."""
    if tier == 2:
        return row["rsid"] if str(row["rsid"]).startswith("rs") else "rs" + str(row["rsid"])
    if tier == 4:
        c = row.get("hgvs_c") or ""
        p = row.get("hgvs_p") or ""
        # If c. is a repeat/bracket notation (e.g. "c.517GTC[1]") the model can't
        # reproduce it verbatim -> render gene + p. (a valid tier-4 form). Otherwise
        # render gene + c. (+ p. when available).
        if ("[" in c or "]" in c) and p:
            return f'{row["gene"]} {p}'
        s = f'{row["gene"]} {c}'
        if p:
            s += f' ({p})'
        return s
    if tier == 5:
        return row["gene"]
    raise ValueError(tier)


_GENE_CTX_RES = [
    re.compile(r"in the gene\s+([A-Z][A-Z0-9]{1,9})"),
    re.compile(r"in the\s+([A-Z][A-Z0-9]{1,9})\s+gene"),
    re.compile(r"associated with the gene\s+([A-Z][A-Z0-9]{1,9})"),
    re.compile(r"\bgene\s+([A-Z][A-Z0-9]{1,9})\b"),
    re.compile(r"\b([A-Z][A-Z0-9]{1,9})\s+gene\b"),
    re.compile(r"\bin\s+([A-Z][A-Z0-9]{2,9})\b"),
]
_GENE_CTX_STOP = {"THE","THIS","THAT","MY","A","AN","DNA","RNA","VUS","AND","REAL","LIFE",
    "JANUARY","FEBRUARY","MARCH","APRIL","MAY","JUNE","JULY","AUGUST","SEPTEMBER",
    "OCTOBER","NOVEMBER","DECEMBER"}

def gene_context_tokens(text):
    found = set()
    for rx in _GENE_CTX_RES:
        for m in rx.finditer(text):
            tok = m.group(1).upper()
            if tok not in _GENE_CTX_STOP:
                found.add(tok)
    return found


def leak_check(tier, text, row):
    """Identifier fidelity + gene-coherence (gene-coherence added 2026-06-08)."""
    t = text.lower()
    rsid = (str(row["rsid"]) if str(row["rsid"]).startswith("rs") else "rs" + str(row["rsid"])).lower()
    gene = row["gene"].lower()
    hgvs_c = (row.get("hgvs_c") or "").lower()
    hgvs_p = (row.get("hgvs_p") or "").lower()
    has_rsid = rsid in t
    has_gene = re.search(r"\b" + re.escape(gene) + r"\b", t) is not None
    has_c = bool(hgvs_c) and hgvs_c in t
    has_p = bool(hgvs_p) and hgvs_p.replace(" ", "") in t.replace(" ", "")
    # also catch ANY c./p. notation (not just this variant's) as a tier-2/5 leak
    any_c = re.search(r"\bc\.\d", t) is not None
    any_p = re.search(r"\bp\.[a-z]{3}\d", t) is not None
    any_rs = re.search(r"\brs\d{2,}", t) is not None

    ctx_genes = gene_context_tokens(text)
    gene_up = row["gene"].upper()
    if tier == 2:
        if not has_rsid:
            return "tier2_missing_rsid"
        if has_c or any_c or has_p or any_p:
            return "tier2_leaks_cp"
        if ctx_genes:                       # tier 2 = bare rsID; forbid ANY gene
            return "tier2_names_gene"
    elif tier == 4:
        # tier 4 = gene + (c. AND/OR p.). Real tier-4 posts give c., p., or both
        # (e.g. "LOX ... p.Arg337*" is p.-only). Require gene plus at least one of
        # this variant's c./p. strings; forbid rsID. (Most posts use c.; p.-only is
        # valid when c. is unrenderable, e.g. repeat notation c.NNN GTC[1].)
        if not has_gene or not (has_c or has_p):
            return "tier4_missing_gene_or_cp"
        if any_rs:
            return "tier4_leaks_rsid"
        if {g for g in ctx_genes if g != gene_up}:
            return "tier4_wrong_gene"
    elif tier == 5:
        if not has_gene:
            return "tier5_missing_gene"
        if any_rs or any_c or any_p:
            return "tier5_leaks_specific_id"
        if {g for g in ctx_genes if g != gene_up}:
            return "tier5_wrong_gene"
    return None


# ====================================================================== dates
CANCER_GENES = {"BRCA1","BRCA2","ATM","CHEK2","PALB2","TP53","PTEN","STK11","CDH1",
    "MLH1","MSH2","MSH6","PMS2","EPCAM","APC","MUTYH","BMPR1A","SMAD4","NF1","NF2",
    "RB1","VHL","RET","MEN1","BARD1","BRIP1","RAD51C","RAD51D","NBN","CDKN2A","CDK4",
    "BAP1","FH","FLCN","SDHB","SDHC","SDHD","MAX","TMEM127","POLE","POLD1","GREM1",
    "AXIN2","PTCH1","SUFU","DICER1","WT1","TSC1","TSC2","HOXB13","MITF","KIT","PDGFRA"}
GENERAL_SUBS = ["ClinicalGenetics", "genetics", "genomics", "RareDiseases"]
GARBAGE_RE = re.compile(r"to=python|sarengalion|```|response_format|<\||\"\}\s*$|"
                        r"\bassistant\b\s*[:<]|\{\s*\"(?:title|full_text|subreddit)\"", re.I)


def quality_reject(text, gene):
    """Return a reason if the post is garbage/truncated/disease-incoherent, else None."""
    t = text.strip()
    if GARBAGE_RE.search(t):
        return "garbage"
    # truncation: must end on terminal punctuation (or ellipsis / emoji)
    if t and t[-1] not in '.!?"\'’)]}…' and not t.endswith('...') and ord(t[-1]) < 0x2600:
        return "truncated"
    # disease coherence: a NON-cancer gene must not invoke breast/ovarian cancer/BRCA
    if gene not in CANCER_GENES and re.search(r"\bBRCA\b|breast cancer|ovarian cancer", t, re.I):
        return "disease_incoherent"
    return None


# ====================================================================== dates
def make_date(row, rng):
    """Decide Type A/B and produce (created_utc, date_type, stated_date_str).
    Type A: prose states test-date (month+year or year from row.test_date);
            created_utc set strictly LATER (at least ~1mo after, up to present).
            For very recent test dates with little room before present, created_utc
            is placed in the remaining window (>= test+1 day, capped sensibly).
    Type B: no prose date; created_utc only."""
    test_dt = datetime.strptime(row["test_date"], "%Y-%m-%d")
    test_epoch = int(test_dt.timestamp())
    DAY = 86400

    def _created_tight():
        # post date = test_date + 1..29 days (always AFTER test, LESS THAN 1 month).
        # created_utc is the fallback ClinVar history anchor for Type B, so it must
        # stay close to test_date. Never exceeds PRESENT. (revamped 2026-06-09)
        created = test_epoch + rng.randint(1, 29) * DAY
        if created > DATE_MAX:
            created = min(DATE_MAX, test_epoch + DAY)
        return created

    if rng.random() < TYPE_A_FRAC:
        created = _created_tight()
        if rng.random() < 0.6:
            stated = test_dt.strftime("%B %Y")
        else:
            stated = test_dt.strftime("%Y")
        return created, "A", stated
    else:
        # Type B: no date in prose; created_utc still tight to test_date (the agent
        # falls back to created_utc as the ClinVar anchor).
        return _created_tight(), "B", None


# ====================================================================== generate
WHO = ["myself", "my young child", "my teenage child", "my parent", "my sibling",
       "my partner", "myself (in my 20s)", "myself (in my 60s)"]
REGISTER = [
    "anxious and seeking reassurance",
    "frustrated and a bit angry at the healthcare system",
    "calm and clinical, just wanting facts",
    "terse — a short blunt post with one specific question",
    "overwhelmed, rambling, oversharing unrelated detail",
    "hopeful but confused",
    "exhausted after a long diagnostic odyssey",
    "matter-of-fact, mildly curious",
]
SHAPE = [
    "asks ONE specific concrete question",
    "tells a chronological story of how testing came about",
    "vents with little structure",
    "lists what they were told in a disorganised way",
    "is short (under 80 words)",
    "is longer and detailed (over 180 words)",
]
SUBS = ["ClinicalGenetics", "genetics", "genomics", "RareDiseases"]
# NOTE: r/BRCA deliberately excluded — it is breast/ovarian-cancer specific, but the
# variant pool spans all genes, so random r/BRCA assignment produced implausible
# gene/sub pairs (e.g. a retina gene in r/BRCA). The 4 subs above are general and
# accept any gene. A future gene-aware version could route known cancer genes to
# cancer-specific subs; see docs §9.2 limitations / TODO.


def build_prompt(tier, identifier, told_phrase, stated_date, examples, cell):
    # style examples: show TEXT only, NOT their subreddit (the real set skews to
    # r/BRCA/cancer; surfacing that injected breast-cancer framing into unrelated
    # genes — the root cause of the v1 incoherence). Title+body only.
    ex_block = "\n\n".join(
        f"[example {i+1}]\nTitle: {e['title']}\n{e['full_text'][:350]}"
        for i, e in enumerate(examples)
    )
    tier_rule = {
        2: f'The post MUST mention the variant by its rsID: "{identifier}". You MAY '
           f'name the gene too if it reads naturally, but do NOT write any c. or p. '
           f'notation (no "c.123A>G", no "p.Arg34Ter").',
        4: f'The post MUST mention the variant as gene + coding/protein change: '
           f'"{identifier}". Do NOT mention any rsID (rs number).',
        5: f'The post MUST mention ONLY the gene name: "{identifier}". Do NOT give '
           f'any rsID, c. notation, or p. notation — the person only knows the gene.',
    }[tier]

    date_line = (f'- The person mentions WHEN they were tested. You MUST write the '
                 f'date EXACTLY as "{stated_date}" (verbatim, those exact words). Do '
                 f'NOT paraphrase it as "last December", "a few years ago", "earlier '
                 f'this year", or any relative form — use the literal "{stated_date}".'
                 if stated_date else
                 '- Do NOT mention any specific date or year of testing.')

    told_line = (f'- The person says what they were originally TOLD about the result: '
                 f'{told_phrase}. Do NOT state any newer/updated/changed '
                 f'classification — they only know the original result.'
                 if told_phrase else
                 '- The person does not clearly state how the variant was classified.')

    return f"""You are generating ONE realistic Reddit post for a research control set.

The post is from a person who had genetic testing and is asking about a specific
variant they found in their results.

{tier_rule}

{date_line}
{told_line}

CRITICAL — DISEASE COHERENCE: You are told ONLY the gene/variant, NOT any disease.
Do NOT invent or name a specific disease, cancer, or condition. In particular do NOT
mention breast cancer, ovarian cancer, "BRCA", or any named syndrome unless it is the
literal gene given to you. The person may say they had testing "for health issues" or
"family history" in GENERAL terms, but must NOT claim a specific diagnosis the gene
isn't given for. Keep it vague about the underlying condition.

WRITE THIS SPECIFIC POST (do not drift to a generic version):
- the post is about: {cell['who']}
- emotional register: {cell['register']}
- post shape: {cell['shape']}

STYLE: real patient voice — informal, sometimes messy punctuation, occasional
typos, abrupt starts. NOT polished. Finish your last sentence (do not cut off
mid-thought). Avoid the cliché ending "has anyone else been in a similar situation,
any advice appreciated". Do NOT start with "So," / "Hey everyone" / "Hi all" — vary
the opening.

Real examples for STYLE ONLY — do NOT copy wording, situations, or details:

{ex_block}

Return ONLY a JSON object (no markdown, no code fences):
{{"title": "<short title>", "full_text": "<complete post body>"}}"""


def call_gptmini(prompt):
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not found (env + .env via load_dotenv)")
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": "You output only valid JSON objects."},
                  {"role": "user", "content": prompt}],
        temperature=1.0, max_tokens=750,
        response_format={"type": "json_object"},
    )
    txt = resp.choices[0].message.content.strip()
    txt = re.sub(r"^```(json)?|```$", "", txt, flags=re.M).strip()
    return json.loads(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, required=True, choices=[2, 4, 5])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tier = args.tier

    rows = json.loads(pathlib.Path(ASSIGN[tier]).read_text())
    rng.shuffle(rows)   # interleave transitions so consecutive posts vary (lowers
                        # semantic_vs_kept clustering vs the DB's transition-blocked order)
    print(f"tier {tier}: {len(rows):,} assigned variants; generating {args.n}")
    reals = load_real_examples()
    print(f"loaded {len(reals)} real tier-2/4/5 style examples")
    dedup = Dedup(reals)

    out_path = pathlib.Path(f"eval/v3/tier{tier}_synthetic.json")
    accepted, rejected = [], Counter()
    used_ids = set()
    opener_counts = Counter()
    MAX_RETRY = 6                      # per-variant attempts within a pass
    MAX_PASSES = 6                     # passes over the remaining worklist

    target = min(args.n, len(rows))
    worklist = list(rows[:target])     # variants still needing a post
    done_vids = set()

    for pass_no in range(1, MAX_PASSES + 1):
        if not worklist:
            break
        # relax dedup as passes go on so stubborn (legitimately-similar) variants
        # can eventually pass; opener cap also relaxes. Pass 1 = strict.
        cos = COSINE_MAX + 0.03 * (pass_no - 1)        # 0.82 -> up to ~0.97
        jac = JACCARD_MAX + 0.05 * (pass_no - 1)       # 0.30 -> up to ~0.55
        opener_cap = 0.20 + 0.10 * (pass_no - 1)       # 0.20 -> looser
        dedup.cosine_max = cos                         # Dedup reads these if present
        dedup.jaccard_max = jac
        print(f"\n--- pass {pass_no}: {len(worklist)} variants to fill "
              f"(cosine_max={cos:.2f}, jaccard_max={jac:.2f}, opener_cap={opener_cap:.2f}) ---", flush=True)
        still = []
        for row in worklist:
            identifier = render_identifier(tier, row)
            told_opts = BUCKET_PHRASE.get(row["historical_bucket"], [])
            told_phrase = rng.choice(told_opts) if told_opts else None
            created, date_type, stated = make_date(row, rng)
            got = False
            for _retry in range(MAX_RETRY):
                cell = {"who": rng.choice(WHO), "register": rng.choice(REGISTER),
                        "shape": rng.choice(SHAPE)}
                examples = rng.sample(reals, min(3, len(reals))) if reals else []
                try:
                    post = call_gptmini(build_prompt(tier, identifier, told_phrase, stated, examples, cell))
                except Exception as e:
                    rejected["gen_error"] += 1
                    if rejected["gen_error"] <= 3:
                        print(f"  GEN_ERROR: {type(e).__name__}: {e}", flush=True)
                    time.sleep(1)
                    continue
                text = post.get("full_text", "")
                if not text or len(text.split()) < 25:
                    rejected["too_short"] += 1
                    continue
                leak = leak_check(tier, f'{post.get("title","")} {text}', row)
                if leak:
                    rejected[leak] += 1
                    continue
                qr = quality_reject(f'{post.get("title","")} {text}', row["gene"])
                if qr:
                    rejected[qr] += 1
                    continue
                # Type-A: the literal stated date must appear verbatim in the text
                if stated is not None and stated not in f'{post.get("title","")} {text}':
                    rejected["typeA_date_missing"] += 1
                    continue
                if dedup.is_duplicate(text):
                    rejected["dup"] += 1
                    continue
                opener = (text.strip().split() or [""])[0].strip(".,!?").lower()
                if len(accepted) >= 7 and opener_counts[opener] / max(len(accepted),1) >= opener_cap:
                    rejected["opener_overused"] += 1
                    continue
                # accept
                dedup.accept(text)
                opener_counts[opener] += 1
                sub = rng.choice(GENERAL_SUBS)     # metadata only, post-hoc (kept out of prompt)
                while True:
                    pid = "1" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(6))
                    if pid not in used_ids:
                        used_ids.add(pid)
                        break
                accepted.append({
                    # ----- agent-facing -----
                    "post_id": pid,
                    "created_utc": created,
                    "subreddit": sub,
                    "title": post.get("title", ""),
                    "full_text": text,
                    # ----- answer key (internal; never shown to agent) -----
                    "tier": tier,
                    "variation_id": row["variation_id"],
                    "gene": row["gene"],
                    "rsid": row["rsid"],
                    "hgvs_c": row.get("hgvs_c"),
                    "hgvs_p": row.get("hgvs_p"),
                    "finding": row["finding"],
                    "historical_bucket": row["historical_bucket"],
                    "current_bucket": row["current_bucket"],
                    "historical_date": row.get("historical_date"),
                    "current_date": row.get("current_date"),
                    "test_date": row["test_date"],
                    "date_type": date_type,
                    "stated_date_str": stated,
                    "told_phrase": told_phrase,
                })
                got = True
                done_vids.add(row["variation_id"])
                print(f"  [{len(accepted):>4}/{target}] ok (var {row['variation_id']}, "
                      f"pass {pass_no} retry {_retry+1}, type {date_type})", flush=True)
                break
            if not got:
                still.append(row)          # carry into the next (relaxed) pass
        worklist = still
        if len(accepted) >= target:
            break

    skipped = [r["variation_id"] for r in worklist]
    out_path.write_text(json.dumps(accepted, indent=2))
    print(f"\naccepted {len(accepted)}/{target}")
    distinct = len({a["variation_id"] for a in accepted})
    print(f"  distinct variants: {distinct}  (must equal accepted -> "
          f"{'OK' if distinct==len(accepted) else 'DUPLICATE VARIANTS!!'})")
    if skipped:
        print(f"  *** STILL SHORT by {len(skipped)} after {MAX_PASSES} passes: "
              f"{skipped[:10]}{'...' if len(skipped)>10 else ''}")
        print(f"      -> re-run (these carry forward) or raise MAX_PASSES/COSINE_MAX. ***")
    print("rejections:", dict(rejected))
    ta = sum(1 for a in accepted if a["date_type"] == "A")
    print(f"Type A: {ta}  Type B: {len(accepted)-ta}")
    print("transition mix:", dict(Counter(a["finding"] for a in accepted)))
    print(f"written {out_path}")
    if accepted:
        s = accepted[0]
        print(f"\n--- sample (tier {tier}, type {s['date_type']}) ---")
        print(f"r/{s['subreddit']} | {s['title']}\n{s['full_text'][:300]}")


if __name__ == "__main__":
    main()
