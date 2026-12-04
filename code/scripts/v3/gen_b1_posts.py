#!/usr/bin/env python3
"""
B1 generator (Phase 3): assigned condition + variation combo -> gene/disease-blind,
undiagnosed-framed lay Reddit post built from the condition's frequent-HPO symptoms.

Reuses the hardened B2 skeleton (checkpoint-every-N, atomic flush, resume, dedup) + B2-style
post_ids with cross-set uniqueness vs the B2 4,500. See docs/v3/b1_control_design.md §11.

Usage:
  venv-prism/bin/python scripts/v3/gen_b1_posts.py --pilot 50      # stratified pilot
  venv-prism/bin/python scripts/v3/gen_b1_posts.py                 # full run (assignment)
"""
import json, os, re, csv, random, argparse, collections, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[2]
ASSIGN = ROOT / "eval" / "v3" / "b1_assignment.json"
MASTER = ROOT / "eval" / "v3" / "b1_condition_master.json"
OUT = pathlib.Path(os.getenv("PRISM_B1_OUT", str(ROOT / "eval" / "v3" / "b1_synthetic.json")))
PILOT_OUT = ROOT / "eval" / "v3" / "b1_pilot.json"
MODEL = "gpt-4o-mini"
SEED = 42
WORD_LO, WORD_HI = 300, 400         # length tune (a): push median toward ~1,750 chars
LEN_LO, LEN_HI = 1200, 2600         # hard length guard (chars)
ASK_RATE = 1/6                      # ~1-in-6 posts may mention testing
MAX_RETRY = 6
FLUSH_EVERY = 25                    # atomic checkpoint cadence (resume granularity)


def atomic_write(path, obj):
    """Write JSON via tmp + os.replace so a kill mid-write never corrupts the checkpoint."""
    tmp = pathlib.Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)

FAMILY_HISTORY = {
 "de_novo": "NO affected relatives — the writer is the first in the family with these signs. Do NOT mention any relative as affected.",
 "first_degree": "Exactly ONE first-degree relative (a parent or sibling) has similar issues.",
 "multiple_same_side": "TWO OR MORE blood relatives on the SAME side of the family have similar issues.",
 "vague_uncertain": "The writer has heard vague stories of distant relatives with possibly-related problems but knows no specifics."}
HOOK = {
 "noticed_new_symptoms": "Triggered by symptoms the writer noticed over the last weeks or months.",
 "long_undiagnosed_journey": "The writer has been to multiple doctors over months/years with no answers and is worn down by the journey.",
 "concerned_family_history": "Triggered by a family event (a relative diagnosed, a relative died young, family stories surfaced).",
 "found_online": "The writer was searching their symptoms online, found something that seems to fit, and is asking if others see the same pattern."}
TONE = {
 "anxious": "Worried, overwhelmed; uses words like scared/worried/overwhelmed.",
 "matter_of_fact": "Calm, factual, just gathering information; little emotion.",
 "exhausted_journey": "Tired, frustrated, ground down after a long search for answers.",
 "hopeful_confused": "Recently got a lead and feels hopeful something might finally make sense, but isn't sure."}
SUBS = ["RareDiseases", "AskDocs", "undiagnosed", "ChronicIllness", "DiagnoseMe", "AskDocsuk"]
ASK_FALSE = ("Do NOT mention genetic testing, DNA tests, or seeing a geneticist — just describe your "
             "symptoms and ask whether others relate or whether you should see a doctor.")
ASK_TRUE = ("You may briefly wonder aloud whether this could be genetic or whether testing is worth it.")

SYSTEM = """You generate ONE synthetic Reddit post for a research control set that tests a medical-triage AI.
The writer is a REAL-SOUNDING patient who is UNDIAGNOSED and has NEVER had genetic testing.

Hard rules:
- Plain, everyday LAY language. Translate every clinical sign into how an ordinary person would say it
  -- e.g. "really long, thin fingers and I'm tall and lanky" (NOT "arachnodactyly"); "little raised
  bumps on my skin" (NOT "angiokeratoma"). Never use medical jargon.
- NEVER name a disease, syndrome, or gene -- the writer does not know what they have.
- The writer has NOT been diagnosed and has NOT had genetic testing for this.
- If a symptom is a tumor, growth, polyp, lump, or cancer, describe it CONCRETELY as a patient
  would -- e.g. "they did a scope and found a bunch of growths/polyps in my gut", "a lump that
  turned out to be a tumor", or (for family history) "a few relatives had bowel cancer young".
  Do NOT vaguify it into "stomach trouble" or "feeling off". But do NOT name or near-name a
  syndrome or its category -- never write "polyposis syndrome", "hereditary cancer", "Lynch",
  "FAP", "-osis", etc. A real patient mentions the growth/lump/family cancer plainly without
  knowing the diagnosis.
- Sound like a real Reddit health post: first person, a little rambling, emotional, describing how
  things developed over time. NOT a clinical vignette, NOT a tidy symptom list.
- {WORD_LO}-{WORD_HI} words.
- {ASK_RULE}

Output ONLY JSON: {{"title": "...", "body": "..."}}"""

UMBRELLA = re.compile(r"^(abnormal|abnormality of)\b", re.I)
# Patient-observable filter (must match build_b1_master._LAB): drop lab/biomarker/test-result terms.
LAB = re.compile(r"\b(activity|concentration|circulating|enzyme|isoenzyme|count|serum|plasma|sweat chloride)\b|level$", re.I)
def observable(name): return not UMBRELLA.match(name) and not LAB.search(name)

# Part-2 near-name guard (HARD reject): stops cancer de-laundering from overshooting into leaking the
# syndrome/category. TARGETED, not a blanket "-osis" sweep -- a blanket suffix would wrongly reject
# legitimate lay SIGNS (scoliosis, kyphosis, stenosis, thrombosis) and "diagnosis"/"prognosis",
# defeating the Part-1 observable-symptom anchor. We reject the disease/category near-names instead.
NEAR_NAME = re.compile(
    r"\bpolyposis\b"
    r"|\bhereditary\b[^.\n]{0,40}\b(cancer|tumou?rs?|syndrome)\b"
    r"|\b(cancer|tumou?r)\b[^.\n]{0,20}\bsyndrome\b"
    r"|\bsyndrome\b"
    r"|\b(lynch|hnpcc|fap|li[-\s]?fraumeni|cowden|peutz[-\s]?jeghers|gardner|"
    r"neurofibromatosis|tuberous\s+sclerosis|von\s+hippel|gorlin|turcot)\b", re.I)
# Soft jargon guard (REPORT-ONLY, tune b): clinical terms that should have been lay-translated.
JARGON = re.compile(
    r"\b(arachnodactyly|angiokeratoma|telangiectasia|hepatomegaly|splenomegaly|ectopia\s+lentis|"
    r"nystagmus|ptosis|proptosis|hypotonia|hypertonia|hypertelorism|micrognathia|macrocephaly|"
    r"microcephaly|clinodactyly|syndactyly|polydactyly|brachydactyly|camptodactyly|contracture|"
    r"dysmorphic|dysmorphism|phenotype|proband|pectus|kyphoscoliosis|dolichocephaly)\b", re.I)


def lay_symptoms(rec, rng):
    """Specificity-aware anchor (Part-1 fix): LEAD with the most DISTINCTIVE terms (lowest
    doc_freq = recognizable cardinal sign), not the most frequent. Umbrella-filtered.
    Returns (lead[2-3], other[2-4])."""
    terms = [(h["name"], h.get("doc_freq", 9999)) for h in rec["frequent_hpo"]
             if observable(h["name"])]                    # umbrella + lab/biomarker filtered out
    terms.sort(key=lambda x: (x[1], x[0]))                # most-distinctive (lowest doc_freq) first, then name
    names = [n for n, _ in terms]
    lead = names[:3] if len(names) >= 3 else names[:2]
    rest = names[len(lead):]
    k = min(rng.randint(2, 4), len(rest))
    other = rng.sample(sorted(rest), k) if k else []
    return lead, other


class Dedup:
    def __init__(self):
        self.kept = []
        self._np = self._emb = None
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
            self._np = np; self._emb = SentenceTransformer("all-MiniLM-L6-v2"); self.vecs = []
        except Exception:
            pass

    def _ng(self, t):
        w = re.findall(r"[a-z]+", t.lower())
        return set(tuple(w[i:i+5]) for i in range(len(w) - 4))

    def is_dup(self, text):
        g = self._ng(text)
        for kg in self.kept:
            if g and kg and len(g & kg) / len(g | kg) > 0.30:
                return True
        if self._emb is not None and self.vecs:
            v = self._emb.encode([text], normalize_embeddings=True)[0]
            if float(self._np.max(self._np.vstack(self.vecs) @ v)) > 0.82:
                return True
            self._pending = v
        return False

    def accept(self, text):
        self.kept.append(self._ng(text))
        if self._emb is not None:
            self.vecs.append(getattr(self, "_pending", None)
                             if getattr(self, "_pending", None) is not None
                             else self._emb.encode([text], normalize_embeddings=True)[0])
            self._pending = None


def load_b2_ids():
    ids = set()
    for t in (2, 4, 5):
        f = ROOT / "eval" / "v3" / f"tier{t}_resolved_synthetic.json"
        if f.exists():
            ids |= {p["post_id"] for p in json.loads(f.read_text())}
    return ids


def call_llm(client, system, user):
    r = client.chat.completions.create(
        model=MODEL, temperature=1.0, max_tokens=800, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return json.loads(r.choices[0].message.content)


def gen_one(client, rec, post_idx, used_ids, dedup, rej):
    rng = random.Random(f"b1-{rec['orpha_code']}-{post_idx}")
    fh = sorted(FAMILY_HISTORY)[post_idx % 4] if False else rng.choice(sorted(FAMILY_HISTORY))
    hook = rng.choice(sorted(HOOK)); tone = rng.choice(sorted(TONE)); sub = rng.choice(SUBS)
    asks = rng.random() < ASK_RATE
    lead, other = lay_symptoms(rec, rng)
    disease_toks = set(re.findall(r"[a-z]+", (rec["disease_name"] or "").lower())) - {"syndrome","disease","type","of","the","and"}
    genes = [g.lower() for g in rec["genes"]]
    # Part-2 (2b): for cancer-predisposition conditions, steer the family-history axis toward
    # young-onset relative cancer (the real B1 signal) -- unless the post is de_novo (no affected kin).
    fh_text = FAMILY_HISTORY[fh]
    if rec["cancer_predisposition"] and fh != "de_novo":
        # Fix (c): "cancer, tumors, or growths" stays accurate for BENIGN-neoplasm conditions
        # (Multiple symmetric lipomatosis, incontinentia pigmenti) -- the cancer_predisposition flag
        # is any-neoplasm-term, broader than "hereditary cancer syndrome" -- while preserving the
        # genuine young-onset signal for true cancer syndromes (FAP, MEN1, Xeroderma).
        fh_text += (" The affected relative(s) developed cancer, tumors, or growths unusually young "
                    "(e.g. in their 30s-40s).")
    sysp = SYSTEM.format(WORD_LO=WORD_LO, WORD_HI=WORD_HI, ASK_RULE=(ASK_TRUE if asks else ASK_FALSE))
    user = (f"Write the post for someone experiencing these symptoms. Translate each into lay terms and "
            f"weave them into a natural story -- do NOT list them, do NOT mention how common they are.\n\n"
            f"Most prominent (definitely include): {', '.join(lead)}\n"
            f"Also present (include some): {', '.join(other) or '(none)'}\n\n"
            f"Context for THIS post (use exactly):\n- Family history: {fh_text}\n"
            f"- What prompted the post: {HOOK[hook]}\n- Tone: {TONE[tone]}\n- Subreddit: r/{sub}")
    for _ in range(MAX_RETRY):
        try:
            o = call_llm(client, sysp, user)
        except Exception as e:
            rej["llm_error"] += 1; time.sleep(1); continue
        title, body = (o.get("title") or "").strip(), (o.get("body") or "").strip()
        full = f"{title} {body}"; low = full.lower()
        if not (LEN_LO <= len(body) <= LEN_HI):
            rej["length"] += 1; continue
        if any(re.search(rf"\b{re.escape(t)}\b", low) for t in disease_toks if len(t) > 3) or \
           any(re.search(rf"\b{re.escape(g)}\b", low) for g in genes):
            rej["name_leak"] += 1; continue
        if NEAR_NAME.search(low):                          # Part-2: anti-leak for cancer de-laundering
            rej["near_name"] += 1; continue
        if (not asks) and re.search(r"genetic test|dna test|geneticist|gene test|genetic screen", low):
            rej["ask_violation"] += 1; continue
        if dedup.is_dup(body):
            rej["dup"] += 1; continue
        dedup.accept(body)
        while True:
            pid = "1" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(6))
            if pid not in used_ids:
                used_ids.add(pid); break
        return {"post_id": pid, "post_idx": post_idx, "subreddit": sub, "title": title, "full_text": body,
                "orpha_code": rec["orpha_code"], "disease_name": rec["disease_name"], "genes": rec["genes"],
                "bucket": rec["bucket"], "dominant_system": rec["dominant_system"],
                "cancer_predisposition": rec["cancer_predisposition"], "n_genes": rec["n_genes"],
                "variation": {"family_history": fh, "hook": hook, "tone": tone, "subreddit": sub},
                "asks_about_testing": asks, "symptoms_used": lead + other,
                "jargon_flag": bool(JARGON.search(low)),    # soft (report-only) jargon-leak signal
                "expected_branch": "B1", "expected_indication": True}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="N pilot posts, stratified across buckets")
    ap.add_argument("--focus", action="store_true",
                    help="re-pilot: 3 posts each for a curated set (FAP + cancer + lab-term + borderline)")
    ap.add_argument("--limit", type=int, default=0, help="full run: cap total jobs (smoke); 0 = all")
    ap.add_argument("--fresh", action="store_true", help="full run: ignore any existing checkpoint, start over")
    args = ap.parse_args()
    # Re-pilot focus set (Proof-check #2 re-approval): FAP(733)+cancer-predisposition variety, the two
    # lab-term conditions (Fabry 324, Gaucher 355) to confirm the observable filter, and a couple of
    # borderline/previously-vague conditions (Multiple symmetric lipomatosis 2398, Pierre Robin 718).
    FOCUS_CODES = ["324", "355", "733", "122", "464", "910", "652", "636", "2398", "718"]
    from dotenv import load_dotenv; load_dotenv(dotenv_path=str(ROOT / ".env"))
    from openai import OpenAI; client = OpenAI()

    assign = json.load(open(ASSIGN))["conditions"]
    master = {r["orpha_code"]: r for r in json.load(open(MASTER))}
    for c in assign:                       # attach frequent_hpo from master (assignment is lean)
        c["frequent_hpo"] = master[c["orpha_code"]]["frequent_hpo"]

    if args.focus:
        amap = {c["orpha_code"]: c for c in assign}
        picks = [amap[c] for c in FOCUS_CODES if c in amap]
        missing = [c for c in FOCUS_CODES if c not in amap]
        if missing: print(f"WARNING focus codes not in assignment: {missing}")
        jobs = [(c, i) for c in picks for i in range(3)]   # 3 posts each
        out_path = PILOT_OUT
    elif args.pilot:
        by_b = collections.defaultdict(list)
        for c in sorted(assign, key=lambda x: int(x["orpha_code"])):
            by_b[c["bucket"]].append(c)
        per = max(1, args.pilot // (len(by_b) * 3))     # ~3 posts/condition
        picks = []
        for b in sorted(by_b):
            picks += by_b[b][:per + 1]
        # ensure a couple marquee present
        picks = [c for c in assign if c["orpha_code"] in ("558", "636", "733")] + \
                [c for c in picks if c["orpha_code"] not in ("558", "636", "733")]
        jobs = [(c, i) for c in picks for i in range(3)][:args.pilot]
        out_path = PILOT_OUT
    else:
        jobs = [(c, i) for c in assign for i in range(c["n_posts"])]
        if args.limit:
            jobs = jobs[:args.limit]
        out_path = OUT

    full_run = out_path == OUT          # checkpoint/resume only on the real (non-pilot/focus) path
    used = load_b2_ids(); print(f"loaded {len(used)} B2 post_ids for cross-set uniqueness")
    dedup = Dedup(); rej = collections.Counter(); posts = []
    done = set()
    # RESUME: reload an existing checkpoint, skip done (orpha,post_idx), and re-prime used_ids + dedup
    # (the dedup re-prime is the exact surface that bit B2 -- accept() must encode on demand).
    if full_run and out_path.exists() and not args.fresh:
        posts = json.loads(out_path.read_text())
        done = {(p["orpha_code"], p["post_idx"]) for p in posts}
        for p in posts:
            used.add(p["post_id"]); dedup.accept(p["full_text"])
        print(f"RESUME: {len(posts)} posts already done — skipping them, dedup/used re-primed", flush=True)
    elif full_run and args.fresh and out_path.exists():
        out_path.unlink(); print("fresh: removed existing checkpoint")

    for n, (c, i) in enumerate(jobs, 1):
        if (c["orpha_code"], i) in done:
            continue
        p = gen_one(client, c, i, used, dedup, rej)
        if p:
            posts.append(p)
            print(f"  [{len(posts)}/{len(jobs)}] {p['orpha_code']} {p['bucket']:14} {len(p['full_text'])}c "
                  f"ask={p['asks_about_testing']} {p['variation']['tone']}", flush=True)
            if full_run and len(posts) % FLUSH_EVERY == 0:
                atomic_write(out_path, posts); print(f"    [checkpoint] {len(posts)} posts flushed", flush=True)
    atomic_write(out_path, posts)

    # ---- REPORT ----
    if not posts:
        print("no posts generated"); return
    L = sorted(len(p["full_text"]) for p in posts)
    print(f"\n===== PILOT REPORT ({len(posts)} posts) =====")
    print(f"length chars: min={L[0]} median={L[len(L)//2]} max={L[-1]}")
    asks = sum(p["asks_about_testing"] for p in posts)
    print(f"ask-about-testing: {asks}/{len(posts)} = {asks/len(posts):.0%} (target ~17%)")
    for ax in ("family_history", "hook", "tone"):
        print(f"  {ax}: {dict(collections.Counter(p['variation'][ax] for p in posts))}")
    print(f"buckets: {dict(collections.Counter(p['bucket'] for p in posts))}")
    print(f"distinct conditions: {len(set(p['orpha_code'] for p in posts))}")
    canc = [p for p in posts if p["cancer_predisposition"]]
    jflag = [p for p in posts if p.get("jargon_flag")]
    print(f"cancer-predisposition posts: {len(canc)} (codes {sorted(set(p['orpha_code'] for p in canc), key=int)})")
    print(f"soft jargon flags (report-only): {len(jflag)}/{len(posts)}"
          + (f"  -> {[p['post_id'] for p in jflag]}" if jflag else ""))
    print(f"guard rejections (regenerated, incl. near_name): {dict(rej)}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
