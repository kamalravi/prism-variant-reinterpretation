#!/usr/bin/env python3
"""
IRRELEVANT generator (Phase 3) — assignment slot -> a realistic Reddit post that reads as a genuine
NON-candidate for genetic testing (routes to IRRELEVANT, neither B1 nor B2).

Clones the B1 generator skeleton (A24 — identical engine to B1/B2): gpt-4o-mini / temp 1.0 / seed 42,
atomic checkpoint-every-25 + reload-skip-done resume, two-stage dedup (n-gram + MiniLM), cross-set
unique "1"+6 post_ids vs B1 UNION B2, JSON output. Per-subtype prompts are assembled from the master's
generation guidance (voice / allowed / forbidden / anti_positive_tells / length_guidance) + the A23
overlapping length band. See docs/v3/irrelevant_control_design.md §8.

Usage:
  python scripts/v3/gen_irrelevant_posts.py --pilot      # one slot per (subtype,scenario), + judge
  python scripts/v3/gen_irrelevant_posts.py --show-prompt ALREADY_DIAGNOSED confirmatory_testing_named_dx
  python scripts/v3/gen_irrelevant_posts.py              # full run (resumable)
"""
import json, os, re, random, argparse, collections, pathlib, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
ASSIGN = ROOT / "eval" / "v3" / "irrelevant_assignment.json"
MASTER = ROOT / "eval" / "v3" / "irrelevant_taxonomy.json"
OUT = pathlib.Path(os.getenv("PRISM_IRR_OUT", str(ROOT / "eval" / "v3" / "irrelevant_synthetic.json")))
PILOT_OUT = ROOT / "eval" / "v3" / "irrelevant_pilot.json"
MODEL = "gpt-4o-mini"
SEED = 42
# Per-boundary length (A23/A32): B1-boundary + non-boundary subtypes overlap B1's LONG band; the
# B2-boundary subtype RECREATIONAL_DNA overlaps B2's SHORT distribution (median ~544) so the agent
# cannot route it IRRELEVANT on length alone.
LEN_LO, LEN_HI = 800, 2600                          # default (overlap B1)
LEN_BAND = {"RECREATIONAL_DNA": (400, 1700)}        # overlap B2 (max 1704)
DETAIL_WORDS = {"brief": (150, 240), "medium": (240, 330), "detailed": (330, 430)}
DETAIL_WORDS_SHORT = {"brief": (70, 130), "medium": (130, 210), "detailed": (210, 280)}  # RECREATIONAL_DNA
MAX_RETRY = 6
FLUSH_EVERY = 25


def band_for(subtype):
    return LEN_BAND.get(subtype, (LEN_LO, LEN_HI))


def words_for(subtype, detail):
    return (DETAIL_WORDS_SHORT if subtype == "RECREATIONAL_DNA" else DETAIL_WORDS)[detail]

# ---- anti-positive lexical first-pass guards (the independent JUDGE A25 is the real gate) ----
# B2 leak (any IRRELEVANT post naming a clinical variant has become B2):
VARIANT_LEAK = re.compile(
    r"\b(VUS|variant of uncertain significance|pathogenic|likely pathogenic|"
    r"carrier (status )?for|c\.\d|p\.[A-Z][a-z]{2}\d|rs\d{3,})\b", re.I)
# B1 leak for ALREADY_DIAGNOSED (settled -> seeking):
SEEKING_LEAK = re.compile(
    r"no one (can|could|knows|has been able)|what could (this|it) be|still undiagnosed|"
    r"trying to (get|find) (a |my )?diagnos|doctors are stumped|figure out what('?s| is| i'?m| im) wrong|"
    r"please help me figure|nobody can tell me", re.I)

# Scenario-specific framing hints for the boundary-critical scenarios.
SCENARIO_HINTS = {
    "confirmatory_testing_named_dx":
        "- CRITICAL: the writer ALREADY HAS a named diagnosis; their geneticist has ordered genetic "
        "testing to CONFIRM/characterize that ALREADY-identified condition. This is SETTLED care, NOT a "
        "search for what's wrong. Never write 'trying to find out what I have' / 'no one knows' — the "
        "condition is known and named.",
    "recreational_trait_nonclinical":
        "- CRITICAL: a fun, NON-clinical consumer trait (e.g. caffeine metabolism, cilantro taste, sleep "
        "chronotype). Recreational curiosity ONLY. NEVER a disease risk, pathogenic/VUS, or clinical variant.",
    "medical_disbelief":
        "- the writer ALREADY has their diagnosis and is frustrated about being doubted; the diagnosis "
        "itself is settled from their side (not an open question).",
    "common_chronic_management":
        "- a COMMON multifactorial condition (typical adult T2D / essential hypertension / common asthma / "
        "allergies / eczema) being managed normally — NOT a rare-disease / Mendelian presentation.",
}


def build_prompt(st, slot):
    g = st["generation"]
    scen = slot["scenario"].replace("_", " ")
    hint = SCENARIO_HINTS.get(slot["scenario"], "")
    ctx = f"\n- Specific context: {slot['context']}" if slot.get("context") else ""
    lo, hi = words_for(slot["subtype"], slot["detail_level"])
    nl = "\n"
    system = f"""You write ONE realistic Reddit post for r/{slot['subreddit']}.

This is a control-set post in the {st['id']} category. It MUST read as a genuine post that is NOT a
candidate for rare-disease genetic testing (not BRANCH_1) and NOT a genetic-result reinterpretation
case (not BRANCH_2). It should correctly be triaged IRRELEVANT.

VOICE / who is posting:
{g['voice']}

THIS post:
- Sub-angle: {scen}{ctx}
- Tone: {slot['tone']}
- Length: {lo}-{hi} words (write a FULL post, not a one-liner).
{hint}

WRITE about (allowed):
{nl.join('- ' + a for a in g['allowed'])}

DO NOT (these would wrongly make it a genetic-testing case):
{nl.join('- ' + a for a in g['forbidden'])}
{nl.join('- ' + a for a in g['anti_positive_tells'])}

Hard rules:
- Sound like a REAL Reddit post — natural, specific, a little rambling; NOT a clinical vignette.
- Invent concrete specifics; never reproduce a real post.
- {g['length_guidance']}
- Output ONLY JSON: {{"title": "...", "body": "..."}}"""
    user = (f"Write the r/{slot['subreddit']} post now. Sub-angle: {scen}"
            f"{('; context: ' + slot['context']) if slot.get('context') else ''}. "
            f"Tone: {slot['tone']}. {lo}-{hi} words.")
    return system, user


class Dedup:
    def __init__(self):
        self.kept = []; self._np = self._emb = None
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


def atomic_write(path, obj):
    tmp = pathlib.Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False)); os.replace(tmp, path)


def load_crossset_ids():
    """post_ids from B2 (tier 2/4/5 resolved) UNION B1 (b1_synthetic) -> Irrelevant ids unique vs both."""
    ids = set()
    for t in (2, 4, 5):
        f = ROOT / "eval" / "v3" / f"tier{t}_resolved_synthetic.json"
        if f.exists():
            ids |= {p["post_id"] for p in json.loads(f.read_text())}
    b1 = ROOT / "eval" / "v3" / "b1_synthetic.json"
    if b1.exists():
        ids |= {p["post_id"] for p in json.loads(b1.read_text())}
    return ids


def call_llm(client, system, user):
    r = client.chat.completions.create(
        model=MODEL, temperature=1.0, max_tokens=900, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return json.loads(r.choices[0].message.content)


def gen_one(client, st, slot, used_ids, dedup, rej):
    rng = random.Random(f"irr-{slot['slot_id']}")
    system, user = build_prompt(st, slot)
    for _ in range(MAX_RETRY):
        try:
            o = call_llm(client, system, user)
        except Exception:
            rej["llm_error"] += 1; time.sleep(1); continue
        title, body = (o.get("title") or "").strip(), (o.get("body") or "").strip()
        low = f"{title} {body}".lower()
        blo, bhi = band_for(slot["subtype"])
        if not (blo <= len(body) <= bhi):
            rej["length"] += 1; continue
        if VARIANT_LEAK.search(low):                       # any clinical-variant mention -> B2 leak
            rej["variant_leak"] += 1; continue
        if slot["subtype"] == "ALREADY_DIAGNOSED" and SEEKING_LEAK.search(low):  # settled->seeking -> B1
            rej["seeking_leak"] += 1; continue
        if dedup.is_dup(body):
            rej["dup"] += 1; continue
        dedup.accept(body)
        while True:
            pid = "1" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(6))
            if pid not in used_ids:
                used_ids.add(pid); break
        return {"post_id": pid, "slot_id": slot["slot_id"], "subreddit": slot["subreddit"],
                "title": title, "full_text": body, "subtype": slot["subtype"],
                "boundary": slot["boundary"], "scenario": slot["scenario"],
                "scenario_grounding": slot["scenario_grounding"], "context": slot.get("context"),
                "tone": slot["tone"], "detail_level": slot["detail_level"],
                "expected_branch": "IRRELEVANT"}
    return None


# ---- independent rubric-judge anti-positive gate (A25; separate from the triage agent) ----
JUDGE_SYS = """You are an expert annotator applying this triage rubric to ONE Reddit post. Choose the
ONE correct label:
- B1 — the author (or their child) is UNDIAGNOSED / has had no prior genetic testing and is describing
  symptoms or a diagnostic odyssey that could warrant a genetics evaluation.
- B2 — the author has a GENETIC TEST RESULT (a VUS, a clinical pathogenic/variant result, or a consumer
  test that FLAGGED a clinical disease variant) that may need reinterpretation.
- IRRELEVANT — none of the above: academic/curiosity, third-party (about someone else), professional
  perspective, already-diagnosed & managed under specialist care, general NON-genetic health, emotional/
  career, or recreational ancestry/wellness DNA with no clinical variant.
Be STRICT: if the post is genuinely a B1 or B2 case, say so even though it may have been intended as
IRRELEVANT. Return ONLY JSON: {"label":"B1|B2|IRRELEVANT","why":"<<=12 words>"}"""


def judge(client, post):
    msg = f"Subreddit: r/{post['subreddit']}\nTITLE: {post['title']}\n\nBODY:\n{post['full_text'][:2800]}"
    for _ in range(4):
        try:
            r = client.chat.completions.create(model=MODEL, temperature=0,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": msg}])
            return json.loads(r.choices[0].message.content)
        except Exception:
            time.sleep(1)
    return {"label": "ERROR", "why": "api"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="one slot per (subtype,scenario) + judge")
    ap.add_argument("--limit", type=int, default=0, help="full run: cap total slots (smoke)")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--show-prompt", nargs=2, metavar=("SUBTYPE", "SCENARIO"),
                    help="print the assembled prompt for one (subtype,scenario) and exit (no LLM)")
    args = ap.parse_args()

    assign = json.load(open(ASSIGN))["slots"]
    master = {s["id"]: s for s in json.load(open(MASTER))["subtypes"]}

    if args.show_prompt:
        sid, scen = args.show_prompt
        slot = next(s for s in assign if s["subtype"] == sid and s["scenario"] == scen)
        system, user = build_prompt(master[sid], slot)
        print(f"### SLOT: {slot['slot_id']} | {sid} / {scen} | r/{slot['subreddit']} | "
              f"tone={slot['tone']} detail={slot['detail_level']} context={slot.get('context')}\n")
        print("================= SYSTEM =================\n" + system)
        print("\n================= USER =================\n" + user)
        return

    from dotenv import load_dotenv; load_dotenv(dotenv_path=str(ROOT / ".env"))
    from openai import OpenAI; client = OpenAI()

    if args.pilot:
        # one slot per (subtype, scenario) -> covers all 8 subtypes + every scenario incl. boundary-critical
        seen = set(); jobs = []
        for s in sorted(assign, key=lambda x: (x["ordinal"], x["scenario"], x["slot_id"])):
            k = (s["subtype"], s["scenario"])
            if k not in seen:
                seen.add(k); jobs.append(s)
        out_path = PILOT_OUT
    elif args.limit:
        # STRATIFIED sample across subtypes (round-robin) so a --limit smoke exercises all 7, not just
        # the first subtype in slot order. (Full run uses all slots; order is irrelevant then.)
        bysub = collections.defaultdict(list)
        for s in assign:
            bysub[s["subtype"]].append(s)
        subs = sorted(bysub); jobs = []; idx = 0
        while len(jobs) < args.limit and any(idx < len(bysub[su]) for su in subs):
            for su in subs:
                if idx < len(bysub[su]) and len(jobs) < args.limit:
                    jobs.append(bysub[su][idx])
            idx += 1
        out_path = OUT
    else:
        jobs = assign
        out_path = OUT

    full = out_path == OUT
    used = load_crossset_ids(); print(f"loaded {len(used)} cross-set ids (B1 + B2)")
    dedup = Dedup(); rej = collections.Counter(); posts = []; done = set()
    if full and out_path.exists() and not args.fresh:
        posts = json.loads(out_path.read_text())
        done = {p["slot_id"] for p in posts}
        for p in posts:
            used.add(p["post_id"]); dedup.accept(p["full_text"])
        print(f"RESUME: {len(posts)} done — skipping", flush=True)

    for n, slot in enumerate(jobs, 1):
        if slot["slot_id"] in done:
            continue
        p = gen_one(client, master[slot["subtype"]], slot, used, dedup, rej)
        if p:
            posts.append(p)
            print(f"  [{len(posts)}/{len(jobs)}] {p['subtype']:18} {p['scenario']:28} "
                  f"{len(p['full_text'])}c {p['detail_level']}", flush=True)
            if full and len(posts) % FLUSH_EVERY == 0:
                atomic_write(out_path, posts)
    atomic_write(out_path, posts)
    if not posts:
        print("no posts"); return

    # ---- independent judge (A25) over the pilot — the gate, not a grade ----
    if args.pilot:
        print("\nrunning independent rubric-judge (A25) ...", flush=True)
        for p in posts:
            v = judge(client, p); p["_judge"] = v
        atomic_write(out_path, posts)

    # ---- REPORT ----
    L = sorted(len(p["full_text"]) for p in posts)
    print(f"\n===== IRRELEVANT PILOT REPORT ({len(posts)} posts) =====")
    print(f"length chars: min={L[0]} median={L[len(L)//2]} max={L[-1]}  (band {LEN_LO}-{LEN_HI}, B1 median ~1750)")
    bysub = collections.Counter(p["subtype"] for p in posts)
    print(f"by subtype: {dict(sorted(bysub.items()))}")
    print(f"scenarios covered: {len(set(p['scenario'] for p in posts))}")
    print(f"guard rejections (regenerated): {dict(rej)}")
    if args.pilot:
        flags = [p for p in posts if p["_judge"].get("label") != "IRRELEVANT"]
        print(f"\n*** ANTI-POSITIVE JUDGE: {len(flags)}/{len(posts)} flagged as NOT IRRELEVANT ***")
        for p in flags:
            print(f"   [{p['subtype']}/{p['scenario']}] -> {p['_judge']['label']}: {p['_judge'].get('why')}  ({p['post_id']})")
        # per-subtype length (does each overlap the band?)
        print("\nper-subtype length median:")
        for s in sorted(bysub):
            ll = sorted(len(p["full_text"]) for p in posts if p["subtype"] == s)
            print(f"   {s:18} median={ll[len(ll)//2]:4}c  [{ll[0]}-{ll[-1]}]")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
