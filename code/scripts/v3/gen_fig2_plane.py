#!/usr/bin/env python3
"""Figure 2: the size-vs-rate plane (community size against B2 rate).

Supports "Experiments and Results", Setting 2: Real data, "Concentrated in specialist communities".

Each of the 32 communities is a point positioned by size (posts, log x) against
reinterpretation-relevant (B2) rate (log y); point area is proportional to the absolute
number of B2 posts, dashed diagonals are constant-B2-volume contours, and the dotted line
is the corpus-wide rate. Colored by the paper's 4-group clinical taxonomy; the two callout
boxes sit in the empty upper-right.

Reproducible: the grouping and Wilson helper are imported from gen_manuscript_tables.py
(single source of truth), so this figure stays consistent with the taxonomy and stratification
tables. Three asserts pin the group aggregates to the paper.

  python scripts/v3/gen_fig2_plane.py            # from the real DB
  python scripts/v3/gen_fig2_plane.py --fallback # embedded data, no DB
Writes docs/manuscript/paper/figures/fig2_plane.pdf (+ .png preview)"""
import sys, importlib.util, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/manuscript/paper/figures/fig2_plane"

_spec = importlib.util.spec_from_file_location("gmt", ROOT / "scripts/v3/gen_manuscript_tables.py")
gmt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gmt)
GROUP_OF, wilson = gmt.GROUP_OF, gmt.wilson

GROUPS = ["Specialist genetics", "Direct-to-consumer testing",
          "Chronic / complex illness", "General medical advice"]
COLOR = {"Specialist genetics": "#7A3EBF", "Direct-to-consumer testing": "#1E9FC0",
         "Chronic / complex illness": "#43A047", "General medical advice": "#8A8A8A"}
LEG = {"Specialist genetics": "Specialist genetics", "Direct-to-consumer testing": "Consumer testing",
       "Chronic / complex illness": "Chronic / complex", "General medical advice": "General advice"}
RED = "#C0392B"
INSET = "#E8710A"  # distinct accent for the temporal inset (not a group color)
FLOOR = 0.02  # below the smallest positive rate (MultipleSclerosis 0.025%); zero-B2 drawn here

# communities to label, with (x-mult, y-mult, ha, va, bold) offsets on the log axes
LABELS = {
    "BRCA": (0.60, 1.05, "right", "bottom", True),
    "NIPT": (1.28, 1.00, "left", "center", True),
    "genetics": (1.32, 1.00, "left", "center", False),
    "ClinicalGenetics": (1.26, 1.02, "left", "center", False),
    "GeneticCounseling": (0.52, 0.90, "right", "top", False),
    "mito": (1.00, 1.42, "center", "bottom", False),
    "23andme": (1.16, 1.34, "left", "bottom", False),
    "AncestryDNA": (1.28, 0.96, "left", "center", False),
    "ehlersdanlos": (0.56, 1.32, "right", "bottom", False),
    "Epilepsy": (1.30, 1.12, "left", "center", False),
    "MultipleSclerosis": (1.30, 1.00, "left", "center", False),
    "AskDocs": (0.74, 1.55, "right", "bottom", True),
    "medical_advice": (1.00, 0.68, "center", "top", False),
    "DiagnoseMe": (0.66, 0.76, "right", "top", False),
}


def load_from_db(db):
    import sqlite3
    con = sqlite3.connect(db)
    rows = con.execute("""
        SELECT r.subreddit, COUNT(*) posts,
               SUM(CASE WHEN t.triage_branch='BRANCH_2' THEN 1 ELSE 0 END) b2
        FROM pipeline_triage t JOIN raw_posts r ON t.post_id = r.id
        GROUP BY r.subreddit""").fetchall()
    con.close()
    return [(s, int(p), int(b)) for s, p, b in rows]


def load_fallback():
    # 32-community snapshot of the real-data run (RealDataArcticShift_e2e.db).
    return [
        ("AskDocs", 2261286, 2559), ("NIPT", 13566, 2384), ("genetics", 35630, 1170),
        ("BRCA", 5007, 1059), ("23andme", 131337, 979), ("ehlersdanlos", 92456, 820),
        ("ClinicalGenetics", 3830, 362), ("Epilepsy", 132856, 242), ("medical_advice", 466003, 167),
        ("MuscularDystrophy", 3500, 135), ("AncestryDNA", 110122, 131), ("GeneticCounseling", 3600, 127),
        ("DiagnoseMe", 182445, 125), ("marfans", 4500, 123), ("rarediseases", 4228, 114),
        ("ChronicIllness", 73928, 111), ("MCAS", 40794, 109), ("Autoimmune", 19623, 101),
        ("askCardiology", 26375, 96), ("POTS", 127686, 76), ("MyastheniaGravis", 6850, 71),
        ("dysautonomia", 42655, 56), ("mito", 656, 53), ("MultipleSclerosis", 95396, 24),
        ("genomics", 7251, 20), ("Myositis", 635, 15), ("askneurology", 3661, 14),
        ("Oncology", 3797, 7), ("raredisease", 214, 2), ("mysterioushealth", 124, 1),
        ("childrenshospital", 381, 0), ("undiagnosed", 215, 0),
    ]


def load_years(db):
    import sqlite3
    con = sqlite3.connect(db)
    rows = con.execute("""
        SELECT CAST(strftime('%Y', datetime(r.created_utc,'unixepoch')) AS INT) yr,
               COUNT(*) n, SUM(CASE WHEN t.triage_branch='BRANCH_2' THEN 1 ELSE 0 END) b2
        FROM pipeline_triage t JOIN raw_posts r ON t.post_id = r.id
        GROUP BY yr""").fetchall()
    con.close()
    return [(yr, 100 * b / n) for yr, n, b in rows if yr and 2014 <= yr <= 2026 and n > 5000]


# same year->rate series as figures/b2_over_time.tex (Figure 3)
YEARS_FALLBACK = [(2014, 0.090), (2015, 0.158), (2016, 0.136), (2017, 0.225),
                  (2018, 0.229), (2019, 0.174), (2020, 0.149), (2021, 0.183),
                  (2022, 0.216), (2023, 0.283), (2024, 0.384), (2025, 0.441), (2026, 0.495)]


def group_rate(per, group):
    p = sum(x[1] for x in per if GROUP_OF[x[0]] == group)
    b = sum(x[2] for x in per if GROUP_OF[x[0]] == group)
    return 100 * b / p


def main(per, years):
    unknown = [s for s, _, _ in per if s not in GROUP_OF]
    if unknown:
        raise SystemExit(f"Subreddits missing from TAXONOMY: {unknown}")
    assert abs(group_rate(per, "General medical advice") - 0.10) < 0.01, "general rate != paper"
    assert abs(group_rate(per, "Specialist genetics") - 6.30) < 0.01, "specialist rate != paper"
    assert abs(group_rate(per, "Direct-to-consumer testing") - 0.46) < 0.01, "DTC rate != paper"
    corpus_rate = 100 * sum(b for _, _, b in per) / sum(p for _, p, _ in per)
    print(f"asserts pass; corpus-wide rate = {corpus_rate:.3f}%")

    import matplotlib
    matplotlib.use("Agg")
    # Embed TrueType (Type 42) fonts, not Type 3, so the PDF passes AAAI/IEEE font checks.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.4, 3.9))

    # constant-B2-volume contours (rate = 100 V / posts); label 1,000 and 2,500
    xs = [1.4e2, 4e6]
    for V in (30, 100, 300, 1000, 2500):
        ax.plot(xs, [100 * V / x for x in xs], ls="--", lw=0.6, color="#c9d3de", zorder=1)
    for V, name in ((1000, "1,000 B2"), (2500, "2,500 B2")):
        xa = 7e5
        ax.text(xa, 100 * V / xa, name, fontsize=6, color="#aab4c0",
                ha="left", va="center", rotation=-34, zorder=1)

    # corpus-wide rate
    ax.axhline(corpus_rate, ls=":", lw=0.8, color="#555", zorder=1)
    ax.text(1.7e2, corpus_rate * 1.08, f"corpus-wide B2 rate {corpus_rate:.3f}%",
            fontsize=6.5, color="#555", ha="left", va="bottom", zorder=4)

    # points + Wilson bars, and zero-B2 triangles at the floor
    for g in GROUPS:
        pts = [(s, p, b) for s, p, b in per if GROUP_OF[s] == g and b > 0]
        x = [p for _, p, _ in pts]
        y = [100 * b / p for _, p, b in pts]
        area = [max(b * 0.26, 8) for _, _, b in pts]
        # No error bars: rates are exact over the full corpus (a census),
        # so a sampling interval does not apply. Points only.
        ax.scatter(x, y, s=area, color=COLOR[g], alpha=0.78, edgecolor="white",
                   linewidth=0.5, zorder=3)
        zero = [(s, p) for s, p, b in per if GROUP_OF[s] == g and b == 0]
        if zero:
            ax.scatter([p for _, p in zero], [FLOOR] * len(zero), marker="v", s=34,
                       color=COLOR[g], edgecolor="white", linewidth=0.4, zorder=3)

    # per-community labels
    pos = {s: (p, 100 * b / p if b else FLOOR) for s, p, b in per}
    for s, (mx, my, ha, va, bold) in LABELS.items():
        px, py = pos[s]
        ax.text(px * mx, py * my, s, fontsize=6.8, ha=ha, va=va,
                color="#222", fontweight="bold" if bold else "normal", zorder=4)

    # the two callout boxes, moved into the empty upper-right triangle
    ax.annotate("BRCA: the densest signal,\na smaller pool (1,059 B2)",
                xy=pos["BRCA"], xytext=(1e4, 0.098), fontsize=7.5, color=COLOR["Specialist genetics"],
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=COLOR["Specialist genetics"], lw=1.1),
                arrowprops=dict(arrowstyle="->", color=COLOR["Specialist genetics"], lw=1.0,
                                connectionstyle="arc3,rad=-0.12"))
    ax.annotate("AskDocs: the rarest signal,\nthe largest pool (2,559 B2)",
                xy=pos["AskDocs"], xytext=(1e4, 0.033), fontsize=7.5, color=RED,
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=RED, lw=1.1),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1,
                                connectionstyle="arc3,rad=0.25"))

    # inset (top-right): reinterpretation rate by year (same series as Figure 3)
    iax = ax.inset_axes([0.725, 0.635, 0.262, 0.335])
    yx = [y for y, _ in years]; yy = [r for _, r in years]
    iax.fill_between(yx, yy, color=INSET, alpha=0.15, zorder=1)
    iax.plot(yx, yy, "-o", color=INSET, lw=1.3, ms=2.2, zorder=2)
    iax.set_title("B2 rate rising by year", fontsize=6.4, pad=2, color="#333")
    iax.set_xlim(2013.5, 2026.5); iax.set_ylim(0, max(yy) * 1.2)
    iax.set_xticks([2014, 2020, 2026]); iax.tick_params(labelsize=5.5, length=2, pad=1)
    iax.set_ylabel("B2 rate (%)", fontsize=5.8, labelpad=1)
    iax.set_facecolor("white")
    for sp in ("top", "right"):
        iax.spines[sp].set_visible(False)
    iax.grid(True, axis="y", ls=":", lw=0.3, color="#e8e8e8")

    # header note
    ax.text(0.012, 0.985, r"dot area $\propto$ absolute B2 posts",
            transform=ax.transAxes, fontsize=6.5, color="#888", ha="left", va="top")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.5e2, 4e6); ax.set_ylim(0.016, 46)
    ax.set_xlabel("Community size (posts, log scale)", fontsize=9.5)
    ax.set_ylabel("Reinterpretation-relevant (B2) rate, \\% (log scale)".replace("\\%", "%"),
                  fontsize=9.5)
    ax.set_xticks([1e3, 1e4, 1e5, 1e6]); ax.set_xticklabels(["1K", "10K", "100K", "1M"])
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3", "10", "30"])
    ax.tick_params(labelsize=8)
    ax.grid(True, which="major", ls=":", lw=0.4, color="#ebebeb", zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [Line2D([0], [0], marker="o", ls="", color=COLOR[g], markeredgecolor="white",
                      markersize=7, label=LEG[g]) for g in GROUPS]
    handles.append(Line2D([0], [0], marker="v", ls="", color="#8A8A8A",
                          markeredgecolor="white", markersize=7, label="zero B2 posts"))
    handles.append(Line2D([0], [0], ls="--", color="#c9d3de", label="constant B2 volume"))
    ax.legend(handles=handles, fontsize=6.8, loc="upper left", bbox_to_anchor=(0.01, 0.30),
              frameon=False, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.42)

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(OUT) + ".png", dpi=200, bbox_inches="tight")
    print("wrote", OUT.relative_to(ROOT).as_posix() + ".pdf (+ .png preview)")

    # caption macros (the two callout communities), so the caption never drifts from the data
    def tex(n):
        return f"{n:,}".replace(",", "{,}")
    d = {s: (p, b) for s, p, b in per}
    macros = [
        "% AUTO-GENERATED by scripts/v3/gen_fig2_plane.py (do not hand-edit)",
        r"\newcommand{\BRCABTwo}{%s}" % tex(d["BRCA"][1]),
        r"\newcommand{\AskDocsBTwo}{%s}" % tex(d["AskDocs"][1]),
        r"\newcommand{\AskDocsRate}{%.2f}" % (100 * d["AskDocs"][1] / d["AskDocs"][0]),
    ]
    (ROOT / "docs/manuscript/paper/fig2_macros.tex").write_text("\n".join(macros) + "\n")
    print("wrote docs/manuscript/paper/fig2_macros.tex")


if __name__ == "__main__":
    if "--fallback" in sys.argv:
        per, years = load_fallback(), YEARS_FALLBACK
    else:
        db = sys.argv[sys.argv.index("--db") + 1] if "--db" in sys.argv else gmt.DB
        per, years = load_from_db(db), load_years(db)
    main(per, years)
