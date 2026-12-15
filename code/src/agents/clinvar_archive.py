"""
clinvar_archive.py: local copies of ClinVar's archived monthly releases for the as-of (test-date) lookup.

Supports Setting 2: Real data, "Dated split".

PRISM's "before" label is the most recent single submission at the test date (live E-utilities).
This module adds the archived-release lookup: ClinVar's overall (aggregate) classification at the
test date, read from the NCBI monthly archive
(pub/clinvar/tab_delimited/archive/[YYYY/]variant_summary_YYYY-MM.txt.gz).

Local layout (ARCHIVE_DIR, default data/external/clinvar_archive, override with PRISM_CLINVAR_ARCHIVE):
  variant_summary_YYYY-MM.txt.gz   the release exactly as NCBI served it (never edited)
  manifest.json                    per release: source URL, download time, bytes, sha256

  python -m src.agents.clinvar_archive sync --releases 2017-03 2021-11 ...   download missing releases
  python -m src.agents.clinvar_archive sync --from-csv FILE                  releases named in a CSV column
  python -m src.agents.clinvar_archive verify                                 re-check every sha256
"""
import argparse
import csv
import socket
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

ARCHIVE_DIR = Path(os.environ.get("PRISM_CLINVAR_ARCHIVE", "data/external/clinvar_archive"))
BASE = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited"
MANIFEST = ARCHIVE_DIR / "manifest.json"


def release_for(as_of: date) -> str:
    """Release that reflects ClinVar on `as_of`: the test month's release if the date is on or after
    day 10 (monthly releases appear in the first week), else the previous month's."""
    y, m = as_of.year, as_of.month
    if as_of.day < 10:
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return f"{y:04d}-{m:02d}"


def path_for(rel: str) -> Path:
    return ARCHIVE_DIR / f"variant_summary_{rel}.txt.gz"


def urls_for(rel: str) -> list[str]:
    # the archive root holds the most recent ~2 years; older releases sit in per-year folders
    return [f"{BASE}/archive/variant_summary_{rel}.txt.gz",
            f"{BASE}/archive/{rel[:4]}/variant_summary_{rel}.txt.gz"]


def _load_manifest() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def _save_manifest(man: dict) -> None:
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmp, MANIFEST)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


socket.setdefaulttimeout(120)   # a stalled connection (e.g. a network change) fails and is retried


def download(rel: str, rounds: int = 4) -> dict:
    """Download one release to ARCHIVE_DIR (via a .part file), record it in the manifest."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    dst, part = path_for(rel), path_for(rel).with_suffix(".gz.part")
    last = None
    for _ in range(rounds):  # NCBI returns transient 503s
        for url in urls_for(rel):
            try:
                with urllib.request.urlopen(url, timeout=300) as r, part.open("wb") as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
                with gzip.open(part, "rt") as g:   # must be a complete gzip with the expected header
                    head = next(g)
                    assert "AlleleID" in head and "ClinicalSignificance" in head, "unexpected header"
                    for _ in g:
                        pass
                os.replace(part, dst)
                entry = {"url": url, "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "bytes": dst.stat().st_size, "sha256": _sha256(dst)}
                man = _load_manifest()
                man[rel] = entry
                _save_manifest(man)
                return entry
            except Exception as e:  # noqa: BLE001 (a 404 on one of the two paths is expected)
                last = e
                part.unlink(missing_ok=True)
        if last is not None and "404" not in str(last):
            time.sleep(30)
    raise RuntimeError(f"{rel}: {last}")


def sync(releases: list[str]) -> None:
    man = _load_manifest()
    todo = [r for r in sorted(set(releases)) if not (r in man and path_for(r).exists())]
    print(f"{len(set(releases))} releases requested, {len(todo)} to download -> {ARCHIVE_DIR}", flush=True)
    for i, rel in enumerate(todo, 1):
        e = download(rel)
        print(f"  [{i}/{len(todo)}] {rel}: {e['bytes'] / 1e6:.0f} MB sha256 {e['sha256'][:12]}", flush=True)


def verify() -> bool:
    man, ok = _load_manifest(), True
    for rel, e in sorted(man.items()):
        good = path_for(rel).exists() and _sha256(path_for(rel)) == e["sha256"]
        ok &= good
        print(f"  {rel}: {'ok' if good else 'MISMATCH OR MISSING'}")
    return ok


def _scan(rel: str, ids: set[str], vid_of_allele: dict[str, str] | None = None):
    """Stream one local release; return ({VariationID: (ClinicalSignificance, AlleleID)}, has_vid_column).
    Releases before mid-2017 have no VariationID column: rows are matched through `vid_of_allele`
    (AlleleID -> VariationID, taken from newer releases)."""
    found = {}
    with gzip.open(path_for(rel), "rt", errors="replace") as g:
        head = next(g).lstrip("#").rstrip("\n").split("\t")
        ia, ic = head.index("AlleleID"), head.index("ClinicalSignificance")
        iv = head.index("VariationID") if "VariationID" in head else None
        if iv is None and vid_of_allele is None:
            return None, False
        for line in g:
            p = line.rstrip("\n").split("\t")
            v = p[iv] if iv is not None and len(p) > iv else (vid_of_allele or {}).get(p[ia])
            if v in ids and v not in found:   # first row per variant (both assemblies carry the same call)
                found[v] = (p[ic], p[ia])
    return found, iv is not None


def aggregate_as_of(queries: list[tuple[str, date]]) -> list[dict]:
    """ClinVar's overall classification for each (VariationID, test date), from the local archive.

    Returns one dict per query: release, aggregate_raw, aggregate_bucket, status, where status is
      found      the variant is in that release with a mappable classification
      absent     the variant is not in that release (not yet in ClinVar, or no mapped significance)
      unmatched  pre-mid-2017 release and no AlleleID mapping from newer releases (cannot tell absent
                 from present; never reported as absent)
    Every needed release must already be local (run `sync` first)."""
    from scripts.v3.clinvar_lookup import _lenient_bucket
    need: dict[str, set[str]] = {}
    for vid, d in queries:
        need.setdefault(release_for(d), set()).add(str(vid))
    missing = [r for r in need if not path_for(r).exists()]
    if missing:
        raise FileNotFoundError(f"releases not in {ARCHIVE_DIR}; run sync: {sorted(missing)}")
    got, old = {}, []
    for rel in sorted(need):
        m, has_vid = _scan(rel, need[rel])
        if has_vid:
            got[rel] = m
        else:
            old.append(rel)
    allele_of = {v: a for m in got.values() for v, (_, a) in m.items()}
    want = {v for rel in old for v in need[rel]} - set(allele_of)
    if want:   # AlleleIDs for old-release variants not seen above: take them from the newest local release
        newest = max((r for r in _load_manifest() if r not in old), default=None)
        if newest:
            extra, _ = _scan(newest, want)
            allele_of.update({v: a for v, (_, a) in extra.items()})
    vid_of_allele = {a: v for v, a in allele_of.items()}
    for rel in old:
        got[rel], _ = _scan(rel, need[rel], vid_of_allele)
    out = []
    for vid, d in queries:
        rel, vid = release_for(d), str(vid)
        raw = (got[rel].get(vid) or (None,))[0]
        bucket = _lenient_bucket(raw) if raw else None
        if bucket:
            status = "found"
        elif rel in old and vid not in allele_of:
            status = "unmatched"
        else:
            status = "absent"
        out.append({"release": rel, "aggregate_raw": raw or "", "aggregate_bucket": bucket or "",
                    "status": status})
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync")
    s.add_argument("--releases", nargs="*", default=[])
    s.add_argument("--from-csv", help="CSV with a 'release' column (e.g. anchor_archive_check.csv)")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "sync":
        rels = list(a.releases)
        if a.from_csv:
            rels += [row["release"] for row in csv.DictReader(open(a.from_csv))]
        sync(rels)
    else:
        sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
