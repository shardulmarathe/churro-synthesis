"""Measure every train codex once and decide which can serve as a page's hand (ink source).

Page variety comes from many real scribes, not from fonts: fonts are out of scope under the
project's rules. For each train codex this samples up to 120 MainZone lines and measures:
- median x-height and the line-width distribution, which make_layout uses to size columns;
- paper chroma: greyscale scans give grey pages, e.g. BnF lat. 6395;
- how many blank grain patches exist;
- how many running-title, numbering and margin-note lines it has.
Results go to synth/out/hand_stats.json (regenerable cache, not tracked). eligible_hands() applies
the rules; make_pages.py draws from it.

GOTCHA: the 22 locked OCR-JIT CATMuS test books are never ink, even though the registry allows them
in train. Using one would contaminate that locked test (decided 2026-12-01 after BnF lat. 8001
came up).
"""

import collections
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth"))
import page as PG  # noqa: E402

CACHE = ROOT / "synth" / "out" / "hand_stats.json"
LOCKED = ROOT / "registry" / "inputs" / "locked_ocrjit_catmus_test.txt"


def zone_counts():
    """Count Latin lines per (shelfmark, CATMuS zone) across all downloaded files, in one pass."""
    c = collections.Counter()
    for f in glob.glob(str(PG.RAW / "*" / "*.parquet")):
        for r in pq.read_table(f, columns=["shelfmark", "region", "language"]).to_pylist():
            if r["language"] == "Latin":
                c[(r["shelfmark"], r["region"])] += 1
    return c


def count_patches(src):
    """Most blank grain patches found at any of page.py's fallback sizes (24, 16, 12 px).

    page.build() falls back to smaller patches for tight crops, so eligibility must use the best
    size. Counting only the first size that yields any patch failed Mazarine 915 (3 at 24 px).
    """
    best = 0
    for size in (24, 16, 12):
        try:
            best = max(best, len(PG.paper_bank(src, random.Random(0), size=size, min_patches=1)[1]))
        except SystemExit:
            continue
    return best


def measure(shelfmark, zones, n=120):
    """Sample up to n MainZone lines of one codex and return its hand statistics."""
    src = PG.load_codex(shelfmark)
    random.Random(0).shuffle(src)
    xh, wid, chroma, ok = [], [], [], 0
    for l in src[:n]:
        e = PG.extract(l["img"])
        if e is None or PG.extra_writing(e["core"], e["band"], e["xh"]) or e["lost_faint"] > 0:
            continue  # same rejections as page.build() prepare(), so usable_frac predicts real yield
        ok += 1
        c = np.where(e["core"].any(0))[0]
        xh.append(e["xh"]); wid.append(int(c[-1] + 1 - c[0]))
        im = l["img"].astype(np.float32); pad = PG.pad_mask(l["img"])
        chroma.append(float(np.median((im.max(2) - im.min(2))[~pad])))
    patches = count_patches(src)
    return {"shelfmark": shelfmark, "main_lines": len(src), "usable_frac": round(ok / max(1, min(n, len(src))), 3),
            "xh": float(np.median(xh)) if xh else None,
            "width_p": [float(v) for v in np.percentile(wid, [20, 50, 80, 95])] if wid else None,
            "paper_chroma": float(np.median(chroma)) if chroma else None, "grain_patches": patches,
            "running_title": zones.get((shelfmark, "RunningTitleZone"), 0),
            "numbering": zones.get((shelfmark, "NumberingZone"), 0),
            "margin_notes": zones.get((shelfmark, "MarginTextZone"), 0)}


def stats(refresh=False):
    """Return {shelfmark: stats} for every train codex, measuring (slow, ~5 s each) only if not cached."""
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    role = json.load(open(ROOT / "split" / "split.json"))["role"]
    zc = {}
    for (s, z), v in zone_counts().items():
        zc[(s, z)] = v
    out = {}
    for s in sorted(k for k, v in role.items() if v == "train"):
        try:
            out[s] = measure(s, zc)
        except SystemExit:
            continue
        print(json.dumps(out[s], ensure_ascii=False), flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def locked():
    """The 22 locked OCR-JIT CATMuS test shelfmarks (never ink)."""
    return {l.strip() for l in open(LOCKED, encoding="utf-8") if l.strip() and not l.startswith("#")}


def eligible_hands(st):
    """Codices usable as a page's main hand: colour, enough usable lines, legible size, real grain.

    Thresholds (chosen 2026-12-01, each from a failure seen this session):
    - paper chroma >= 10: lat. 6395 at 0 rendered grey;
    - >= 150 usable lines: a glossed page uses about 190;
    - x-height 18-60 px: smaller hands become illegible at gloss scale 0.68, and larger ones
      (Dublin 524 at 147 px) give pages ~10k px wide;
    - line widths consistent, p20 >= 0.75 x p80: justified rows need lines near the column width
      (Bamberg's widths spread far too much);
    - >= 50 grain patches at the best size: page.py needs 50, and the grain must be the codex's own.
    """
    lk = locked()
    out = []
    for s, h in st.items():
        if s in lk or not h["xh"]:
            continue
        usable = h["main_lines"] * h["usable_frac"]
        p20, _, p80, _ = h["width_p"]
        if (h["paper_chroma"] >= 10 and usable >= 150 and 18 <= h["xh"] <= 60 and p20 >= 0.75 * p80
                and h["grain_patches"] >= 50):
            out.append(s)
    return sorted(out)


def note_hands(st):
    """Codices usable as a margin-note hand: >= 40 real MarginTextZone lines, colour, not locked."""
    lk = locked()
    return sorted(s for s, h in st.items() if s not in lk and h["margin_notes"] >= 40 and (h["paper_chroma"] or 0) >= 10)


if __name__ == "__main__":
    st = stats(refresh="--refresh" in sys.argv)
    if "--recount-patches" in sys.argv:  # cheap fix-up of a cache written before count_patches existed
        for s_, h in st.items():
            h["grain_patches"] = count_patches(PG.load_codex(s_))
        CACHE.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    hands, notes = eligible_hands(st), note_hands(st)
    print(f"\n{len(st)} train codices measured; {len(hands)} eligible main hands; {len(notes)} note hands")
    for s in hands:
        h = st[s]
        print(f"  HAND xh {h['xh']:5.1f} width p50 {h['width_p'][1]:6.0f} chroma {h['paper_chroma']:4.0f} "
              f"head {h['running_title']:3d} num {h['numbering']:3d}  {s}")
    for s in notes:
        print(f"  NOTE {st[s]['margin_notes']:4d} lines  {s}")
