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
GLOSS_CACHE = ROOT / "synth" / "out" / "gloss_stats.json"
GLOSS_STATS_VERSION = 3   # 3 = measured with the fixes-1 extract() (fill_mask, keep-marks, lost_marks rejection)
REAL_MAIN_TYPES = ("DefaultLine",)   # glossed_real main column: main text only, no interlinear glosses
REAL_MIN_MARGIN = 150   # usable margin lines (lead's brief, 2026-12-01); also the raw-count pre-filter in gloss_stats()
REAL_MIN_MAIN = 100     # usable main DefaultLine lines
# blank-paper positions tried per crop for glossed_real grain (page.paper_bank `tries`; 12 elsewhere).
# St. Gallen crops are tight: 12 tries gave 12-19 patches, below page.py's 50; 200 gave 112-298.
REAL_GRAIN_TRIES = 200
# A book whose usable margin lines are mostly headword lists, not commentary, is not a real-gloss
# hand (Shardul, 2026-12-01). Measured share of usable margin lines that are mostly capitals
# (mostly_capitals()): Bamberg Class. 30 65.5% (e.g. 'SCABIO SCABO', 'IN SOR'), Cod. Sang. 18
# 0%, Cod. Sang. 863 0%. Any cut from 1% to 65% separates them; 30% leaves room for a
# commentary that has some capital lemmata or initials.
REAL_MAX_CAPS = 0.30


def zone_counts():
    """Count Latin lines per (shelfmark, CATMuS zone) across all downloaded files, in one pass."""
    c = collections.Counter()
    for f in glob.glob(str(PG.RAW / "*" / "*.parquet")):
        for r in pq.read_table(f, columns=["shelfmark", "region", "language"]).to_pylist():
            if r["language"] == "Latin":
                c[(r["shelfmark"], r["region"])] += 1
    return c


def count_patches(src, tries=12):
    """Most blank grain patches found at any of page.py's fallback sizes (24, 16, 12 px).

    page.build() falls back to smaller patches for tight crops, so eligibility must use the best
    size. Counting only the first size that yields any patch failed Mazarine 915 (3 at 24 px).
    `tries` must match what page.build() will use: 12, or REAL_GRAIN_TRIES for glossed_real.
    """
    best = 0
    for size in (24, 16, 12):
        try:
            best = max(best, len(PG.paper_bank(src, random.Random(0), size=size, min_patches=1, tries=tries)[1]))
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
        if e is None or PG.extra_writing(e["core"], e["band"], e["xh"]) or e["lost_faint"] > 0 or e["lost_marks"] > 0:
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


def usable(lines):
    """Run page.build() prepare()'s rejections on source lines; return [x-height, ink width, text] per usable line.

    Same three rejections as prepare(): no ink, extra writing, lost faint ink. So a count here is
    the number of lines a real-gloss page can actually draw from that pool. Used by measure_gloss().
    """
    out = []
    for l in lines:
        e = PG.extract(l["img"])
        if e is None or PG.extra_writing(e["core"], e["band"], e["xh"]) or e["lost_faint"] > 0 or e["lost_marks"] > 0:
            continue
        c = np.where(e["core"].any(0))[0]
        out.append([float(e["xh"]), int(c[-1] + 1 - c[0]), l["text"]])
    return out


def mostly_capitals(text):
    """True when more than 60% of a label's cased letters are upper case: a headword ('TVRBO'), not commentary.

    measure_gloss() uses it for the REAL_MAX_CAPS rule. It reads the exact CATMuS label. Medieval
    signs without case (ꝑ, ꝰ ...) are neither upper nor lower, so they are ignored.
    """
    letters = [ch for ch in text if ch.isalpha() and ch.lower() != ch.upper()]
    return bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) > 0.6


def measure_gloss(shelfmark):
    """Measure one candidate real-gloss codex: its main-text lines and its own margin commentary.

    Main = MainZone DefaultLine only. The interlinear glosses that CATMuS also files under MainZone
    are left out, as page.build() leaves them out of a glossed_real main column. Gloss = every
    MarginTextZone line. Every line is measured, not a sample: these books have at most ~2,300.
    Returns counts, usable counts, median x-heights, width percentiles [p20, p50, p80, p95] and the
    per-line [xh, width] lists, from which make_layout.build_layout() sizes the glossed_real columns
    and caps their rows. Called by gloss_stats().
    """
    main_src = PG.load_codex(shelfmark, line_types=REAL_MAIN_TYPES)
    gloss_src = PG.load_codex(shelfmark, regions=("MarginTextZone",))
    main, gloss = usable(main_src), usable(gloss_src)
    caps = sum(mostly_capitals(t) for _, _, t in gloss) / max(1, len(gloss))
    main, gloss = [[x, w] for x, w, _ in main], [[x, w] for x, w, _ in gloss]
    pct = lambda v, q: [float(x) for x in np.percentile(v, q)] if v else None
    return {"shelfmark": shelfmark, "version": GLOSS_STATS_VERSION,
            "main_lines": len(main_src), "main_usable": len(main),
            "main_xh": float(np.median([x for x, _ in main])) if main else None,
            "main_width_p": pct([w for _, w in main], [20, 50, 80, 95]),
            "gloss_lines": len(gloss_src), "gloss_usable": len(gloss),
            "gloss_xh": float(np.median([x for x, _ in gloss])) if gloss else None,
            "gloss_xh_p": pct([x for x, _ in gloss], [10, 90]),
            "gloss_width_p": pct([w for _, w in gloss], [20, 50, 80, 95]),
            "gloss_caps_frac": round(caps, 3),
            "grain_patches_main": count_patches(main_src),
            "grain_patches": count_patches(main_src + gloss_src, tries=REAL_GRAIN_TRIES),
            "main_xw": main, "gloss_xw": gloss}


def gloss_stats(st, refresh=False):
    """Return {shelfmark: measure_gloss() stats} for the real-gloss candidates, cached in GLOSS_CACHE.

    Candidates are train codices in `st` (the hand_stats cache) with at least REAL_MIN_MARGIN raw
    MarginTextZone lines, minus the locked test books. Usable <= raw, so no book below that can
    pass, and only these few (3 on 2026-12-01) are measured. Measuring takes minutes, mostly
    page.load_codex reading every parquet file. Read by make_layout, tests and the CLI below.
    """
    # GOTCHA: a cache from before GLOSS_STATS_VERSION lacks gloss_caps_frac and was measured with
    # the pre-fill_mask extract(); real_gloss_hands() would then return no book at all. So an
    # out-of-date cache is re-measured, never trusted.
    if GLOSS_CACHE.exists() and not refresh:
        gs = json.loads(GLOSS_CACHE.read_text())
        if gs and all(g.get("version") == GLOSS_STATS_VERSION for g in gs.values()):
            return gs
    lk = locked()
    out = {}
    for s in sorted(s for s, h in st.items() if h["margin_notes"] >= REAL_MIN_MARGIN and s not in lk):
        try:
            out[s] = measure_gloss(s)
        except SystemExit:
            continue  # load_codex refused it (not train, or not eligible_ink)
        print(json.dumps({k: v for k, v in out[s].items() if not k.endswith("_xw")}, ensure_ascii=False), flush=True)
    GLOSS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    GLOSS_CACHE.write_text(json.dumps(out, ensure_ascii=False))
    return out


def real_gloss_hands(st, gs):
    """Codices usable for a glossed_real page: a real glossed book whose margin commentary is ink.

    Rules (2026-12-01, lead's brief; counts measured with usable(), i.e. page.py's rejections):
    - split role train AND registry eligible_ink, checked here directly rather than trusted from
      the cache; never a locked OCR-JIT test book (BnF lat. 7499 is one, with 2,796 margin lines);
    - >= REAL_MIN_MARGIN usable margin lines and >= REAL_MIN_MAIN usable main (DefaultLine) lines;
    - paper chroma >= 10 and main x-height 18-60 px, as in eligible_hands();
    - >= 50 grain patches over main + margin crops at REAL_GRAIN_TRIES, which is what page.build()
      draws a glossed_real page's grain from (it exits below 50);
    - at most REAL_MAX_CAPS of the usable margin lines mostly capitals, so the margin is commentary
      and not a headword list. This rule excludes Bamberg Class. 30 (Shardul, 2026-12-01).
    No line-width consistency rule: gloss columns are ragged by design, and main DefaultLine widths
    are already consistent once interlinear lines are out (p20 >= 0.86 p80 in all three candidates).
    """
    import csv
    role = json.load(open(ROOT / "split" / "split.json"))["role"]
    ink = {r["shelfmark"]: r.get("eligible_ink") == "1" for r in csv.DictReader(open(ROOT / "registry" / "books.csv", encoding="utf-8"))}
    lk = locked()
    out = []
    for s, g in gs.items():
        h = st.get(s)
        if s in lk or role.get(s) != "train" or not ink.get(s) or not h or not g["main_xh"]:
            continue
        if (g["gloss_usable"] >= REAL_MIN_MARGIN and g["main_usable"] >= REAL_MIN_MAIN and (h["paper_chroma"] or 0) >= 10
                and 18 <= g["main_xh"] <= 60 and g["grain_patches"] >= 50
                and g.get("gloss_caps_frac", 1.0) <= REAL_MAX_CAPS):  # a cache without the field fails closed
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
    if "--gloss" in sys.argv:  # real glossed books for the glossed_real kind (measures ~3 books if uncached)
        gs = gloss_stats(st, refresh="--refresh-gloss" in sys.argv)
        real = real_gloss_hands(st, gs)
        for s, g in sorted(gs.items()):
            print(f"  {'REAL_GLOSS' if s in real else 'rejected  '} main {g['main_usable']:4d}/{g['main_lines']:4d} "
                  f"margin {g['gloss_usable']:4d}/{g['gloss_lines']:4d} xh {g['main_xh']:.0f}/{g['gloss_xh']:.0f} "
                  f"grain {g['grain_patches']:3d} (main only {g['grain_patches_main']:3d}) "
                  f"capitals {g.get('gloss_caps_frac', float('nan')):.1%}  {s}")
