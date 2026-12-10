"""Build one synthetic manuscript page from real scribal ink, with an exact per-line answer key.

This is the restart's page generator: real CATMuS lines from ONE train-split codex are placed
whole into a measured layout on new parchment, and the page JSON records each line's exact
diplomatic label, source line id, box, region, role and reading order. It reads split/split.json
(role gate), data/raw/catmus_medieval (ink + labels) and synth/layouts/<name>.json (geometry),
and writes synth/out/<page>.png + <page>.json.

How it differs from synth/legacy/gen.py. These are the fixes from Shardul's blind test of
2026-12-01, memory: realism-blind-test.
- Ink transfer is a ratio: source pixel / source far paper, multiplied onto the new paper. Only
  the ink and a 2 px fringe are copied. There is no alpha floor, blur or darkening exponent, so
  pinholes, chipped edges and the ink's own tone survive.
- The wide ink shadow is recreated page-wide from the codex's MEASURED shadow profile
  (brightness vs distance from ink), not copied. Source paper is never pasted, so no crop
  rectangle can show.
- Grain is real: high-passed blank paper from this codex's own crops, added after all smoothing.
- Ruling is a smooth sub-pixel wave of under 1.5 px with varying pressure, drawn anti-aliased.

GOTCHA, the locked rules this file must keep:
- a label is the exact source text;
- lines are placed whole and never stretched, squeezed or joined;
- a main or gloss line that does not fit is skipped. Only margin-note blocks (cut=True) may cut a
  line, and only at a verified space (legacy cutter), keeping the exact label substring for each
  piece (143 of 1,000 note lines in run2);
- a line whose crop holds writing not in its label is rejected;
- ink comes only from books split.json marks "train".
Breaking any of these makes the labels wrong while the page still looks fine.
"""

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth" / "legacy"))
import cutter as LC  # noqa: E402  locked verified-space cut rule, byte-for-byte from backup
import ink as LI  # noqa: E402  the alpha map the cut rule was validated on
RAW = ROOT / "data" / "raw" / "catmus_medieval"
SPLIT = ROOT / "split" / "split.json"
OUTDIR = ROOT / "synth" / "out"


# ---------------------------------------------------------------- source lines

def load_codex(shelfmark, regions=("MainZone",), line_types=None):
    """Return the lines of one TRAIN codex in the given CATMuS zones as dicts (line_id, text, img).

    Refuses any codex the split does not mark train, and any codex the registry does not mark
    eligible_ink (the 22 locked OCR-JIT test books). This is the single place that enforces
    "synthetic pages may use train-book ink only".
    `line_types` (e.g. ("DefaultLine",)) keeps only those CATMuS line types; None keeps all, which
    is what every caller except the glossed_real main pool uses.
    GOTCHA: in glossed books CATMuS files the interlinear glosses under MainZone (Cod. Sang. 18:
    93 of 230 MainZone lines are InterlinearLine). A main column that must hold only the main
    text has to filter them out here, or gloss words get the role "main".
    """
    role = json.load(open(SPLIT))["role"].get(shelfmark)
    if role != "train":
        sys.exit(f"refusing ink from {shelfmark!r}: split role is {role!r}, not 'train'")
    import csv
    ink_ok = {r["shelfmark"]: r.get("eligible_ink") == "1" for r in csv.DictReader(open(ROOT / "registry" / "books.csv", encoding="utf-8"))}
    if not ink_ok.get(shelfmark):
        sys.exit(f"refusing ink from {shelfmark!r}: registry eligible_ink is not 1 (locked OCR-JIT test book or excluded)")
    out = []
    for f in sorted(glob.glob(str(RAW / "*" / "*.parquet"))):
        rel = str(Path(f).relative_to(RAW))
        t = pq.read_table(f, columns=["text", "im", "shelfmark", "region", "language", "line_type"]).to_pylist()
        for i, r in enumerate(t):
            if r["shelfmark"] == shelfmark and r["region"] in regions and r["language"] == "Latin" \
                    and (line_types is None or r["line_type"] in line_types):
                img = cv2.imdecode(np.frombuffer(r["im"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                out.append({"line_id": f"{rel}#{i}", "text": r["text"], "img": img, "line_type": r["line_type"]})
    return out


def pad_mask(img):
    """Mask of CATMuS polygon fill: near-black regions that touch the crop border, grown 3 px."""
    dark = img.max(axis=2) <= 18
    lab, _ = ndi.label(dark)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    m = np.isin(lab, list(border)) if border else np.zeros(dark.shape, bool)
    return cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


def fill_mask(img):
    """pad_mask() plus the CATMuS polygon fill that does NOT touch the crop border, grown 3 px.

    extract() uses this so interior fill is never copied as ink. A near-black (<= 18) component
    away from the border is fill when it is solid synthetic black: >= 20 px, >= 3 px tall, and
    >= 20% of it at max channel <= 4. Polygon fill is pure black before JPEG; scanned ink is not.
    On 1,278 such components in 60 Saint-Omer 716 lines (real ink that dark), the largest share
    was 0.056; fill in Sang. 863 is mostly > 0.8.
    GOTCHA: 1-2 px tall runs (the polygon-edge hairlines crossing DivaHisDB crops) are NOT masked.
    A first version masked them; the 7 px dilation then cut through every ascender the hairline
    crossed, and the cut-off tops were removed as "neighbour fragments" (Sang. 863 'd', 'b', 'l',
    2026-12-01). The hairline stays copied, as reported. Components under 20 px are not masked
    either: Saint-Omer's strokes hold 5-9 px blobs that are 20-40% pure black.
    Only extract() uses this; paper_bank() and shadow_profile() keep pad_mask() (their ink tests
    already reject fill), so pages built from fill-free crops are unchanged.
    """
    mx = img.max(axis=2)
    lab, _ = ndi.label(mx <= 18)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    m = np.isin(lab, list(border)) if border else np.zeros(mx.shape, bool)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None or i in border:
            continue
        comp = lab[sl] == i
        a = int(comp.sum())
        if a >= 20 and (sl[0].stop - sl[0].start) >= 3 and (mx[sl][comp] <= 4).mean() >= 0.2:
            m[sl] |= comp
    return cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


def far_paper(f, pad, dist=16):
    """Median colour of paper more than `dist` px from any ink and outside the polygon fill.

    This is the paper level the shadow fades into. extract() divides by it, and paper_bank() uses
    it as the leaf colour, so ink and leaf agree. Falls back to the 85th percentile of non-ink
    paper when a crop has too little far paper.
    """
    g = f.mean(axis=2)
    ok = ~pad
    if not ok.any():
        return np.array([200, 200, 200], np.float32)
    inkm = g < 0.75 * np.median(g[ok])
    d = cv2.distanceTransform((~inkm).astype(np.uint8), cv2.DIST_L2, 3)
    far = ok & (d > dist)
    if far.sum() >= 500:
        return np.median(f[far], axis=0)
    return np.percentile(f[ok & ~inkm], 85, axis=0)


def extract(img):
    """Turn one source line crop into a transfer map and its geometry.

    Returns dict with:
    - ratio (HxWx3, <=1), the source divided by its own far-paper colour (never brightens: a ratio
      above 1 drew a pale glow around lines on 2026-12-01);
    - w (HxW, 0..1), where the ratio applies;
    - core (bool ink mask), xh (x-height px) and band (top, baseline).
    Returns None when the crop has too little ink. Fragments of neighbouring lines (components
    hugging the crop's top or bottom with their centre in the outer 22%) get w = 0, so they never
    reach the page.
    """
    h, wd = img.shape[:2]
    pad = fill_mask(img)  # border pad AND interior polygon fill (fixes-1: black ticks on Sang. 863 pages)
    f = img.astype(np.float32)
    med = np.median(f[~pad], axis=0) if (~pad).any() else np.array([200, 200, 200], np.float32)
    f2 = f.copy()
    f2[pad] = med
    # GOTCHA: divide by the crop's FAR paper (> 16 px from any ink), not a local median. Real ink
    # sits in a wide, gradual shadow: brightness climbs from 133 at 2 px to 159 at 16 px on
    # Saint-Omer (2026-12-01). A local median divides that shadow away. The "same line, before vs
    # after" test lost a third of the halo that way.
    ref = far_paper(f2, pad)
    bg = np.broadcast_to(ref, f2.shape)
    ratio = np.clip(f2 / np.maximum(bg, 1), 0, 1.0)
    # GOTCHA: ink = dark on the mean OR red rubric ink (low green, strongly red: B,G,R order).
    # Mean darkness alone missed red ink, so red neighbour fragments were never removed. The
    # darkest channel alone counted brown stains as ink and copied them as blocks (both 2026-12-01).
    dark = 1 - ratio.mean(axis=2)
    red = (ratio[..., 1] < 0.6) & (ratio[..., 2] - ratio[..., 1] > 0.3)
    strong = ((dark > 0.25) | red) & ~pad
    # Hysteresis (2026-12-01): faint ink (>= 12% dark) is ink when it TOUCHES strong ink. A single
    # 25% cut dropped the faint tails of strokes and attached abbreviation marks (seen on Munich
    # CLM 13027 and BnF lat. 7720 line ends), so labels claimed marks the page showed only partly.
    weak = (dark > 0.12) & ~pad
    nw, lw = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(nw, bool)
    keep[np.unique(lw[strong])] = True
    keep[0] = False
    core = keep[lw] | strong
    lab, n = ndi.label(core)
    if n == 0 or core.sum() < 200:
        return None
    padg = cv2.dilate(pad.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)

    def band_of(m):
        """(top, bottom) rows of the x-height band: the run around the densest row above 45% of its density."""
        prof = np.convolve(m.sum(1).astype(float), np.ones(3) / 3, "same")
        c = int(np.argmax(prof))
        on = prof > 0.45 * prof.max()
        t_, b_ = c, c
        while t_ > 0 and on[t_ - 1]:
            t_ -= 1
        while b_ < h - 1 and on[b_ + 1]:
            b_ += 1
        return t_, b_

    def mark_like(y0, y1, x0, x1, area, t_, b_, xh_, cols, writing_only):
        """True for a component that may be a mark of THIS line: mark-sized, over its letters, near its band.

        Window: within 1.5 x-heights above the x-band or 1.0 below it, columns within 0.5 x-height of
        this line's own letters, area <= 1.5 x-height^2. Thin strips along the crop's outer row
        (polygon-edge shadow) never count. writing_only=True also excludes specks (the lost_marks
        metric); the keep rule passes False, so i-dots and small marks are kept too.
        """
        pad_x = int(round(0.5 * xh_))
        over = cols[max(0, x0 - pad_x):x1 + pad_x].any()
        near = (t_ - y1) <= 1.5 * xh_ and (y0 - (b_ + 1)) <= 1.0 * xh_
        tiny = area < 0.05 * xh_ * xh_ or (y1 - y0) < 0.2 * xh_
        edge_strip = (y0 == 0 or y1 == h) and (y1 - y0) < 0.35 * xh_
        return area <= 1.5 * xh_ * xh_ and over and near and not edge_strip and not (writing_only and tiny)

    frags = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        y0, y1 = sl[0].start, sl[0].stop
        cy = (np.nonzero(comp)[0].mean() + y0)
        touches = y0 == 0 or y1 == h or padg[sl][comp].any()
        if touches and (cy < 0.22 * h or cy > 0.78 * h):
            frags.append((sl, comp))
        elif comp.sum() < 6:
            core[sl][comp] = False  # specks: dust, not writing
    # GOTCHA (fixes-1, Shardul's option c): a "neighbour fragment" that is mark-like is KEPT as ink.
    # The rule above also removed this line's own abbreviation marks wherever a tight polygon hugs
    # them (Sang. 863: macrons over moru, illa, neu, regu, 'qr' suspensions, about 59% of lines), so
    # labels claimed marks the page did not show. Kept fragments of the neighbouring line show as
    # clipped stroke tips, as in real CATMuS crops. Only larger edge-hugging pieces are removed.
    letters = core.copy()
    for sl, comp in frags:
        letters[sl][comp] = False
    t0, b0 = band_of(letters & strong) if (letters & strong).any() else band_of(core & strong)
    xh0 = b0 + 1 - t0
    cols0 = letters.any(0)
    dropped = np.zeros_like(core)
    dropped_boxes = []   # (y0, y1, x0, x1, area) of each neighbour-fragment removal, for lost_marks below
    for sl, comp in frags:
        y0, y1, x0, x1, area = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, int(comp.sum())
        if mark_like(y0, y1, x0, x1, area, t0, b0, xh0, cols0, writing_only=False):
            continue
        core[sl][comp] = False
        dropped[sl][comp] = True
        dropped_boxes.append((y0, y1, x0, x1, area))
    if dropped.any():
        # GOTCHA: removing a neighbour-line fragment's ink is not enough. Its shadow stayed in the
        # ratio and showed as a dark notch (under "Regnauit", 2026-12-01). Inpaint the ratio there
        # from its surroundings so the spot matches the paper around it.
        hole = cv2.dilate(dropped.astype(np.uint8), np.ones((7, 7), np.uint8))
        r8 = (np.clip(ratio, 0, 1) * 255).astype(np.uint8)
        ratio = cv2.inpaint(r8, hole, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
        ratio = np.minimum(ratio, 1.0)
    # GOTCHA: x-height and band come from STRONG ink only. The hysteresis core includes faint fringes
    # and inflated the measured x-height (Saint-Omer 37 -> 51 px), so most lines failed the size
    # check and pages came out nearly empty (label test, 2026-12-01).
    t, b = band_of(core & strong)
    xh = b + 1 - t
    # lost_marks: removed components that still look like this line's marks against the FINAL band
    # (writing-sized only). prepare() rejects a line with any, and the label test asserts none was
    # placed. It is ~0 by construction; it guards against the final band moving away from t0/b0.
    kept_cols = core.any(0)
    lost_marks = [bx for bx in dropped_boxes if mark_like(*bx, t, b, xh, kept_cols, writing_only=True)]
    # transfer zone: ink plus ~0.6 x-height around it (where the measured shadow lives), feathered
    r = max(6, int(round(0.6 * xh)))
    zone = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    w = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), r / 2.5)
    w = np.clip(w * 1.4, 0, 1)
    # fade out over 8 px before the polygon edge: the source paper there is ~5% darker than far
    # paper, and a hard stop would draw the CATMuS polygon outline onto the page
    w *= np.clip(cv2.distanceTransform((~pad).astype(np.uint8), cv2.DIST_L2, 3) / 8.0, 0, 1)
    # ...and before the crop's own rectangular border, which drew light boxes with straight edges
    yy, xx = np.mgrid[:h, :wd]
    w *= np.clip(np.minimum.reduce([yy, xx, h - 1 - yy, wd - 1 - xx]).astype(np.float32) / 8.0, 0, 1)
    # GOTCHA: the source page's own vertical bounding rules ("|" at line ends) are removed by SHAPE,
    # meaning components at least 65% of the crop tall and at most 0.25 x-height wide. The earlier
    # rule (drop faint ink in the outer 4% of the crop) also erased faint parts of first and last
    # letters, a label error (2026-12-01).
    lab3, n3 = ndi.label(core)
    for i, sl in enumerate(ndi.find_objects(lab3), 1):
        if sl is not None and (sl[0].stop - sl[0].start) >= 0.65 * h and (sl[1].stop - sl[1].start) <= max(2, 0.25 * xh):
            comp = lab3[sl] == i
            core[sl][comp] = False
            w[sl][comp] = 0
    if not core.any():
        return None  # every component was removed as neighbour fragment / rule: no ink left to place
    w = np.maximum(w, core.astype(np.float32))
    # GOTCHA: only the ink and a 2 px fringe are copied from the source (full at <=2 px, gone at
    # 3.5 px). The wide shadow is NOT copied; build() recreates it page-wide from the codex's
    # measured shadow profile. Copying source paper further out carried the crop's own darker,
    # stained paper. It ended at the crop's straight border and drew light boxes and brown blocks
    # (2026-12-01, several attempts).
    d = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    f = np.clip(1 - (d - 2) / 1.5, 0, 1)
    f = f * f * (3 - 2 * f)
    ratio = 1 - (1 - ratio) * f[..., None]
    w = np.maximum(w * (f > 0), core.astype(np.float32))
    # Faint-ink audit: ink that is visibly there (>= 12% darker than paper) but would NOT be copied,
    # because it lies outside the transfer zone. Neighbour-line fragments we removed on purpose,
    # and the 6 px next to the polygon edge, are excluded. If this ink belongs to the line, e.g. a
    # faint abbreviation stroke, the label claims a mark the page will not show. prepare() rejects
    # such lines. Show-through specks are caught the same way.
    faint = (dark > 0.12) & ~cv2.dilate(pad.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    faint &= ~cv2.dilate(dropped.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    lost = faint & (w < 0.05)
    nl, ll, st, _ = cv2.connectedComponentsWithStats(lost.astype(np.uint8))
    # a lost component counts when it is mark-sized (>= 15 px, about the smallest abbreviation dot at
    # x-height 25-45) and visibly inked (peak >= 20% dark), and it sits in the line's own band. Paper
    # grain specks (the Saint-Omer false alarms) are smaller and fainter.
    # Excluded, after inspecting flagged lines on Saint-Omer, Mazarine 915 and Egerton 3031 (2026-12-01):
    # - thin horizontal slivers (height <= 4 px, at least 3x wider than tall): pieces of the ruling;
    # - components touching the polygon fill or the crop edge: tips of neighbouring lines' letters;
    # - weak texture (mean darkness < 0.16): parchment grain.
    near_edge = cv2.dilate((pad | np.pad(np.ones((h - 2, wd - 2), bool), 1, constant_values=False) == 0).astype(np.uint8),
                           np.ones((5, 5), np.uint8)).astype(bool)
    big = []
    for i in range(1, nl):
        x_, y_, w_, h_, a_ = st[i]
        m = ll == i
        if a_ < 15 or dark[m].max() < 0.20 or dark[m].mean() < 0.16:
            continue
        if h_ <= 4 and w_ >= 3 * h_:
            continue
        if (m & near_edge).any():
            continue
        if t - 0.8 * xh <= y_ + h_ / 2 <= b + 0.5 * xh:
            big.append(i)
    return {"ratio": ratio, "w": w, "core": core, "xh": xh, "band": (t, b + 1),
            "lost_faint": len(big), "lost_faint_px": int(sum(st[i, cv2.CC_STAT_AREA] for i in big)),
            "lost_marks": len(lost_marks), "lost_mark_boxes": lost_marks}


def extra_writing(core, band, xh):
    """True when the crop holds writing that is not part of its own line (legacy lineqa rule, ported).

    Writing counts as floating when a component sits wholly above or below the x-height band.
    Reject if floating runs are wider than 2.6 x-heights or floating ink is over 6% of all ink.
    Single abbreviation marks are small and isolated and pass.
    """
    t, b = band
    lab, n = ndi.label(core)
    up, dn, fl = [], [], 0
    tot = core.sum() + 1e-6
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        area = (lab[sl] == i).sum()
        if area < 0.05 * xh * xh or (y1 - y0) < 0.2 * xh:
            continue
        if y1 <= t + 0.12 * xh:
            up.append((x0, x1)); fl += area
        elif y0 >= b - 0.12 * xh:
            dn.append((x0, x1)); fl += area

    def runs(iv):
        out = []
        for x0, x1 in sorted(iv):
            if out and x0 - out[-1][1] < 0.6 * xh:
                out[-1][1] = max(out[-1][1], x1)
            else:
                out.append([x0, x1])
        return [(q[1] - q[0]) / xh for q in out]
    return max(runs(up) + runs(dn) + [0]) > 2.6 or fl / tot > 0.06


# ---------------------------------------------------------------- parchment

def paper_bank(lines, rng, n=400, size=24, min_patches=50, tries=12):
    """Collect real blank-paper patches (ink- and pad-free) from this codex's crops.

    Returns (per-crop far-paper RGB array, list of high-passed patches). Each crop is from a real
    leaf, so its colour is one real page colour the leaf can take. The patches are the page's
    grain: this codex's own parchment and scan noise, not synthetic noise.
    `tries` = random positions tested per crop. 12 everywhere except glossed_real layouts
    (layout "grain_tries"): the St. Gallen crops hold 850-1,433 blank 12 px squares on a grid but
    12 tries found 12-19 patches, 200 tries 112-298 (3 seeds each, main + margin crops, 2026-12-01).
    """
    cols, patches = [], []
    for l in rng.sample(lines, min(len(lines), 300)):
        img = l["img"]
        pad = pad_mask(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # GOTCHA: a loose blank test (0.6 x median) let ruling bits and stroke edges into the patches.
        # Tiled across the leaf they showed as dashes and crosses everywhere (2026-12-01). The earlier
        # "grain too low" (0.71) was really the one-patch bug, so a strict test is fine.
        inkish = cv2.dilate((g < np.median(g[~pad]) * 0.82).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) if (~pad).any() else pad
        bad = pad | inkish
        # leaf colour = median paper of the crop (ink excluded). Clean-patch colour was ~22 levels
        # too bright, and far-paper colour ~8% too bright, once the shadow is laid on top.
        if (~bad).any():
            cols.append(np.median(img[~bad].astype(np.float32), axis=0))
        h, w = g.shape
        for _ in range(tries):
            if h <= size or w <= size:
                break
            y, x = rng.randrange(h - size), rng.randrange(w - size)
            if not bad[y:y + size, x:x + size].any():
                p = img[y:y + size, x:x + size].astype(np.float32)
                patches.append(p - cv2.GaussianBlur(p, (0, 0), 3))
                if len(patches) >= n:
                    break
    # GOTCHA: line crops are dense with ink, so blank squares are rare. At size=48 the first pages
    # (2026-12-01) tiled the whole leaf from ONE patch, a repeating weave. Fail loudly rather
    # than tile from a handful.
    # drop patches holding a streak: any pixel more than 4 sigma darker than the grain, or a row or
    # column whose mean is more than 2.5 sigma darker (a ruling fragment)
    if patches:
        sd = float(np.std(np.concatenate([p.ravel() for p in patches])))
        def clean(p):
            q = p.mean(axis=2)
            return q.min() > -4 * sd and q.mean(1).min() > -2.5 * sd / np.sqrt(q.shape[1]) * 4 and q.mean(0).min() > -2.5 * sd / np.sqrt(q.shape[0]) * 4
        patches = [p for p in patches if clean(p)]
    if len(patches) < min_patches:
        sys.exit(f"only {len(patches)} blank paper patches of {size}px in this codex (need {min_patches})")
    return np.array(cols), patches


def make_paper(H, W, base, patches, rng, mottle_std):
    """Paint the leaf: base colour, low-frequency mottle, then this codex's real grain on top.

    Grain is tiled from real patches with overlapping cosine windows, so no tile edge is visible.
    It is added last, so nothing smooths it away (the legacy wear.py:204 blur did).
    """
    g = np.random.default_rng(rng.randrange(1 << 30))
    m = np.zeros((H, W), np.float32)
    # no sigma-40 layer: with page-scale tone raised it made camouflage-like dark clouds (2026-12-01);
    # real Saint-Omer leaves vary smoothly at page scale
    for sigma, wgt in ((160, 0.55), (600, 0.45)):
        n = cv2.GaussianBlur(g.standard_normal((H // 8, W // 8)).astype(np.float32), (0, 0), sigma / 8)
        m += wgt * cv2.resize(n / (n.std() + 1e-6), (W, H), interpolation=cv2.INTER_CUBIC)
    m *= mottle_std / (m.std() + 1e-6)
    # broad scan/lighting gradient: real leaves vary ~14 grey levels at page scale (sigma-60
    # measure, f.20r/f.34r); blotches alone gave 4-5
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = (np.cos(ang) * (xx / W - 0.5) + np.sin(ang) * (yy / H - 0.5)) * rng.uniform(10, 20)
    P = np.broadcast_to(base, (H, W, 3)).astype(np.float32) * (1 + (m + grad)[..., None] / 150.0)
    s = patches[0].shape[0]
    step = s // 2
    win = np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)[..., None]
    grain = np.zeros((H + s, W + s, 3), np.float32)
    norm = np.zeros((H + s, W + s, 1), np.float32)
    # GOTCHA: tile positions are jittered off the 8 px grid. CATMuS crops are JPEGs, so each patch
    # carries 8x8 block edges, and a regular 24 px step lined them up into a visible woven pattern.
    for y0 in range(-s // 2, H, step):
        for x0 in range(-s // 2, W, step):
            y = min(max(0, y0 + rng.randrange(-5, 6)), H)
            x = min(max(0, x0 + rng.randrange(-5, 6)), W)
            p = patches[rng.randrange(len(patches))]
            if rng.random() < 0.5:
                p = p[:, ::-1]
            if rng.random() < 0.5:
                p = p[::-1]
            grain[y:y + s, x:x + s] += p * win
            norm[y:y + s, x:x + s] += win ** 2
    grain = grain[:H, :W] / np.sqrt(np.maximum(norm[:H, :W], 1e-6))
    return P, grain


def rule_line(P, centre, along, axis, rng, depth, sigma=1.1):
    """Darken P along one ruled line, in the measured style of Saint-Omer's lead ruling.

    Real rules measured on f.34r (2026-12-01, on our scale): ~17% darker than paper at the centre,
    ~2.6 px wide at half depth, granular (about 64% of rule pixels clearly dark), wobbling ~1 px.
    `centre` is the nominal y (horizontal) or x (vertical); `along` is the pixel range it runs over.
    The darkening is neutral grey (lead), equal on all channels.
    """
    a0, a1 = int(max(0, along[0])), int(min(P.shape[1] if axis == "h" else P.shape[0], along[1]))
    t = np.arange(a0, a1)
    n = len(t)
    if n < 10:
        return
    g = np.random.default_rng(rng.randrange(1 << 30))
    wave = rng.uniform(0.5, 1.2) * np.sin(2 * np.pi * t / rng.uniform(400, 1200) + rng.uniform(0, 6.28))
    drift = cv2.GaussianBlur(g.standard_normal((1, n)).astype(np.float32), (0, 0), 150).ravel()
    pos = centre + wave + 1.2 * drift / (np.abs(drift).max() + 1e-6) + rng.uniform(-0.5, 0.5) * (t - t[0]) / n
    press = cv2.GaussianBlur(g.random((1, n)).astype(np.float32), (0, 0), 80).ravel()
    press = 0.6 + 0.4 * (press - press.min()) / (np.ptp(press) + 1e-6)
    gaps = cv2.GaussianBlur(g.random((1, n)).astype(np.float32), (0, 0), 25).ravel()
    press[gaps < np.quantile(gaps, rng.uniform(0.02, 0.08))] = 0
    for k in range(-3, 4):
        idx = np.floor(pos).astype(int) + k
        dist = idx + 0.5 - pos
        # granular but never broken: a real lead rule is speckled, yet still a continuous line
        speck = 0.45 + 0.85 * np.clip(cv2.GaussianBlur(g.random((1, n)).astype(np.float32), (0, 0), 1.6).ravel() * 2.6 - 0.8, 0, 1.2)
        a = depth * press * speck * np.exp(-0.5 * (dist / sigma) ** 2)
        lim = P.shape[0] if axis == "h" else P.shape[1]
        ok = (idx >= 0) & (idx < lim)
        if axis == "h":
            P[idx[ok], t[ok]] *= (1 - a[ok, None])
        else:
            P[t[ok], idx[ok]] *= (1 - a[ok, None])


def draw_ruling(P, lay, rng, xh):
    """Rule the page in Saint-Omer 716's scheme, read off contrast-enhanced f.34r (2026-12-01).

    - one vertical rule on each side of every column, running the full leaf height;
    - a second vertical rule ~1.5 x-height further out on the two outer margins;
    - a horizontal rule under every text row plus one above the first, each running across the
      whole text block from the leftmost to the rightmost vertical rule (through the column gap);
    - text sits on its rule.
    Returns the rule positions for the page JSON.
    """
    H, W = P.shape[:2]
    depth = rng.uniform(0.13, 0.21)
    cols = lay["columns"]
    vs = []
    for col in cols:
        vs += [col["x0"] - 0.3 * xh, col["x1"] + 0.3 * xh]
    vs = [vs[0] - 1.5 * xh] + vs + [vs[-1] + 1.5 * xh]
    for v in vs:
        rule_line(P, v, (int(0.01 * H), int(0.99 * H)), "v", rng, depth * rng.uniform(0.85, 1.1))
    rows = sorted({round(y, 1) for col in cols for y in col["rows"]})
    pitch = float(np.median(np.diff(rows))) if len(rows) > 1 else 2.3 * xh
    rows = [rows[0] - pitch] + rows
    for y in rows:
        rule_line(P, y + 1, (vs[0] - 0.1 * xh, vs[-1] + 0.1 * xh), "h", rng, depth * rng.uniform(0.8, 1.1))
    return {"depth": round(depth, 3), "vertical": [round(v, 1) for v in vs], "horizontal_rows": len(rows)}


def shadow_profile(lines, rng, max_d=32, n=150):
    """Measure this codex's ink shadow: paper brightness vs distance from ink, as a factor of far paper.

    Returns prof (length max_d+1). prof[d] is the mean brightness at distance d px from the nearest
    ink, divided by the crop's far-paper brightness, averaged over n real crops. It is clamped to
    <= 1 and forced to 1 by max_d. build() applies it across the page from each pixel's distance to
    the page's ink, so the shadow is the codex's own and identical in shape everywhere.
    """
    acc, cnt = np.zeros(max_d + 1), np.zeros(max_d + 1)
    for l in rng.sample(lines, min(n, len(lines))):
        f = l["img"].astype(np.float32)
        pad = pad_mask(l["img"])
        ref = far_paper(f, pad).mean()
        g = f.mean(axis=2)
        ink = (g < 0.75 * ref) & ~pad
        d = np.round(cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)).astype(int)
        ok = ~pad & ~ink & (d <= max_d)
        np.add.at(acc, d[ok], g[ok] / ref)
        np.add.at(cnt, d[ok], 1)
    prof = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    first = int(np.argmax(cnt > 0))
    prof[:first] = prof[first]  # d=0 is the ink itself (no paper samples): use the first measured ring
    prof = np.nan_to_num(prof, nan=1.0)
    prof = np.maximum.accumulate(np.minimum(prof, 1.0))  # monotone: paper only brightens outward
    prof[-4:] = 1.0
    return prof


def page_colour(cols, rng):
    """Pick this page's leaf colour from the real per-crop colours of the codex (not their average).

    Shardul (2026-12-01): paper colour differs from page to page. Each crop comes from a real leaf,
    so a random crop's far-paper colour, blended 30% toward a second crop, is a colour this codex
    really has.
    """
    a, b = cols[rng.randrange(len(cols))], cols[rng.randrange(len(cols))]
    return 0.7 * a + 0.3 * b


def edge_tone(H, W, rng, strength, recto):
    """Multiplicative darkening toward the leaf edges: gutter and foot most, fore-edge a little.

    Weights are measured on real Saint-Omer rectos f.20r and f.34r (2026-12-01): gutter 9-10 and
    foot 11-12 grey levels darker than the centre, fore-edge 0-3, head none. So: gutter 1.0,
    foot 1.0, fore-edge 0.3, head 0. (The legacy weights had fore-edge strongest, which was
    backwards for this codex.) The border is wobbled by low-frequency noise so it is not a clean
    frame. Returns an HxW factor <= 1.
    """
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    fore = x if recto else 1 - x          # recto: fore-edge on the right (shared with blemishes)
    d = (0.3 * np.clip((fore - 0.85) / 0.15, 0, 1) ** 2 + 1.0 * np.clip((y - 0.85) / 0.15, 0, 1) ** 2
         + 1.0 * np.clip((0.15 - fore) / 0.15, 0, 1) ** 2)
    n = cv2.GaussianBlur(np.random.default_rng(rng.randrange(1 << 30)).standard_normal((H // 16, W // 16)).astype(np.float32), (0, 0), 6)
    n = cv2.resize(n / (n.std() + 1e-6), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(1 - strength * d * (1 + 0.35 * n), 0.6, 1).astype(np.float32)


def vary_ink(e, rng, cfg):
    """Return a copy of a line's ratio map with the small inconsistencies real writing has.

    Shardul (2026-12-01): the writing should be slightly uneven. Two effects; none moves or
    reshapes a stroke:
    - pen load: ink darkness drifts smoothly along the line (x0.88-1.08, mean 1), times a per-line factor;
    - chips: a few 1-2 px lighter specks, only inside strokes at least 5 px thick.
    GOTCHA: chips are confined to the 2 px-eroded interior of thick strokes and never fully remove
    ink (at most 85% lighter). Dots, hairlines and abbreviation marks are thinner than that and are
    never touched, so the label stays exact.
    """
    r = e["ratio"].copy()
    h, w = r.shape[:2]
    core = e["core"]
    dark = 1 - r
    g = np.random.default_rng(rng.randrange(1 << 30))
    drift = cv2.GaussianBlur(g.standard_normal((1, w)).astype(np.float32), (0, 0), rng.uniform(80, 220)).ravel()
    drift = 1.0 + 0.06 * drift / (np.abs(drift).max() + 1e-6)   # centred on 1: a 0.95 centre lightened ink overall
    load = np.clip(drift * rng.uniform(0.96, 1.03), 0.88, 1.08)[None, :, None]
    dark = dark * load
    interior = cv2.erode(core.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ys, xs = np.nonzero(interior)
    n = g.poisson(cfg.get("chips_per_1k", 0.03) * core.sum() / 1000) if len(ys) else 0
    for i in g.choice(len(ys), size=min(n, len(ys)), replace=False) if n else []:
        yy, xx = np.ogrid[:h, :w]
        rad = rng.uniform(0.7, 1.6)
        spot = np.exp(-((yy - ys[i]) ** 2 + (xx - xs[i]) ** 2) / (2 * rad ** 2))
        dark *= (1 - rng.uniform(0.45, 0.85) * spot * interior)[..., None]
    return np.clip(1 - dark, 0, 1)


def scan_dirt_bank(paths, scale, rng, size=256, n=60):
    """Real parchment surface texture from blank margins of full-page scans of this (train) codex.

    Procedural dirt read as smooth shadows, twice (2026-12-01). The real foot of a leaf is gritty
    grime plus light scuffs at 2-30 px. Each tile here is a blank, ink-free square from a library
    scan, as a ratio to its own sigma-40 blur (so ~1, carrying only the dirt and scuff structure),
    resized by `scale` to page pixels. Returns a list of HxWx3 float ratio tiles.
    GOTCHA: only blank paper is taken (no ink within 25 px), so no writing from the scan can reach a
    page. The scans must be of a train-split codex, like all page material.
    """
    tiles = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        leaf = cv2.GaussianBlur(g, (0, 0), 8) > 90
        ink = cv2.dilate((g < 0.72 * np.median(g[leaf])).astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool)
        bad = ink | ~leaf
        h, w = g.shape
        for _ in range(4000):
            y, x = rng.randrange(h - size), rng.randrange(w - size)
            if bad[y:y + size, x:x + size].any():
                continue
            t = im[y:y + size, x:x + size].astype(np.float32)
            r = t / np.maximum(cv2.GaussianBlur(t, (0, 0), 40), 1)
            k = int(round(size * scale))
            tiles.append(cv2.resize(r, (k, k), interpolation=cv2.INTER_LINEAR))
            if len(tiles) >= n // max(1, len(paths)) * (paths.index(p) + 1):
                break
    return tiles


def tile_field(H, W, tiles, rng):
    """Cover an HxW field with randomly flipped tiles, blended with overlapping cosine windows."""
    s = tiles[0].shape[0]
    step = s // 2
    win = np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)[..., None]
    acc = np.zeros((H + s, W + s, 3), np.float32)
    nrm = np.zeros((H + s, W + s, 1), np.float32)
    for y in range(0, H, step):
        for x in range(0, W, step):
            t = tiles[rng.randrange(len(tiles))] - 1.0
            if rng.random() < 0.5:
                t = t[:, ::-1]
            if rng.random() < 0.5:
                t = t[::-1]
            acc[y:y + s, x:x + s] += t * win
            nrm[y:y + s, x:x + s] += win ** 2
    return 1.0 + acc[:H, :W] / np.sqrt(np.maximum(nrm[:H, :W], 1e-6))


def blemishes(P, D, rng, H, W, recto, dirt=None):
    """Add slight random damage to the leaf: creases, water stains, edge and corner handling stains,
    dirt smudges, light parchment scuffs, foxing, ink spots and a thumb mark.

    Shardul (2026-12-01): pages should randomly show creases, super-slight ink stains, and other
    slight stains. All effects are multiplicative and small, so writing under them stays fully
    legible. D is the per-pixel distance (px) to the nearest placed ink.
    GOTCHA: ink spots are placed only where D >= 15 px, so a spot can never touch, join or hide a
    letter. That keeps every line label exact. Water stains, foxing and the thumb mark may overlap
    text, but are at most ~6% darker, so they never hide a stroke.
    Returns a list of what was added, for the page JSON.
    """
    g = np.random.default_rng(rng.randrange(1 << 30))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    log = []
    # tint(a, colour): blend toward `colour` (BGR, as a fraction of the paper) with weight a, so a=1
    # gives the stain colour itself. The first version scaled darkening by (1-colour) twice and
    # left ink spots at <=16% (invisible, 2026-12-01).
    tint = lambda a, col: (1 - np.asarray(a, np.float32)[..., None] * (1 - np.array(col, np.float32)[None, None]))

    def edge_pos(p_edge=0.75):
        # Shardul (2026-12-01): damage should thicken toward the edges, like a handled old leaf.
        # With p_edge, pick a side (foot 0.35, fore-edge 0.30, gutter 0.20, head 0.15) and an
        # exponential distance from it (scale 12% of the leaf); otherwise anywhere.
        if g.random() > p_edge:
            return g.uniform(0, W), g.uniform(0, H)
        side = g.choice(["foot", "fore", "gutter", "head"], p=[0.35, 0.30, 0.20, 0.15])
        d = min(g.exponential(0.12), 0.5)
        if side in ("foot", "head"):
            return g.uniform(0, W), (1 - d) * H if side == "foot" else d * H
        right = (side == "fore") == recto
        return ((1 - d) * W if right else d * W), g.uniform(0, H)

    # age gradient: a broad warm darkening that deepens toward the edges (about 35% of the way in),
    # under all the individual marks, so the centre stays the cleanest part of the leaf
    ex = np.minimum(xx / W, 1 - xx / W) / 0.35
    ey = np.minimum(yy / H, 1 - yy / H) / 0.35
    ramp = np.clip(1 - np.minimum(ex, ey), 0, 1) ** 1.6
    n0 = cv2.resize(cv2.GaussianBlur(g.standard_normal((H // 16, W // 16)).astype(np.float32), (0, 0), 4), (W, H))
    ramp = np.clip(ramp * (1 + 0.35 * n0 / (n0.std() + 1e-6)), 0, 1)
    age = g.uniform(0.07, 0.14)
    P *= tint(age * ramp, [0.70, 0.82, 0.93])
    log.append({"type": "age_gradient", "strength": round(float(age), 3)})

    # creases: 0-2 near-straight folds, a darker trough with a lighter ridge beside it
    # Shardul (2026-12-01): 3-6 creases per page, each with its own strength
    for _ in range(int(g.integers(3, 7))):
        if g.random() < 0.3:  # dog-ear near a corner
            cx, cy = (W if recto else 0) + g.uniform(-1, 1) * 0.02 * W, H * g.uniform(0.85, 1.0)
            ang = np.deg2rad(g.uniform(30, 60)) * (1 if recto else -1)
        else:
            cx, cy = edge_pos(0.65)
            ang = np.deg2rad(g.choice([0, 90]) + g.normal(0, 6))
        nx, ny = -np.sin(ang), np.cos(ang)
        wob = cv2.GaussianBlur(g.standard_normal((H // 16, W // 16)).astype(np.float32), (0, 0), 8)
        wob = cv2.resize(wob / (np.abs(wob).max() + 1e-6), (W, H)) * 3.0
        d = (xx - cx) * nx + (yy - cy) * ny + wob
        # Shardul (2026-12-01): creases must actually show. A dark trough with a bright ridge beside
        # it, plus soft relief shading on one side of the fold (the bend catches light differently).
        # A crease also slightly dirties along its line (grime collects in the fold).
        a = g.uniform(0.04, 0.13)
        side = np.sign(g.random() - 0.5)
        relief = 0.025 * np.tanh(side * d / 30.0) * np.exp(-np.abs(d) / 220.0)
        grime = np.exp(-0.5 * (d / 1.2) ** 2) * np.clip(0.6 + 0.4 * wob / 3.0, 0, 1)
        P *= (1 - a * np.exp(-0.5 * (d / 3.0) ** 2) + 0.55 * a * np.exp(-0.5 * ((d - 6 * side) / 3.5) ** 2)
              - relief - 0.06 * grime)[..., None]
        log.append({"type": "crease", "at": [round(float(cx)), round(float(cy))], "deg": round(float(np.rad2deg(ang)), 1)})

    # water stains: 0-2 irregular blobs, faint interior tint, slightly darker tide line
    # stains vary widely page to page (Shardul, 2026-12-01): 0-5 water stains
    for _ in range(int(g.integers(0, 6))):
        cx, cy = edge_pos()
        rx, ry = g.uniform(0.08, 0.25) * W, g.uniform(0.06, 0.2) * H
        n = cv2.GaussianBlur(g.standard_normal((H // 8, W // 8)).astype(np.float32), (0, 0), 6)
        n = cv2.resize(n / (n.std() + 1e-6), (W, H))
        # GOTCHA: take ONE connected blob, and its single boundary as the tide line. Thresholding the
        # noisy field directly drew its zero-contour all over the page, as topographic squiggles
        # (2026-12-01).
        field = 1 - np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) + 0.18 * n
        blob = (field > 0).astype(np.uint8)
        k, lab_, st, _ = cv2.connectedComponentsWithStats(blob)
        if k <= 1:
            continue
        blob = (lab_ == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        ring = cv2.dilate(blob, np.ones((5, 5), np.uint8)) - cv2.erode(blob, np.ones((5, 5), np.uint8))
        tide = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 2.0)
        tide /= tide.max() + 1e-6
        inside = cv2.GaussianBlur(blob.astype(np.float32), (0, 0), 10)
        a = g.uniform(0.15, 0.30) * inside + g.uniform(0.5, 0.85) * tide
        P *= tint(a, [0.78, 0.88, 0.95])
        log.append({"type": "water_stain", "at": [round(float(cx)), round(float(cy))], "r": [round(float(rx)), round(float(ry))]})

    # handling stains around the leaf: an irregular brownish band along the edges, strongest at
    # the foot and fore-edge. Plus darker blotches at the lower corners.
    fore = xx / W if recto else 1 - xx / W
    n = cv2.GaussianBlur(g.standard_normal((H // 8, W // 8)).astype(np.float32), (0, 0), 5)
    n = cv2.resize(n / (n.std() + 1e-6), (W, H))
    reach = g.uniform(0.025, 0.06)
    depth_in = np.minimum.reduce([
        (1 - fore) / (reach * 1.0), (1 - yy / H) / (reach * 1.2) * W / H,
        fore / (reach * 0.5), (yy / H) / (reach * 0.4) * W / H]) + 0.35 * n
    band = np.clip(1 - depth_in, 0, 1)
    # no tide line here: its noisy contour drew brown squiggles along the foot (2026-12-01), and the
    # real Saint-Omer foot has none, only gritty mottled dirt (see the dirt smudges below)
    a = g.uniform(0.18, 0.35) * band ** 1.5
    P *= tint(a, [0.62, 0.76, 0.90])
    log.append({"type": "edge_stain", "reach_frac": round(float(reach), 3)})
    for cxf in [c for c in (0.0, 1.0) if g.random() < 0.6]:
        cx, cy = cxf * W, H * g.uniform(0.95, 1.0)
        r = g.uniform(0.05, 0.12) * W
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))) * np.clip(0.75 + 0.35 * n, 0, 1.2)
        P *= tint(g.uniform(0.15, 0.30) * blob, [0.60, 0.72, 0.85])
        log.append({"type": "corner_stain", "at": [round(float(cx)), round(float(cy))]})

    # dirt smudges (Shardul's reference crop of a real Saint-Omer foot, 2026-12-01): soft grey-brown
    # patches with mottled texture, biased toward the lower half where hands touch the leaf
    # GOTCHA: the dirt must be GRITTY. The real foot is dark granular patches with structure at
    # 2-10 px. A smooth blob just read as a shadow (2026-12-01). Texture = fine noise thresholded
    # softly, so dirt collects in specks and clumps inside each patch.
    for _ in range(int(g.integers(2, 6))):
        cx, cy = edge_pos(0.8)
        rx, ry = g.uniform(0.06, 0.22) * W, g.uniform(0.03, 0.10) * H
        t1 = cv2.resize(cv2.GaussianBlur(g.standard_normal((H // 2, W // 2)).astype(np.float32), (0, 0), 1.5), (W, H))
        t2 = cv2.resize(cv2.GaussianBlur(g.standard_normal((H // 8, W // 8)).astype(np.float32), (0, 0), 2), (W, H))
        t3 = cv2.resize(cv2.GaussianBlur(g.standard_normal((H // 32, W // 32)).astype(np.float32), (0, 0), 2), (W, H))
        tex = 0.45 * t1 / (t1.std() + 1e-6) + 0.35 * t2 / (t2.std() + 1e-6) + 0.2 * t3 / (t3.std() + 1e-6)
        grit = np.clip((tex + 0.3) / 1.6, 0, 1) ** 1.5
        env = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        if dirt is not None:
            # real scan grime: amplify the real tile structure inside the patch, plus a light tone
            amp = g.uniform(1.6, 2.6)
            # cap brightening at +6%: at +25% the amplified tile drew a shiny pale patch (2026-12-01)
            P *= np.clip(1 + amp * env[..., None] * (dirt - 1), 0.6, 1.06)
            P *= tint(g.uniform(0.06, 0.12) * env * (0.5 + 0.5 * grit), [0.75, 0.78, 0.82])
        else:
            P *= tint(g.uniform(0.18, 0.32) * env * grit, [0.72, 0.76, 0.80])
        log.append({"type": "dirt_smudge", "at": [round(float(cx)), round(float(cy))]})

    # parchment scuffs / veins (same reference): thin LIGHTER streaks, wavy, mostly near-horizontal,
    # in 1-3 clusters, sometimes branching, each with a faint darker edge where the surface lifts.
    # Never brightens ink (masked where D < 2), so no stroke is thinned.
    light = np.zeros((H, W), np.uint8)
    dark = np.zeros((H, W), np.uint8)
    for _ in range(int(g.integers(1, 4))):
        ccx, ccy = g.uniform(0.05, 0.95) * W, H * (0.3 + 0.7 * g.random() ** 0.7)
        todo = [(ccx + g.normal(0, 0.08 * W), ccy + g.normal(0, 0.04 * H), g.normal(0, 0.45), g.uniform(80, 500))
                for _ in range(int(g.integers(5, 20)))]
        while todo:
            x, y, ang, length = todo.pop()
            pts = []
            for _step in range(int(length / 3)):
                ang += g.normal(0, 0.05)
                x, y = x + 3 * np.cos(ang), y + 3 * np.sin(ang)
                pts.append((x, y))
                if g.random() < 0.004 and len(todo) < 40:  # occasional branch
                    todo.append((x, y, ang + g.choice([-1, 1]) * g.uniform(0.3, 0.8), length * g.uniform(0.2, 0.5)))
            if len(pts) < 3:
                continue
            arr = np.array(pts, np.float32)
            for i in range(0, len(arr) - 1, 6):  # segments of varying strength
                seg = np.round(arr[i:i + 7] * 4).astype(np.int32).reshape(-1, 1, 2)
                v = int(g.uniform(80, 255))
                cv2.polylines(light, [seg], False, v, thickness=int(g.choice([1, 1, 2])), lineType=cv2.LINE_AA, shift=2)
                cv2.polylines(dark, [seg + np.array([0, 6], np.int32)], False, v // 3, 1, cv2.LINE_AA, shift=2)
    if light.any():
        lm = cv2.GaussianBlur(light.astype(np.float32) / 255, (0, 0), 0.7) * (D >= 2)
        dm = cv2.GaussianBlur(dark.astype(np.float32) / 255, (0, 0), 0.9) * (D >= 2)
        a = g.uniform(0.07, 0.14)
        P *= (1 + a * lm - 0.35 * a * dm)[..., None]
        log.append({"type": "scuffs", "strength": round(float(a), 3)})

    # foxing: small brown age spots, sometimes clustered
    nf = int(g.integers(0, 60))
    centre = edge_pos()
    for i in range(nf):
        if g.random() < 0.5:
            x, y = centre[0] + g.normal(0, 0.08 * W), centre[1] + g.normal(0, 0.08 * H)
        else:
            x, y = edge_pos(0.6)
        if not (0 <= x < W and 0 <= y < H) or D[int(y), int(x)] < 3:
            continue
        r = g.uniform(1.5, 7)
        x0, x1, y0, y1 = int(max(0, x - 4 * r)), int(min(W, x + 4 * r)), int(max(0, y - 4 * r)), int(min(H, y + 4 * r))
        sp = np.exp(-(((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / (2 * r * r)))
        P[y0:y1, x0:x1] *= tint(g.uniform(0.25, 0.55) * sp, [0.55, 0.72, 0.90])
    log.append({"type": "foxing", "spots": nf})

    # ink spots: 0-4 tiny dots/specks, only far from writing
    far = np.argwhere(D >= 15)
    for _ in range(int(g.integers(0, 5)) if len(far) else 0):
        y, x = far[g.integers(len(far))]
        for _k in range(int(g.integers(1, 4))):  # a dot, sometimes with a small splatter
            px, py = x + g.normal(0, 4), y + g.normal(0, 4)
            r = g.uniform(0.8, 2.5)
            x0, x1, y0, y1 = int(max(0, px - 4 * r)), int(min(W, px + 4 * r)), int(max(0, py - 4 * r)), int(min(H, py + 4 * r))
            sp = np.exp(-(((xx[y0:y1, x0:x1] - px) ** 2 + (yy[y0:y1, x0:x1] - py) ** 2) / (2 * r * r)))
            sp *= D[y0:y1, x0:x1] >= 12          # never closer than 12 px to a letter
            P[y0:y1, x0:x1] *= tint(g.uniform(0.45, 0.75) * sp, [0.18, 0.18, 0.22])
        log.append({"type": "ink_spot", "at": [int(x), int(y)]})

    # thumb mark near the lower outer corner (half the pages)
    if g.random() < 0.5:
        cx = (W * g.uniform(0.86, 0.97)) if recto else (W * g.uniform(0.03, 0.14))
        cy = H * g.uniform(0.85, 0.97)
        n = cv2.GaussianBlur(g.standard_normal((H // 4, W // 4)).astype(np.float32), (0, 0), 3)
        n = cv2.resize(n / (n.std() + 1e-6), (W, H))
        blob = np.exp(-(((xx - cx) / (0.05 * W)) ** 2 + ((yy - cy) / (0.04 * H)) ** 2)) * np.clip(0.7 + 0.3 * n, 0, 1)
        P *= tint(g.uniform(0.25, 0.45) * blob, [0.82, 0.86, 0.90])
        log.append({"type": "thumb_mark", "at": [round(float(cx)), round(float(cy))]})
    return log


# ---------------------------------------------------------------- compose

def line_pieces(l, e, block_w, scale, fill_min):
    """Yield the pieces of one source line that fit a block row, cutting only at verified spaces.

    The cut rule is synth/legacy/cutter.py, unchanged (v5 locked rule). A space is cuttable only if
    the blank-column gaps match the spaces in the label one to one, sit where the text predicts,
    and every piece's width share matches its character share within +-20%. Pieces are maximal
    runs of whole words that fit `block_w` at `scale`. Each yields
    (label, (char0, char1), px0, px1); the label is the exact substring text[char0:char1].
    A line whose spaces cannot be verified is used only whole, and only if it fits.
    GOTCHA: pieces below fill_min of the row are dropped, never stretched.
    """
    t = l["text"]
    ws = LC.word_spans(t)
    a = LI.extract(l["img"])
    tb = LI.core_band(a)
    g = LC.gaps(a, t, max(1, tb[1] - tb[0])) if len(ws) > 1 else None
    W0 = a.shape[1]
    cols = np.where(e["core"].any(0))[0]
    if len(cols) == 0:
        return
    if g is None:
        x0, x1 = cols[0], cols[-1] + 1
        if (x1 - x0) * scale <= block_w and (x1 - x0) * scale >= fill_min * block_w:
            yield t.strip(), (ws[0][0], ws[-1][1]), 0, W0
        return
    i0 = 0
    while i0 < len(ws):
        best = None
        for i1 in range(i0 + 1, len(ws) + 1):
            ok, px0, px1 = LC.piece_ok(a, t, g, i0, i1)
            ink_c = cols[(cols >= px0) & (cols < px1)]
            if len(ink_c) == 0:
                continue
            wpx = (ink_c[-1] + 1 - ink_c[0]) * scale
            if wpx > block_w:
                break
            if ok:
                best = (i1, px0, px1, wpx)
        if best is None:
            return  # a single word does not fit, or no verified piece: abandon the rest of the line
        i1, px0, px1, wpx = best
        if wpx >= fill_min * block_w:
            yield t[ws[i0][0]:ws[i1 - 1][1]], (ws[i0][0], ws[i1 - 1][1]), px0, px1
        i0 = i1


def slice_scale(e, px0, px1, s):
    """Cut an extract() result to crop columns [px0, px1) and scale it uniformly by s.

    Uniform scaling only, both axes by the same factor, so letter shapes are never squeezed or
    warped. Ratio and weight are area-resampled; the ink mask is re-thresholded at 0.5.
    """
    sl = np.s_[:, px0:px1]
    r, w, c = e["ratio"][sl], e["w"][sl], e["core"][sl].astype(np.float32)
    if abs(s - 1) > 1e-3:
        h, wd = r.shape[:2]
        size = (max(1, int(round(wd * s))), max(1, int(round(h * s))))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        r, w, c = cv2.resize(r, size, interpolation=interp), cv2.resize(w, size, interpolation=interp), cv2.resize(c, size, interpolation=interp)
    return {"ratio": np.clip(r, 0, 1), "w": np.clip(w, 0, 1), "core": c > 0.5,
            "band": (e["band"][0] * s, e["band"][1] * s), "xh": e["xh"] * s}


def columns_to_blocks(lay):
    """Older layouts list only main "columns". Turn them into blocks of role main at the layout xh."""
    return [{"id": c["id"], "role": "main", "codex": "main", "x0": c["x0"], "x1": c["x1"], "rows": c["rows"],
             "xh": lay["xh"], "scale_range": [1.0, 1.0], "xh_tol": [0.85, 1.15], "fill_min": 0.90,
             "cut": False} for c in lay["columns"]]


def build(layout, seed):
    """Compose one page from a layout file and return (image uint8, record dict).

    The layout lists blocks IN READING ORDER: main columns, gloss blocks, then optional margin-note
    slots. Each block has a role, a codex key, x-range, baselines and x-height. Rows are filled from
    the block's codex with whole lines or verified-space pieces, uniformly scaled to the block's
    x-height. The record holds every line's exact label, source span, box, region, role and global
    reading index. It also holds region boxes, the reading order of regions, and note->line links.
    """
    rng = random.Random(seed)
    lay = layout if isinstance(layout, dict) else json.load(open(layout))
    shelf = lay["main_codex"]
    src = load_codex(shelf, line_types=lay.get("main_line_types"))  # only glossed_real layouts set this
    # GOTCHA: CATMuS files some interlinear glosses under MainZone (2026-12-01: Le Havre 6, BnF lat. 17226 3,
    # Saint-Omer 1 among the eligible hands). Placed in a text column they would be labelled role "main".
    # HeadingLine (rubrics/headings in the column) is legitimate main text and stays.
    src = [l for l in src if not (l.get("line_type") or "").startswith("InterlinearLine")]
    rng.shuffle(src)
    needed = {b["codex"] for b in (lay.get("blocks") or [])}
    # "gloss" = this codex's own MarginTextZone lines: its real commentary, for glossed_real layouts.
    # The plain "glossed" kind takes its gloss from the "main" pool instead, so it never loads this.
    gloss_src = load_codex(shelf, regions=("MarginTextZone",)) if "gloss" in needed else []
    # tight crops (e.g. Mazarine 915: 3 blank 24 px squares) fall back to smaller grain patches; the
    # grain stays this codex's own rather than borrowed from another codex. glossed_real also takes
    # grain from its margin crops (same codex, same leaves); other layouts are unchanged.
    for size in (24, 16, 12):
        try:
            cols, patches = paper_bank(src + gloss_src, rng, size=size, tries=lay.get("grain_tries", 12))
            break
        except SystemExit:
            if size == 12:
                raise
    prof = shadow_profile(src, rng)
    base = page_colour(cols, rng)
    # CATMuS crops of a codex are lighter and less yellow than the library's full-page scans of it.
    # Saint-Omer: crops (168,155,127) vs 4 IIIF rectos (158-162,144-150,111-121), RGB. The layout
    # carries the measured per-channel factor (BGR), so the leaf matches the real scans.
    base = base * np.array(lay.get("paper_calibration_bgr", [1.0, 1.0, 1.0]), np.float32)
    # per-page parchment tone (Shardul, 2026-12-01: "various different colours"). warmth moves along
    # cream <-> brown (blue down, red slightly up); tone darkens or lightens the whole leaf; grey pulls
    # toward neutral. The ranges keep every leaf a plausible parchment colour, never white or tinted.
    warmth, tone, grey = rng.uniform(-1, 1), rng.uniform(0.90, 1.05), rng.uniform(0, 0.25)
    tint = np.array([1 - 0.07 * warmth, 1 - 0.015 * warmth, 1 + 0.03 * warmth], np.float32) * tone
    base = np.clip(base * tint, 0, 255)
    base = (1 - grey) * base + grey * base.mean()
    cfg = {"halo_gain": lay.get("halo_gain", 1.00), "grain_gain": lay.get("grain_gain", 1.15),
           "chips_per_1k": lay.get("chips_per_1k", 0.03), "edge_tone": lay.get("edge_tone", 0.15)}
    H, W = lay["size"][1], lay["size"][0]
    P, grain = make_paper(H, W, base, patches, rng, lay.get("mottle_std", 4.0))
    recto = rng.random() < 0.5
    blocks = [dict(b) for b in (lay.get("blocks") or columns_to_blocks(lay))]
    if lay.get("blocks") and not recto:
        # layouts are written for a recto (gutter left). On a verso the gutter is on the right: shift
        # the text block as a whole (which keeps left-to-right column order, so reading order still
        # holds), and mirror outer-corner items such as the page number.
        body = [b for b in blocks if not b.get("outer")]
        tx0, tx1 = min(b["x0"] for b in body), max(b["x1"] for b in body)
        dx = W - tx1 - tx0
        for b in blocks:
            if b.get("outer"):
                b["x0"], b["x1"] = W - b["x1"], W - b["x0"]
                b["align"] = {"right": "left", "left": "right"}.get(b.get("align", "left"), "center")
            else:
                b["x0"], b["x1"] = b["x0"] + dx, b["x1"] + dx
    def prepare(lines):
        """Extract every source line once; drop lines with no ink or with writing outside their label.

        Returns (pool list, counts). Blocks take the first pool line that fits and REMOVE it, so a
        line too wide or narrow for one block stays available to the others, and is never used twice.
        """
        pool, cnt = [], {"no_ink": 0, "extra_writing": 0, "lost_faint_ink": 0}
        for l in lines:
            e = extract(l["img"])
            if e is None:
                cnt["no_ink"] += 1
            elif extra_writing(e["core"], e["band"], e["xh"]):
                cnt["extra_writing"] += 1
            elif e["lost_faint"] > 0:
                # GOTCHA: a separate faint mark in the line's band would not be copied, so the label
                # could claim it. Rejected outright. The probe still has false positives (ruling bits,
                # stains), but losing a good line costs only volume, while keeping a bad one costs a wrong label.
                cnt["lost_faint_ink"] += 1
            elif e["lost_marks"] > 0:
                cnt["lost_marks"] = cnt.get("lost_marks", 0) + 1   # a removed piece may be a mark the label needs
            else:
                c = np.where(e["core"].any(0))[0]
                pool.append({"l": l, "e": e, "w": int(c[-1] + 1 - c[0])})
        return pool, cnt
    pools, counts = {}, {}
    pools["main"], counts["main"] = prepare(src)
    for key, zone in (("head", "RunningTitleZone"), ("number", "NumberingZone")):
        if key in needed:
            zl = load_codex(shelf, regions=(zone,))
            rng.shuffle(zl)
            pools[key], counts[key] = prepare(zl)
    if "gloss" in needed:
        rng.shuffle(gloss_src)
        pools["gloss"], counts["gloss"] = prepare(gloss_src)
    if lay.get("note_codex"):
        notes_src = load_codex(lay["note_codex"], regions=("MarginTextZone",))
        rng.shuffle(notes_src)
        pools["note"], counts["note"] = prepare(notes_src)
    paper_tone = {"warmth": round(warmth, 3), "tone": round(tone, 3), "grey": round(grey, 3)}
    rec = {"page": lay["name"], "generator": "synth/page.py", "seed": seed, "layout": lay["name"], "paper_tone": paper_tone,
           "layout_source": lay["source"], "main_codex": shelf, "note_codex": lay.get("note_codex"),
           "size": [W, H], "recto": recto, "paper_rgb": [round(float(v), 1) for v in base],
           "regions": {}, "region_order": [], "links": [], "lines": [],
           "source_rejected": None, "unused_in_pool": None}
    Wmap = np.zeros((H, W), np.float32)
    Ink = np.zeros((H, W), bool)
    rec["ruling"] = draw_ruling(P, {"columns": [b for b in blocks if b["role"] in ("main", "gloss")]}, rng, lay["xh"]) \
        if not lay.get("blocks") else draw_block_ruling(P, blocks, rng)
    reading = 0

    def geometry(e2, x0, x1, base_y, align):
        """Where place() will put e2: (top, left, ink box). Pure arithmetic, nothing is drawn.

        fill() uses the box to refuse a line that would run into an existing region before any
        ink or rng draw happens; place() uses the same numbers, so planned and placed boxes match.
        """
        c = np.where(e2["core"].any(0))[0]
        ink_w = c[-1] + 1 - c[0]
        x_left = {"left": x0, "center": (x0 + x1 - ink_w) / 2, "right": x1 - ink_w}[align]
        top = int(round(base_y - e2["band"][1]))
        left = int(round(x_left - c[0]))
        ys, xs = np.nonzero(e2["core"])
        return top, left, [int(left + xs.min()), int(top + ys.min()), int(left + xs.max() + 1), int(top + ys.max() + 1)]

    def clear(box, gap):
        """True when box, grown by gap px on every side, meets no region already recorded on the page."""
        g = {"_new": {"box": [box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap]}}
        return not any(region_overlaps(dict(g, r=r)) for r in rec["regions"].values())

    def union(placed, box):
        """Bounding box of `box` and the boxes of the line records already placed in this block."""
        bs = [p["box"] for p in placed] + [box]
        return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]

    def place(e2, x0, x1, base_y, align="left"):
        """Put a sliced/scaled ink map on the page, aligned in [x0, x1] (left/center/right); return its box."""
        nonlocal P
        top, left, _ = geometry(e2, x0, x1, base_y, align)
        h, w = e2["w"].shape
        ya, xa, yb, xb = max(0, top), max(0, left), min(H, top + h), min(W, left + w)
        if yb <= ya or xb <= xa:
            return None
        wm = e2["w"][ya - top:yb - top, xa - left:xb - left, None]
        rt = vary_ink(e2, rng, cfg)[ya - top:yb - top, xa - left:xb - left]
        P[ya:yb, xa:xb] *= 1 - wm * (1 - rt)
        Wmap[ya:yb, xa:xb] = np.maximum(Wmap[ya:yb, xa:xb], wm[..., 0])
        Ink[ya:yb, xa:xb] |= e2["core"][ya - top:yb - top, xa - left:xb - left]
        ys, xs = np.nonzero(e2["core"])
        return [int(left + xs.min()), int(top + ys.min()), int(left + xs.max() + 1), int(top + ys.max() + 1)]

    def fits(block, c, bw, n_short, n_done):
        """Return (scale, pieces) if candidate c can fill one row of block, else None."""
        e, l = c["e"], c["l"]
        smin, smax = block.get("scale_range", [1.0, 1.0])
        if smin == smax == 1.0:
            # scale_range [1, 1] = native size, only if x-height is within xh_tol of the block's
            lo, hi = block.get("xh_tol", [0.85, 1.15])
            s = 1.0
            if not lo <= e["xh"] / block["xh"] <= hi:
                return None
        else:
            s = block["xh"] / e["xh"]            # uniform scale to the block x-height
            if not smin <= s <= smax:
                return None
        if block.get("cut", False):
            pieces = list(line_pieces(l, e, bw, s, block.get("fill_min", 0.75)))
            return (s, pieces) if pieces else None
        wpx = c["w"] * s
        if wpx > bw:
            return None
        # justified block: >= fill_min of the row, except a paragraph end (text ends in . ; :),
        # and those at most 1 in 8 rows, as on the real codex
        if wpx < block.get("fill_min", 0.9) * bw:
            if not (l["text"].rstrip()[-1:] in ".;:" and n_short < 0.125 * (n_done + 1)):
                return None
        return s, [(l["text"], (0, len(l["text"])), 0, e["core"].shape[1])]

    def fill(block, rows, x0, x1):
        """Fill the given baselines of one block from its pool; return the placed line records."""
        nonlocal reading
        out, pending, n_short = [], [], 0
        pool = pools[block["codex"]]
        bw = x1 - x0
        gap = 0.5 * block["xh"]
        fresh_i = None   # pool index of a candidate none of whose pieces is placed yet
        for base_y in rows:
            skip = set()
            e2, exhausted = None, False
            while True:
                if not pending:
                    for i, c in enumerate(pool):
                        if id(c) in skip:
                            continue
                        f = fits(block, c, bw, n_short, len(out))
                        if f:
                            pool.pop(i)
                            s, pieces = f
                            pending = [(c, s, pc) for pc in pieces]
                            fresh_i = i
                            break
                if not pending:
                    exhausted = True
                    break
                c, s, (label, span, px0, px1) = pending[0]
                e2 = slice_scale(c["e"], px0, px1, s)
                # GOTCHA (fixes-1): a line whose ink box would run into an existing region (running
                # head, page number, another block or note), grown by 0.5 x-height, is refused here,
                # BEFORE any ink or rng draw. Tall ascenders under a running head and an upscaled
                # page-number crop overlapped main/gloss blocks on 5 of 52 pages (poster_batch).
                # GOTCHA: test the block's region box AFTER this line (the union with the lines already
                # placed), not the line alone. A region is the bounding box of its lines, so a top-left
                # line plus a long lower line spanned a corner under the running head that no single
                # line touched (test_two_col, Nero E VI, 2026-12-01).
                if e2["core"].any() and not clear(union(out, geometry(e2, x0, x1, base_y, block.get("align", "left"))[2]), gap):
                    e2 = None
                    if fresh_i is not None:     # untouched candidate: back into the pool, try the next
                        pool.insert(fresh_i, c)
                        skip.add(id(c))
                        pending, fresh_i = [], None
                        continue
                    pending.pop(0)              # a later piece of a cut line: leave this row empty
                    break
                pending.pop(0)
                fresh_i = None
                break
            if e2 is None:
                if exhausted and not skip:
                    return out          # pool has nothing that fits this block at all
                continue                # every fitting line collides at this row: try the next row
            l, e = c["l"], c["e"]
            if not e2["core"].any():
                continue
            box = place(e2, x0, x1, base_y, block.get("align", "left"))
            if box is None:
                continue
            n_short += (box[2] - box[0]) < block.get("fill_min", 0.9) * bw
            exact = span == (0, len(l["text"]))
            r = {"line_id": l["line_id"], "shelfmark": lay["note_codex"] if block["codex"] == "note" else shelf,
                 "catmus_zone": {"note": "MarginTextZone", "head": "RunningTitleZone", "number": "NumberingZone",
                                 "gloss": "MarginTextZone"}.get(block["codex"], "MainZone"),
                 "text": label, "char_span": list(span),
                 "label_rule": "exact_source_text" if exact else "exact_substring_at_verified_spaces",
                 "region": block["id"], "role": block["role"], "box": box, "baseline_y": round(float(base_y), 1),
                 "scale": float(s), "crop_px": [int(px0), int(px1)], "reading_index": reading,
                 "license": "CC-BY-4.0 (CATMuS/medieval)"}
            rec["lines"].append(r)
            out.append(r)
            reading += 1
        return out

    def region(bid, role, placed, extra=None):
        """Record a region's box (union of its line boxes) in reading order."""
        if not placed:
            return
        bx = [min(p["box"][0] for p in placed), min(p["box"][1] for p in placed),
              max(p["box"][2] for p in placed), max(p["box"][3] for p in placed)]
        rec["regions"][bid] = dict({"role": role, "box": bx, "n_lines": len(placed)}, **(extra or {}))
        rec["region_order"].append(bid)

    for b in [b for b in blocks if b["role"] != "note"]:
        region(b["id"], b["role"], fill(b, b["rows"], b["x0"], b["x1"]))

    # margin notes: 1-4 short notes in the outer margin, each beside a random main line (its anchor)
    slot = lay.get("note_slot")
    if slot and "note" in pools:
        mains = [r for r in rec["lines"] if r["role"] == "main"]
        x0, x1 = (slot["x0"], slot["x1"]) if recto else (W - slot["x1"], W - slot["x0"])
        for k in range(int(rng.randint(1, 4))):
            if not mains:
                break
            anchor = rng.choice(mains)
            y0 = anchor["baseline_y"]
            nrows = rng.randint(1, 3)
            rows = [y0 + i * slot["pitch"] for i in range(nrows)]
            # GOTCHA (fixes-1): the old test |y0 - u| < (nrows + 2) * pitch used only the NEW note's
            # row count, so a 1-row note 3.2 pitches under a 3-row note was accepted and their boxes
            # overlapped by 15 px. Now the note's planned extent (its rows, 2 x-heights above the first
            # baseline, 1 below the last, plus the 0.5 x-height gap) must meet no existing region;
            # fill() then checks every line's real box, which catches crops taller than that margin.
            sx = slot["xh"]
            extent = [x0, rows[0] - 2.0 * sx, x1, rows[-1] + 1.0 * sx]
            if rows[-1] > H * 0.9 or not clear(extent, 0.5 * sx):
                continue
            nb = {"id": f"note_{k}", "role": "note", "codex": "note", "xh": slot["xh"],
                  "scale_range": slot.get("scale_range", [0.4, 1.6]), "fill_min": 0.0, "cut": True}
            placed = fill(nb, rows, x0, x1)
            if placed:
                region(nb["id"], "note", placed, {"anchor_line_reading_index": anchor["reading_index"]})
                rec["links"].append({"type": "note_to_line", "from": nb["id"], "to_reading_index": anchor["reading_index"],
                                     "to_region": anchor["region"]})

    rec["source_rejected"] = counts
    rec["unused_in_pool"] = {k: len(v) for k, v in pools.items()}
    # GOTCHA: full leaf grain on top of the transferred zone doubled the grain (1.20 of real,
    # 2026-12-01). Zero there read as too smooth to Shardul, so it is 40% inside the zone.
    # page-wide ink shadow from the measured profile, scaled by halo_gain, applied only where the
    # copied fringe is not already present (1 - Wmap), so the fringe is never darkened twice
    D = np.minimum(np.round(cv2.distanceTransform((~Ink).astype(np.uint8), cv2.DIST_L2, 3)), len(prof) - 1).astype(int)
    shade = 1 - cfg["halo_gain"] * (1 - prof[D])
    P *= (1 - (1 - Wmap) * (1 - shade))[..., None]
    rec["shadow_profile"] = [round(float(v), 4) for v in prof]
    dirt = None
    if lay.get("texture_scans"):
        tiles = scan_dirt_bank([ROOT / p for p in lay["texture_scans"]], lay.get("texture_scale", 1.0), rng)
        if len(tiles) >= 20:
            dirt = tile_field(H, W, tiles, rng)
        rec["dirt_tiles"] = len(tiles)
    rec["blemishes"] = blemishes(P, D.astype(np.float32), rng, H, W, recto, dirt)
    P *= edge_tone(H, W, rng, cfg["edge_tone"], recto)[..., None]
    # inside the shadow zone the source's own grain is present, so only 40% of leaf grain is added there
    img = np.clip(P + cfg["grain_gain"] * grain * (1 - 0.6 * Wmap[..., None]), 0, 255).astype(np.uint8)
    rec["variation"] = cfg
    return img, rec


def draw_block_ruling(P, blocks, rng):
    """Rule a block layout: per main/gloss block, a vertical rule at each side over the block's
    rows, and a horizontal rule under each row plus one above the first.

    Same measured lead style as draw_ruling (rule_line). Gloss rows get their own, closer ruling,
    as on glossed books where gloss and text are ruled separately.
    """
    depth = rng.uniform(0.13, 0.21)
    for b in blocks:
        if b["role"] not in ("main", "gloss") or not b["rows"]:
            continue
        xh = b["xh"]
        rows = b["rows"]
        pitch = float(np.median(np.diff(rows))) if len(rows) > 1 else 2.3 * xh
        lx, rx = b["x0"] - 0.3 * xh, b["x1"] + 0.3 * xh
        y_top, y_bot = rows[0] - pitch - 0.5 * xh, rows[-1] + 0.6 * xh
        for v in (lx, rx):
            rule_line(P, v, (int(y_top), int(y_bot)), "v", rng, depth * rng.uniform(0.85, 1.1))
        for y in [rows[0] - pitch] + list(rows):
            rule_line(P, y + 1, (lx - 0.1 * xh, rx + 0.1 * xh), "h", rng, depth * rng.uniform(0.8, 1.1))
    return {"depth": round(depth, 3), "scheme": "per_block"}


def leaf_on_border(img, rng, margin_frac=0.015):
    """Place the finished leaf on a thin plain dark border so its own edge is visible.

    Shardul (2026-12-01): no book background or binding, but the page edges should show. The edge
    is irregular: low-frequency wobble of about 4 px plus a few small nicks. It has a brownish
    darkened band about 10 px wide, and a soft shadow falls on the border. Returns (canvas,
    (dx, dy)) so the caller can shift every box by the margin.
    """
    H, W = img.shape[:2]
    m = int(round(margin_frac * max(H, W)))
    g = np.random.default_rng(rng.randrange(1 << 30))
    canvas = np.full((H + 2 * m, W + 2 * m, 3), 28, np.float32) + g.normal(0, 2.0, (H + 2 * m, W + 2 * m, 3)).astype(np.float32)
    mask = np.zeros((H + 2 * m, W + 2 * m), np.float32)
    mask[m:m + H, m:m + W] = 1
    def wob(n):
        v = cv2.GaussianBlur(g.standard_normal((1, n)).astype(np.float32), (0, 0), 60).ravel()
        return 4.0 * v / (np.abs(v).max() + 1e-6)
    for side in range(4):
        n = W if side < 2 else H
        off = np.round(np.abs(wob(n)) + (g.random(n) < 0.002) * g.uniform(3, 9, n)).astype(int)
        for i in range(n):
            k = off[i]
            if k <= 0:
                continue
            if side == 0: mask[m:m + k, m + i] = 0
            elif side == 1: mask[m + H - k:m + H, m + i] = 0
            elif side == 2: mask[m + i, m:m + k] = 0
            else: mask[m + i, m + W - k:m + W] = 0
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    inner = cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    band = np.clip(1 - inner / 10.0, 0, 1)[..., None]
    leaf = np.zeros_like(canvas)
    leaf[m:m + H, m:m + W] = img.astype(np.float32)
    leaf *= 1 - band * np.array([0.30, 0.22, 0.16], np.float32)
    shadow = cv2.GaussianBlur(mask, (0, 0), 6)
    canvas *= (1 - 0.5 * shadow)[..., None]
    out = canvas * (1 - mask[..., None]) + leaf * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), (m, m)


def finish_page(img, rec, seed):
    """Put the leaf on its border, shift every box by the margin, and return (canvas, rec)."""
    img, (dx, dy) = leaf_on_border(img, random.Random(seed + 7))
    for l in rec["lines"]:
        l["box"] = [l["box"][0] + dx, l["box"][1] + dy, l["box"][2] + dx, l["box"][3] + dy]
        l["baseline_y"] = round(l["baseline_y"] + dy, 1)
    for r in rec["regions"].values():
        r["box"] = [r["box"][0] + dx, r["box"][1] + dy, r["box"][2] + dx, r["box"][3] + dy]
    rec["leaf_offset"] = [dx, dy]
    rec["size"] = [img.shape[1], img.shape[0]]
    return img, rec


def region_overlaps(regions):
    """Return the (id, id) pairs of a page record's regions whose boxes intersect (area > 0).

    The single definition of "regions overlap": tests/test_page_labels.py asserts it is empty and
    make_pages.qa_failures() rejects a page when it is not, so the gate and the test cannot
    disagree. Overlapping regions make the reading order and region labels ambiguous.
    """
    rs = list(regions.items())
    out = []
    for i, (a, ra) in enumerate(rs):
        for b, rb in rs[i + 1:]:
            A, B = ra["box"], rb["box"]
            if max(0, min(A[2], B[2]) - max(A[0], B[0])) * max(0, min(A[3], B[3]) - max(A[1], B[1])) > 0:
                out.append((a, b))
    return out


def save_page(img, rec, outdir, name):
    """Write <name>.png, <name>.json (our record) and <name>.xml (PAGE 2019) into outdir."""
    sys.path.insert(0, str(ROOT / "synth"))  # -I (isolated) runs do not put the script dir on sys.path
    import pagexml
    outdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / f"{name}.png"), img)
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    (outdir / f"{name}.xml").write_text(pagexml.to_page_xml(rec, f"{name}.png"), encoding="utf-8")


def main():
    """CLI: build one page from --layout with --seed and write PNG + JSON + PAGE XML to synth/out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    img, rec = build(a.layout, a.seed)
    img, rec = finish_page(img, rec, a.seed)
    name = f"{rec['page']}_s{a.seed}"
    save_page(img, rec, OUTDIR, name)
    print(json.dumps({"page": name, "lines": len(rec["lines"]), "rejected": rec["source_rejected"],
                      "unused": rec["unused_in_pool"],
                      "regions": {k: v["n_lines"] for k, v in rec["regions"].items()}}))


if __name__ == "__main__":
    main()
