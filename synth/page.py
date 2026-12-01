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
- a line that does not fit is skipped. Cutting at verified spaces is not wired in yet, so no cut
  is ever made;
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
RAW = ROOT / "data" / "raw" / "catmus_medieval"
SPLIT = ROOT / "split" / "split.json"
OUTDIR = ROOT / "synth" / "out"


# ---------------------------------------------------------------- source lines

def load_codex(shelfmark):
    """Return the MainZone lines of one TRAIN codex as dicts (line_id, text, img).

    Refuses any codex the split does not mark train. This is the single place that enforces
    "synthetic pages may use train-book ink only".
    """
    role = json.load(open(SPLIT))["role"].get(shelfmark)
    if role != "train":
        sys.exit(f"refusing ink from {shelfmark!r}: split role is {role!r}, not 'train'")
    out = []
    for f in sorted(glob.glob(str(RAW / "*" / "*.parquet"))):
        rel = str(Path(f).relative_to(RAW))
        t = pq.read_table(f, columns=["text", "im", "shelfmark", "region", "language"]).to_pylist()
        for i, r in enumerate(t):
            if r["shelfmark"] == shelfmark and r["region"] == "MainZone" and r["language"] == "Latin":
                img = cv2.imdecode(np.frombuffer(r["im"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                out.append({"line_id": f"{rel}#{i}", "text": r["text"], "img": img})
    return out


def pad_mask(img):
    """Mask of CATMuS polygon fill: near-black regions that touch the crop border, grown 3 px."""
    dark = img.max(axis=2) <= 18
    lab, _ = ndi.label(dark)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    m = np.isin(lab, list(border)) if border else np.zeros(dark.shape, bool)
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
    pad = pad_mask(img)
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
    core = ((dark > 0.25) | red) & ~pad
    lab, n = ndi.label(core)
    if n == 0 or core.sum() < 200:
        return None
    padg = cv2.dilate(pad.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    dropped = np.zeros_like(core)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        y0, y1 = sl[0].start, sl[0].stop
        cy = (np.nonzero(comp)[0].mean() + y0)
        touches = y0 == 0 or y1 == h or padg[sl][comp].any()
        if touches and (cy < 0.22 * h or cy > 0.78 * h):
            core[sl][comp] = False
            dropped[sl][comp] = True
        elif comp.sum() < 6:
            core[sl][comp] = False  # specks: dust, not writing
    if dropped.any():
        # GOTCHA: removing a neighbour-line fragment's ink is not enough. Its shadow stayed in the
        # ratio and showed as a dark notch (under "Regnauit", 2026-12-01). Inpaint the ratio there
        # from its surroundings so the spot matches the paper around it.
        hole = cv2.dilate(dropped.astype(np.uint8), np.ones((7, 7), np.uint8))
        r8 = (np.clip(ratio, 0, 1) * 255).astype(np.uint8)
        ratio = cv2.inpaint(r8, hole, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
        ratio = np.minimum(ratio, 1.0)
    prof = np.convolve(core.sum(1).astype(float), np.ones(3) / 3, "same")
    c = int(np.argmax(prof))
    on = prof > 0.45 * prof.max()
    t = c
    while t > 0 and on[t - 1]:
        t -= 1
    b = c
    while b < h - 1 and on[b + 1]:
        b += 1
    xh = b + 1 - t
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
    # the source page's own vertical bounding rules appear as faint marks at the crop's left/right
    # edge (seen as "|" before lines on 2026-12-01). Faint ink in the outer 4% is not transferred;
    # letters (dark > 0.40) never are masked, so no label character can be erased here.
    e = max(2, int(0.04 * wd))
    faint = dark < 0.40
    for sl in (np.s_[:, :e], np.s_[:, -e:]):
        w[sl][faint[sl]] = 0
        core[sl][faint[sl]] = False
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
    return {"ratio": ratio, "w": w, "core": core, "xh": xh, "band": (t, b + 1)}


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

def paper_bank(lines, rng, n=400, size=24, min_patches=50):
    """Collect real blank-paper patches (ink- and pad-free) from this codex's crops.

    Returns (per-crop far-paper RGB array, list of high-passed patches). Each crop is from a real
    leaf, so its colour is one real page colour the leaf can take. The patches are the page's
    grain: this codex's own parchment and scan noise, not synthetic noise.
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
        for _ in range(12):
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

    # creases: 0-2 near-straight folds, a darker trough with a lighter ridge beside it
    # Shardul (2026-12-01): 3-6 creases per page, each with its own strength
    for _ in range(int(g.integers(3, 7))):
        if g.random() < 0.3:  # dog-ear near a corner
            cx, cy = (W if recto else 0) + g.uniform(-1, 1) * 0.02 * W, H * g.uniform(0.85, 1.0)
            ang = np.deg2rad(g.uniform(30, 60)) * (1 if recto else -1)
        else:
            cx, cy = g.uniform(0.2, 0.8) * W, g.uniform(0.2, 0.8) * H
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
        cx, cy = g.uniform(0, W), g.uniform(0, H)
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
        cx, cy = g.uniform(0, W), H * (0.35 + 0.65 * g.random() ** 0.6)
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
            P *= np.clip(1 + amp * env[..., None] * (dirt - 1), 0.6, 1.25)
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
    centre = (g.uniform(0, W), g.uniform(0, H))
    for i in range(nf):
        if g.random() < 0.5:
            x, y = centre[0] + g.normal(0, 0.08 * W), centre[1] + g.normal(0, 0.08 * H)
        else:
            x, y = g.uniform(0, W), g.uniform(0, H)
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

def build(layout, seed):
    """Compose one page from a layout file and return (image uint8, record dict)."""
    rng = random.Random(seed)
    lay = json.load(open(layout))
    shelf = lay["main_codex"]
    src = load_codex(shelf)
    rng.shuffle(src)
    cols, patches = paper_bank(src, rng)
    prof = shadow_profile(src, rng)
    base = page_colour(cols, rng)
    # CATMuS crops of a codex are lighter and less yellow than the library's full-page scans of it.
    # Saint-Omer: crops (168,155,127) vs 4 IIIF rectos (158-162,144-150,111-121), RGB. The layout
    # carries the measured per-channel factor (BGR), so the leaf matches the real scans.
    base = base * np.array(lay.get("paper_calibration_bgr", [1.0, 1.0, 1.0]), np.float32)
    cfg = {"halo_gain": lay.get("halo_gain", 1.00), "grain_gain": lay.get("grain_gain", 1.15),
           "chips_per_1k": lay.get("chips_per_1k", 0.03), "edge_tone": lay.get("edge_tone", 0.15)}
    H, W = lay["size"][1], lay["size"][0]
    P, grain = make_paper(H, W, base, patches, rng, lay.get("mottle_std", 4.0))
    rec = {"page": lay["name"], "generator": "synth/page.py", "seed": seed, "layout": lay["name"],
           "layout_source": lay["source"], "main_codex": shelf, "size": [W, H],
           "paper_rgb": [round(float(v), 1) for v in base], "regions": {}, "lines": [],
           "skipped": {"no_ink": 0, "extra_writing": 0, "too_wide": 0, "too_short": 0, "xh_out_of_range": 0}}
    n_short = 0
    Wmap = np.zeros((H, W), np.float32)  # where source ink + fringe was transferred
    Ink = np.zeros((H, W), bool)          # all placed ink, for the page-wide shadow
    xh_target = lay["xh"]
    reading = 0
    pool = iter(src)
    rec["ruling"] = draw_ruling(P, lay, rng, xh_target)
    for col in lay["columns"]:
        x0, x1 = col["x0"], col["x1"]
        boxes = []
        for base_y in col["rows"]:
            placed = False
            for l in pool:
                e = extract(l["img"])
                if e is None:
                    rec["skipped"]["no_ink"] += 1; continue
                if not (0.85 <= e["xh"] / xh_target <= 1.15):
                    rec["skipped"]["xh_out_of_range"] += 1; continue  # never rescale: skip instead
                if extra_writing(e["core"], e["band"], e["xh"]):
                    rec["skipped"]["extra_writing"] += 1; continue
                cols_ink = np.where(e["core"].any(0))[0]
                ix0, ix1 = cols_ink[0], cols_ink[-1] + 1
                if ix1 - ix0 > (x1 - x0):
                    rec["skipped"]["too_wide"] += 1; continue  # verified-space cutting not wired in yet
                # justified block: a line must fill >= 90% of the column, except a paragraph end
                # (text ends in . ; :), and those at most 1 in 8 lines, as on the real codex
                fill = (ix1 - ix0) / (x1 - x0)
                short_ok = l["text"].rstrip()[-1:] in ".;:" and n_short < 0.125 * (reading + 1)
                if fill < 0.90 and not short_ok:
                    rec["skipped"]["too_short"] += 1; continue
                n_short += fill < 0.90
                top = int(round(base_y - e["band"][1]))
                left = int(round(x0 - ix0))
                h, w = e["w"].shape
                ya, xa = max(0, top), max(0, left)
                yb, xb = min(H, top + h), min(W, left + w)
                wm = e["w"][ya - top:yb - top, xa - left:xb - left, None]
                rt = vary_ink(e, rng, cfg)[ya - top:yb - top, xa - left:xb - left]
                P[ya:yb, xa:xb] *= 1 - wm * (1 - rt)
                Wmap[ya:yb, xa:xb] = np.maximum(Wmap[ya:yb, xa:xb], wm[..., 0])
                Ink[ya:yb, xa:xb] |= e["core"][ya - top:yb - top, xa - left:xb - left]
                ys, xs = np.nonzero(e["core"])
                box = [int(left + xs.min()), int(top + ys.min()), int(left + xs.max() + 1), int(top + ys.max() + 1)]
                boxes.append(box)
                rec["lines"].append({"line_id": l["line_id"], "shelfmark": shelf, "text": l["text"],
                                     "label_rule": "exact_source_text", "region": col["id"], "role": "main",
                                     "box": box, "baseline_y": round(float(base_y), 1),
                                     "reading_index": reading, "license": "CC-BY-4.0 (CATMuS/medieval)"})
                reading += 1
                placed = True
                break
            if not placed:
                break
        if boxes:
            rec["regions"][col["id"]] = {"role": "main", "box": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                                                  max(b[2] for b in boxes), max(b[3] for b in boxes)]}
    # GOTCHA: full leaf grain on top of the transferred zone doubled the grain (1.20 of real,
    # 2026-12-01). Zero there read as too smooth to Shardul, so it is 40% inside the zone.
    # page-wide ink shadow from the measured profile, scaled by halo_gain, applied only where the
    # copied fringe is not already present (1 - Wmap), so the fringe is never darkened twice
    D = np.minimum(np.round(cv2.distanceTransform((~Ink).astype(np.uint8), cv2.DIST_L2, 3)), len(prof) - 1).astype(int)
    shade = 1 - cfg["halo_gain"] * (1 - prof[D])
    P *= (1 - (1 - Wmap) * (1 - shade))[..., None]
    rec["shadow_profile"] = [round(float(v), 4) for v in prof]
    recto = rng.random() < 0.5
    rec["recto"] = recto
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


def main():
    """CLI: build one page from --layout with --seed and write PNG + JSON to synth/out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    img, rec = build(a.layout, a.seed)
    img, (dx, dy) = leaf_on_border(img, random.Random(a.seed + 7))
    for l in rec["lines"]:
        l["box"] = [l["box"][0] + dx, l["box"][1] + dy, l["box"][2] + dx, l["box"][3] + dy]
        l["baseline_y"] = round(l["baseline_y"] + dy, 1)
    for r in rec["regions"].values():
        r["box"] = [r["box"][0] + dx, r["box"][1] + dy, r["box"][2] + dx, r["box"][3] + dy]
    rec["leaf_offset"] = [dx, dy]
    rec["size"] = [img.shape[1], img.shape[0]]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    name = f"{rec['page']}_s{a.seed}"
    cv2.imwrite(str(OUTDIR / f"{name}.png"), img)
    (OUTDIR / f"{name}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps({"page": name, "lines": len(rec["lines"]), "skipped": rec["skipped"],
                      "regions": list(rec["regions"])}, indent=1))


if __name__ == "__main__":
    main()
