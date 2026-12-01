"""v6 generator: ONE seeded CLI.   python3 gen.py <job-name|layout|all> [--wear 0.25 0.70]
bank -> ink -> layout -> render -> ruling -> wear -> parchment calibration -> export (png+json).  Audit: audit6.py.
CPU only, real ink only (no fonts, no restyle, no handwriting model).  Locked rules: label = exact source GT, or the exact
substring of a line cut at a VERIFIED space (cutter.py, unchanged) with parent unit + char span; never stretch, squeeze
or join; per-line scale by x-height only; a line that does not fit and has no verified cut is skipped.
One codex per role: main, gloss and rails = DISJOINT unused lines of the SAME codex (gloss at 0.65-0.72 xh); later notes
= at most ONE other (cursive) hand per page, whole lines only.  No line is reused anywhere in out/v6_overnight.
The leaf is sized to the ink: a page whose text ends above 77% of the leaf, or whose columns fill < 95% of their ruled
rows, is REJECTED (not saved).  Parchment = that codex's own paper hue lifted to cream (R>G>B); never Clm.  Faint
imperfect ruling under the ink, one rule per baseline (6-12% opacity).  wear ~ U(range) per page, saved in JSON.
Builds on compose7.py / wear.py (both kept unchanged)."""
import os, sys, json, random, glob, argparse, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('OUTDIR', HERE + '/out/v6_overnight')
import compose7 as C7, compose6 as C6, compose2 as C2, compose as C0, wear as WR, lineqa, ink
from compose import D
CM, PBP, ONB = 'catmus_medieval_latin', 'paris_bible_project', 'onb_cod2160'
OUT = HERE + '/out/v6_overnight'
LO_MAIN, LO_GLOSS = 0.93, 0.90
TEX_SIGMA, TEX_CLIP = 1.1, 0.10   # v6e: high-pass at ~1.1 source x-heights (keeps the codex's mottling, not only fibre), clip 10%
TEX_REPEAT = 14                # placements per blank band strip (coverage of the copied paper grain)          # v6b: tighter justification (no squeeze; lines that don't fill are skipped)

USED = set()                                    # (dataset, image path) placed on any OTHER v6 page
def load_registry(skip_page):
    USED.clear()
    for f in glob.glob(OUT + '/*.json'):
        J = json.load(open(f))
        if J.get('page') != skip_page and 'lines' in J:
            for l in J['lines']: USED.add((l['dataset'], l['image']))
def key(p): return (p['d'], f"{D}/{p['d']}/{p['r']['image']}")

class GStream(C7.Stream):
    def __init__(s, *a, whole_only=False, fit_lo=None, **k):
        super().__init__(*a, **k); s.whole_only = whole_only
        n0 = len(s.L); s.L = [l for l in s.L if lineqa.no_extra_writing(l)]; s.dropped_extra_writing = n0 - len(s.L)
        if fit_lo:                                   # column width = the width the most lines fill (>= fit_lo), not p85
            w = np.array([l['w'] * s.xh / l['xh'] for l in s.L])
            s.width = float(max((((w >= fit_lo * W) & (w <= W)).sum(), W) for W in np.percentile(w, np.arange(40, 97, 2)))[1])
    def take(s, width, lo=0.88, allow_short=0.0, rng=None):
        while True:
            p = C7.Stream.take(s, width, lo, allow_short, rng)
            if p is None: return None
            if key(p) in USED: continue
            if s.whole_only and p.get('cut'):                 # notes: never split one phrase into labelled pieces
                if s.k: s.i += 1; s.k = 0
                continue
            return p
    def capacity(s, width, lo):
        return sum(1 for l in s.L[s.i:] if lo * width <= l['w'] * s.xh / l['xh'] <= width and (s.d, f"{D}/{s.d}/{l['r']['image']}") not in USED)

def cream(bg):
    c = np.array(bg, np.float32)
    if c.max() - c.min() < 12: c = np.array([212, 201, 168], np.float32)   # grey source: hue of allowed Le Havre 332 paper
    # v6d: no lift at all: the paper under the ink is the median blank-band colour of this codex
    return tuple(float(v) for v in c)

def codex_mottle(h, H, W, X, rng, n=120):
    """v6e: low-frequency paper variation built from THIS codex's own blank paper: the paper colour of n real bands
    (relative to their median) is dropped on a jittered grid (~7 x-heights apart) and smoothly interpolated.  So the
    page varies exactly as much, and in the same hues, as the codex's own leaves do from line to line."""
    pool = [l for m in h.ms for l in C0.load_hand(h.d, m)]; rr = random.Random(rng.random()); rr.shuffle(pool); cs = []
    for l in pool[:n]:
        im = cv2.imread(f"{D}/{l['d']}/{l['r']['image']}")
        if im is None: continue
        A = ink.extract(im); b = im[(A < 0.02) & (im.mean(2) > 40)]
        if len(b) > 50: cs.append(np.median(b, 0)[::-1])
    if len(cs) < 20: return None, 0
    cs = np.array(cs, np.float32); rel = cs / np.median(cs, 0)
    rel = np.clip(rel, np.percentile(rel, 10, 0), np.percentile(rel, 90, 0))     # band-to-band spread without outliers
    step = 7 * X; gh_, gw_ = int(H / step) + 3, int(W / step) + 3
    g = np.random.default_rng(rr.randrange(1 << 30)); grid = rel[g.integers(0, len(rel), gh_ * gw_)].reshape(gh_, gw_, 3)
    field = cv2.resize(grid, (W + int(2 * step), H + int(2 * step)), interpolation=cv2.INTER_CUBIC)
    o = int(step); field = cv2.GaussianBlur(field[o:o + H, o:o + W], (0, 0), step / 3)
    return field / np.median(field.reshape(-1, 3), 0), len(cs)

def real_paper(h, rng, n=60):
    """paper colour of this codex = median blank-pixel colour (ink.extract A<0.02) over n UNUSED real train bands,
    the same estimator paper_of() and tonecheck.py use.  No lift, no hue shift."""
    pool = [l for m in h.ms for l in C0.load_hand(h.d, m)]          # v6e: ALL train lines of the codex, not only this stream's slice
    Ls = [l for l in pool if (h.d, f"{D}/{h.d}/{l['r']['image']}") not in USED]; rr = random.Random(rng.random()); rr.shuffle(Ls); px = []
    for l in Ls[:n]:
        im = cv2.imread(f"{D}/{l['d']}/{l['r']['image']}")
        if im is None: continue
        A = ink.extract(im); b = im[(A < 0.02) & (im.mean(2) > 40)]
        if len(b) > 50: px.append(np.median(b, 0)[::-1])
    if len(px) < 10: return None
    c = np.median(px, 0); return tuple(float(v) for v in c)

def page_put(self, A, x, ybase, base, color, meta, rid, role):
    """every stroke keeps its own scan darkness/colour (transmittance T); no flat colour, no x0.95 median."""
    T = WR.CUR_T[0]
    k = (meta.get('dataset'), meta.get('image') or meta.get('unit'), tuple(meta.get('char_span') or ()))
    if not hasattr(self, '_used'): self._used = {}
    sp = meta.get('char_span'); prev = self._used.get(k[:2], [])
    if any(p is None or sp is None or (sp[0] < p[1] and p[0] < sp[1]) for p in prev): return None
    y = int(round(ybase - base)); x = int(round(x)); h, w = A.shape
    ya, yb, xa, xb = max(0, y), min(self.H, y + h), max(0, x), min(self.W, x + w)
    Ac = np.clip(A[ya - y:yb - y, xa - x:xb - x], 0, 1)
    if T is not None:
        Tc = T[ya - y:yb - y, xa - x:xb - x]; chroma = Tc.max(2) - Tc.min(2)
        kk = CUR_K[0]
        if role in ('main', 'gloss') and INK_TARGET.get(CUR_KEY[0]):
            core = Tc.mean(2)[Ac > 0.7]
            if core.size > 30:
                kl = float(np.clip(np.log(INK_TARGET[CUR_KEY[0]]) / np.log(np.clip(np.median(core), 0.03, 0.97)), 0.8, 1.5))
                prev = getattr(self, '_kprev', {}).get(rid)
                kk = kl if prev is None else 0.5 * prev + 0.5 * kl           # slow drift down the column, no line-to-line jumps
                self.__dict__.setdefault('_kprev', {})[rid] = kk
        if kk != 1.0: Tc = Tc ** kk
        # v6e: colour boost only on strokes or true pigment (no green/red crumbs); faint thin marks in the outer 3% of the
        # crop (the source's own ruling ticks) are not transferred.  Letters (alpha > 0.4) are never masked.
        strokes = cv2.dilate((Ac > 0.30).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        boost = (Ac > 0.04) * chroma * 4.0 * np.maximum(strokes, (chroma > 0.25).astype(np.float32))
        m = np.clip(np.maximum(Ac * 1.7, boost), 0, 1)
        e = max(2, int(0.03 * m.shape[1])); faint = Ac < 0.40
        m[:, :e][faint[:, :e]] = 0; m[:, -e:][faint[:, -e:]] = 0
        m = m[..., None]; self.P[ya:yb, xa:xb] *= 1 - m * (1 - Tc)
    else:
        c = np.array(color, np.float32)[None, None] / 255; self.P[ya:yb, xa:xb] *= 1 - Ac[..., None] * (1 - c)
    ys, xs = np.where(Ac > 0.15)
    box = (int(xa + xs.min()), int(ya + ys.min()), int(xa + xs.max() + 1), int(ya + ys.max() + 1)) if len(xs) else None
    if box:
        self._used.setdefault(k[:2], []).append(sp); USED.add((meta['dataset'], meta['image']))
        meta = dict(meta, region=rid, role=role, box=box, ink='source_per_pixel' if T is not None else 'flat_fallback'); self.lines.append(meta)
        rb = self.regions.get(rid, (role, box))[1]
        self.regions[rid] = (role, (min(rb[0], box[0]), min(rb[1], box[1]), max(rb[2], box[2]), max(rb[3], box[3])))
    return box
C0.Page.put = page_put

class Fail(Exception): pass

# v6d run5: ink-darkness calibration per codex.  Measured with tonecheck.py on run4 (native x-height, same estimator on
# both sides: ink.extract A>0.7 core median / A<0.02 paper median): synthetic core/paper vs UNUSED real train bands
#   {'saintomer': (0.22, 0.16), 'lisboa': (0.5, 0.41), 'avranches': (0.3, 0.27), 'lehavre': (0.34, 0.31)}
# Resampling (rotation drift, x-height scale) softens stroke cores, so placed strokes read lighter than the real scan.
# Correction: transmittance T -> T**k for the main/gloss codex only (k = ln(real)/ln(syn)); stroke shapes, colours'
# ordering and labels are unchanged.  Later-note hands keep k = 1.
INK_K = {'saintomer': 1.21, 'lisboa': 1.286, 'avranches': 1.088, 'lehavre': 1.086}
CUR_K = [1.0]
CUR_KEY = [None]
# v6e: per-line darkness target = real core/paper ratio of unused bands (tonecheck.py): k per line, clamped 0.8-1.5, smoothed
INK_TARGET = {'saintomer': 0.16, 'lehavre': 0.31, 'lisboa': 0.41, 'avranches': 0.27}

# v6d: leaf proportions MEASURED per codex (fractions of the leaf).  tbw = text-block width / leaf width (main + gloss),
# top / bottom = margin above the first and below the last ruled line, aspect = leaf W/H, inner = share of the
# horizontal margin on the gutter side.  Sources: margins/margins_v6d.md (IIIF page images of the SAME codex; only
# proportions are read, no pixel is copied; catalog dims where scans could not be fetched).
MARGINS = {
    'saintomer': dict(tbw=(0.82, 0.86), top=(0.050, 0.065), bottom=(0.160, 0.175), aspect=(0.68, 0.71), inner=(0.30, 0.38),
                      src='measured: Saint-Omer BM 716 vol.7 IIIF ff.20r,34r,49r,64r (+catalog 480x340 mm)'),
    'lehavre': dict(tbw=(0.80, 0.85), top=(0.045, 0.060), bottom=(0.115, 0.135), aspect=(0.64, 0.66), inner=(0.30, 0.40),
                    src='measured: Le Havre BM 332 IIIF (nutrisco) ff.28r,43r,73r,122r (+catalog 285x185 mm)'),
    'avranches': dict(tbw=(0.66, 0.72), top=(0.095, 0.105), bottom=(0.190, 0.205), aspect=(0.66, 0.68), inner=(0.30, 0.38),
                      src='measured: Avranches BM 210 IIIF (emmsm) ff.12v,22v,37v,52v (+catalog 365x245 mm)'),
    'bnf248': dict(tbw=(0.67, 0.70), top=(0.11, 0.13), bottom=(0.24, 0.26), aspect=(0.65, 0.67), inner=(0.35, 0.42),
                   src='CATALOG ONLY (Gallica blocks this box): leaf 190x125 mm, justification 120x85 mm'),
    'lisboa': dict(tbw=(0.78, 0.84), top=(0.050, 0.065), bottom=(0.130, 0.150), aspect=(0.68, 0.71), inner=(0.30, 0.38),
                   src='NOT MEASURED (no reachable scan of BNP il. 134): median of the measured codices'),
}
def margin_key(msname):
    m = msname.lower()
    for k, v in (('saint-omer', 'saintomer'), ('le havre', 'lehavre'), ('avranches', 'avranches'), ('248', 'bnf248'), ('lisboa', 'lisboa')):
        if k in m: return v
    return None

def real_texture(h, H, W, X, rng):
    """v6b: paper grain/mottling copied from the BLANK parts of this codex's own scans (ink and a 0.6 xh halo around it
    are inpainted and given zero weight, so no stroke can be copied); high-pass only, clipped to +-7%, at the page scale."""
    g = np.random.default_rng(rng.randrange(1 << 30)); acc = np.zeros((H, W, 3), np.float32); wt = np.zeros((H, W), np.float32)
    Ls = list(h.L); g.shuffle(Ls); used = 0
    for l in Ls[:400]:
        im = cv2.imread(f"{D}/{l['d']}/{l['r']['image']}")
        if im is None: continue
        sc = X / l['xh']; A = ink.extract(im)
        bad = ((A > 0.02) | (im.mean(2) < 45)).astype(np.uint8)
        bad = cv2.dilate(bad, np.ones((max(3, int(0.4 * l['xh'])),) * 2, np.uint8))
        if bad.mean() > 0.95: continue
        inp = cv2.inpaint(im, bad, 5, cv2.INPAINT_TELEA).astype(np.float32)
        res = np.clip(inp / np.maximum(cv2.GaussianBlur(inp, (0, 0), TEX_SIGMA * l['xh']), 1) - 1, -TEX_CLIP, TEX_CLIP)
        ok = cv2.erode(1 - bad, np.ones((5, 5), np.uint8)).astype(np.float32)
        rw = ok.sum(1, keepdims=True); res = res - ((res * ok[..., None]).sum(1, keepdims=True) / np.maximum(rw, 1)[..., None]) * (rw > 5)[..., None]   # v6e: no inherited row banding
        if g.random() < 0.5: res, ok = np.ascontiguousarray(np.rot90(res)), np.ascontiguousarray(np.rot90(ok))                      # blank paper only: orientation is free
        nw, nh = max(8, int(res.shape[1] * sc)), max(8, int(res.shape[0] * sc))
        res = cv2.resize(res, (nw, nh)); ok = cv2.GaussianBlur(cv2.resize(ok, (nw, nh)), (0, 0), 3)
        if g.random() < 0.5: res, ok = res[:, ::-1], ok[:, ::-1]
        for _ in range(int(TEX_REPEAT)):
            y, x = int(g.integers(-nh // 2, H)), int(g.integers(-nw // 2, W))
            ya, yb, xa, xb = max(0, y), min(H, y + nh), max(0, x), min(W, x + nw)
            if yb <= ya or xb <= xa: continue
            o = ok[ya - y:yb - y, xa - x:xb - x]; acc[ya:yb, xa:xb] += res[ya - y:yb - y, xa - x:xb - x][..., ::-1] * o[..., None]; wt[ya:yb, xa:xb] += o
        used += 1
    tex = acc / np.maximum(wt, 1e-3)[..., None] * np.clip(wt, 0, 1)[..., None]
    return tex, used, round(float((wt > 0.3).mean()), 3)

# guard (stricter, rule unchanged): a cut is only considered when the verified-gap list has exactly one gap per space
_gaps0 = C7.cutter.gaps
def _gaps(a, t, xh):
    g = _gaps0(a, t, xh)
    return g if g is None or len(g) == len(C7.cutter.word_spans(t)) - 1 else None
C7.cutter.gaps = _gaps
_pok0 = C7.cutter.piece_ok
def _pok(a, t, g, i0, i1):
    try: return _pok0(a, t, g, i0, i1)
    except IndexError: return (False, 0, 0)      # malformed gap list -> no cut (stricter, never looser)
C7.cutter.piece_ok = _pok

class Leaf(C7.Pg):
    def __init__(s, name, seed, W, H, paper):
        super().__init__(name, seed, W, H, paper); s.rules = {}
    def column(s, rid, role, h, x, y0, ymax, width=None, lo=LO_MAIN, pitch=None, rows=None):
        """fill ruled rows; no short-line holes (allow_short=0). A row whose line cannot be placed ends the region."""
        width = width or h.width; rng = s.rng; pitch = pitch or h.pitch; y = y0 + h.xh * 1.6
        drift = rng.uniform(-0.08, 0.08); n = 0; ys = []
        while (y + h.xh < ymax) if rows is None else (len(ys) < rows):
            l = h.take(width, lo=lo, allow_short=0.0, rng=rng)
            if l is None: break
            A, base = C2.rot(l['a'], l['base'], drift + rng.uniform(-0.03, 0.03))
            col = C6.rubric_colour(l['src']) if C6.is_head(l['r']) else (C6.line_colour(l['src']) or h.ink)
            if not s.put(l, A, base, x + rng.uniform(-0.03, 0.03) * h.xh, y, col, rid, role): break
            ys.append(y); n += 1; y += pitch
        planned = rows if rows is not None else max(1, int((ymax - (y0 + h.xh * 1.6) - h.xh) / pitch) + 1)
        s.rules[rid] = dict(x0=round(x, 1), x1=round(x + width, 1), rows=[round(v, 1) for v in ys], pitch=round(pitch, 2), xh=round(h.xh, 2), planned=planned, placed=n)
        return y, n
    def ruling(s):
        g = np.random.default_rng(s.rng.randrange(1 << 30)); M = np.zeros((s.H, s.W), np.float32); op = s.rng.uniform(0.09, 0.12)
        for rid, r in s.rules.items():
            if len(r['rows']) < 2: continue
            xh = r['xh']; x0, x1 = int(r['x0'] - 0.3 * xh), int(r['x1'] + 0.3 * xh)
            ys = [r['rows'][0] - r['pitch']] + r['rows']
            for y in ys:
                xs = np.arange(x0 + int(g.integers(-4, 5)), x1 + int(g.integers(-4, 5)))
                wav = np.cumsum(g.normal(0, 0.06, len(xs))); wav -= np.linspace(wav[0], wav[-1], len(xs))
                kp = cv2.GaussianBlur(g.random(len(xs)).astype(np.float32).reshape(1, -1), (0, 0), 25).ravel()
                kp = kp > np.quantile(kp, g.uniform(0.05, 0.25))
                yy = np.clip(np.round(y + 1 + wav).astype(int), 0, s.H - 1)[kp]; xx = np.clip(xs, 0, s.W - 1)[kp]
                v = g.uniform(0.75, 1.0); M[yy, xx] = np.maximum(M[yy, xx], v); M[np.clip(yy + 1, 0, s.H - 1), xx] = np.maximum(M[np.clip(yy + 1, 0, s.H - 1), xx], 0.7 * v)
            yt, yb = int(ys[0] - 0.5 * xh), int(ys[-1] + 0.6 * xh)
            if getattr(s, 'full_vertical', False): yt, yb = int(0.012 * s.H), int(0.988 * s.H)   # Saint-Omer 716: bounding rules run edge to edge (seen on the IIIF pages)
            for xv in (x0 - int(0.5 * xh), x0, x1, x1 + int(0.5 * xh)):
                yv = np.clip(np.arange(yt, yb), 0, s.H - 1); xxv = np.clip(np.round(xv + np.cumsum(g.normal(0, 0.05, len(yv)))).astype(int), 0, s.W - 1)
                v = g.uniform(0.7, 1.0); M[yv, xxv] = np.maximum(M[yv, xxv], v); M[yv, np.clip(xxv + 1, 0, s.W - 1)] = np.maximum(M[yv, np.clip(xxv + 1, 0, s.W - 1)], 0.6 * v)
        M = cv2.GaussianBlur(M, (0, 0), 0.5); M = M / max(M.max(), 1e-6) * op
        s.page.P *= (1 - M[..., None] * np.array([0.85, 0.95, 1.0], np.float32))   # grey-brown plummet
        return round(op, 3)

def side_notes(p, h, recto, xl, xr, W, X, rng, n_clusters=2):
    """v6e: later side-margin notes as they sit in real codices: each cluster starts ON a main-text baseline, hugs the
    text block (0.6-1.0 x-height away; right-aligned to it in a left margin), 1-3 whole lines at the note hand's own
    pitch, tilt <= 0.6 deg.  A line wider than the margin is skipped (never cut, never squeezed)."""
    base_rows = sorted({y for rid, r in p.rules.items() if rid.startswith('main') for y in r['rows']})
    if len(base_rows) < 6: return 0
    gap = X * rng.uniform(0.8, 1.1); room = (W - xr - gap - 0.5 * X) if recto else (xl - gap - 0.5 * X)
    if room < 3 * h.xh: return 0
    k = 0; tries = 0; taken = []
    while k < n_clusters and tries < 40:
        tries += 1; i = rng.randrange(2, len(base_rows) - 4)
        if any(abs(i - t) < 6 for t in taken): continue
        nl = rng.choice([1, 2, 2, 3]); tl = rng.uniform(-0.6, 0.6); pl = []; yy = base_rows[i]; st = (h.i, h.k)
        for _ in range(nl):
            l = h.take(room, lo=0.0, rng=rng)
            if l is None: break
            if len(l['r']['target'].split()) < 2: continue                  # a lone word reads as a speck
            A, base = C2.rot(l['a'], l['base'], tl)
            x = (xr + gap) if recto else (xl - gap - A.shape[1])
            if x < 0.4 * X or x + A.shape[1] > W - 0.4 * X: break
            pl.append((l, A, base, x, yy)); yy += h.pitch
        if not pl: h.i, h.k = st; continue
        for (l, A, base, x, yb) in pl: p.put(l, A, base, x, yb, C6.line_colour(l['src']) or h.ink, f'note_{k}', 'note')
        taken.append(i); k += 1
    return k

def build_any(job):
    lays = job['layout'] if isinstance(job['layout'], list) else [job['layout']]; errs = []
    for lay in lays:
        try: return build(dict(job, layout=lay))
        except Fail as e: errs.append(f'{lay}: {e}')
    raise Fail(' | '.join(errs))

def build(job):
    name, seed, layout, d, ms, msname = job['name'], job['seed'], job['layout'], job['d'], job['ms'], job['msname']
    recto = job.get('recto', True); load_registry(name)
    rng0 = random.Random(seed)
    # v6d: render the main hand at (about) its NATIVE x-height, so strokes keep their scan darkness (downscaling 36->26 px
    # was averaging thin strokes lighter than the real bands; Lisboa 18->26 px was upscaling them soft)
    _ms0 = ms if isinstance(ms, str) else ms[0]
    X = float(np.median([l['xh'] for l in C0.load_hand(d, _ms0)])) * rng0.uniform(0.95, 1.05) if d == CM else rng0.uniform(24, 28)
    nrails = {'glossed_single': 2, 'two_col_outer_gloss': 1, 'one_col_outer_gloss': 1, 'heavy_gloss': 2}.get(layout, 0); gh = None
    mh = GStream(d, ms, xh=X, name=msname, skip=job.get('skip', 0), stop=(job.get('gloss_skip') or None) if nrails else job.get('stop'), fit_lo=LO_MAIN)
    if nrails and job.get('gloss_skip') is None: mh = GStream(d, ms, xh=X, name=msname, stop=len(mh.L) // 2, fit_lo=LO_MAIN)
    if nrails:
        gh = GStream(d, ms, xh=X * rng0.uniform(0.65, 0.72), name=msname + ' [gloss = disjoint lines, same codex]', skip=job.get('gloss_skip') or len(mh.L), stop=job.get('gloss_stop'), fit_lo=LO_GLOSS)
    ncols = 2 if layout.startswith('two_col') else 1
    gapc = X * rng0.uniform(2.0, 2.6); gapg = X * (rng0.uniform(0.9, 1.2) if layout.endswith('outer_gloss') else rng0.uniform(1.3, 1.8))   # v6e: rail sits close to its text
    TB = ncols * mh.width + (ncols - 1) * gapc + (nrails * (gh.width + gapg) if gh else 0)
    mk = margin_key(msname); MG = MARGINS.get(mk)
    if MG is None: raise Fail(f'no measured margins for {msname}; not rendered (v6d sizes every leaf from its own codex)')
    W = TB / rng0.uniform(*MG['tbw']); H = W / rng0.uniform(*MG['aspect'])
    top = H * rng0.uniform(*MG['top']); bfr = rng0.uniform(*MG['bottom'])
    gp = 0.75 * mh.pitch
    if layout == 'heavy_gloss':
        # f.60-style frame: gloss block above and below a short text window, rails the full height (all ONE codex)
        # v6e: f.60-style = a LARGE text block in a thin gloss frame: 2-5 gloss rows above/below, text rows from the leaf
        blk = lambda n: n * gp + 1.2 * X; nt, nb = rng0.randint(2, 5), rng0.randint(2, 5)
        nw = int((H * (1 - bfr) - top - 2 * X - blk(nt) - blk(nb) - 2.4 * X) / mh.pitch)
        capm = int(mh.capacity(mh.width, LO_MAIN) * 0.93)
        if capm < 0.9 * nw: raise Fail(f'main bank cannot fill the f.60 text block ({capm} of {nw} rows)')
        nw = min(nw, capm); win_h = nw * mh.pitch
        body = blk(nt) + win_h + 1.2 * X + blk(nb)
        need_g = nt + nb + 2 * int(body / gp + 1)
        if gh.capacity(gh.width, LO_GLOSS) * 0.93 < need_g or mh.capacity(mh.width, LO_MAIN) * 0.93 < nw:
            raise Fail(f'codex cannot fill heavy_gloss frame: gloss needs {need_g}, has {gh.capacity(gh.width, LO_GLOSS)}; main needs {nw}')
        H = (top + body + 2 * X) / (1 - bfr)
    else:
        rows = int((H * (1 - bfr) - top - 2.2 * X) / mh.pitch) + 1     # v6d: last line's ink bottom lands on the measured bottom margin
        lo_m = LO_MAIN
        for lo_try in (0.96, 0.95, 0.94):                          # v6e: tightest justification the bank can still fill (never looser than 0.93)
            if mh.capacity(mh.width, lo_try) * 0.93 / ncols >= 0.97 * rows: lo_m = lo_try; break
        cap = mh.capacity(mh.width, lo_m) * 0.93 / ncols
        if gh is not None: cap = min(cap, gh.capacity(gh.width, LO_GLOSS) * 0.93 / nrails * gp / mh.pitch)
        if cap < 0.97 * rows: raise Fail(f'bank cannot fill the measured text block ({int(cap)} of {rows} rows); a shorter leaf would float the block')
        rows = min(rows, int(cap))
        H = (top + 2.2 * X + (rows - 1) * mh.pitch) / (1 - bfr)        # snap H to whole rows (< 1 pitch change)
        if rows < (24 if ncols == 1 else 18): raise Fail(f'bank too small: {rows} rows per column (a leaf with fewer reads as a fragment)')
    W, H, top = int(W), int(H), int(top)
    if W / H > 0.80: raise Fail(f'leaf would be squat (W/H={W / H:.2f}); bank too small for this layout')
    paper = real_paper(mh, rng0) or cream(mh.bg); p = Leaf(name, seed, W, H, paper)
    p.full_vertical = (mk == 'saintomer'); CUR_K[0] = INK_K.get(mk, 1.0); CUR_KEY[0] = mk
    tex, ntex, cov = real_texture(mh, H, W, X, rng0); p.tex = tex          # applied in codex_wear with a wear-scaled gain
    p.mottle, nmot = codex_mottle(mh, H, W, X, rng0)
    inner = (W - TB) * rng0.uniform(*MG['inner']); x = inner if recto else W - TB - inner
    if layout == 'heavy_gloss':
        xc = x + gh.width + gapg; xt = xc; y = top                                # gloss blocks left-aligned to the text
        p.column('gloss_top', 'gloss', gh, xt, y, None, gh.width, lo=LO_GLOSS, pitch=gp, rows=nt); y = top + blk(nt)
        p.column('main0', 'main', mh, xc, y, None, rows=nw); y += win_h + 1.2 * X
        p.column('gloss_bottom', 'gloss', gh, xt, y, None, gh.width, lo=LO_GLOSS, pitch=gp, rows=nb)
        yend = max(b[3] for b in p.boxes) + 0.4 * X
        for rid, gx in (('gloss_left', x), ('gloss_right', xc + mh.width + gapg)):
            p.column(rid, 'gloss', gh, gx, top - 0.5 * X, yend, gh.width, lo=LO_GLOSS, pitch=gp)
    else:
        ymax = top + 1.6 * X + (rows - 1) * mh.pitch + 1.2 * X
        xs = x + (gh.width + gapg if (layout == 'glossed_single' or (layout.endswith('outer_gloss') and not recto)) else 0)
        for c in range(ncols): p.column(f'main{c}', 'main', mh, xs + c * (mh.width + gapc), top, ymax, rows=rows, lo=lo_m)
        if gh:
            xr = xs + ncols * mh.width + (ncols - 1) * gapc + gapg
            sides = [('gloss_left', x), ('gloss_right', xr)] if layout == 'glossed_single' else [('gloss_outer', xr if recto else x)]
            yend = max(b[3] for b in p.boxes) + 0.4 * X
            for rid, gx in sides: p.column(rid, 'gloss', gh, gx, top - 0.5 * X, yend, gh.width, lo=LO_GLOSS, pitch=gp)
    short = {k: (r['placed'], r['planned']) for k, r in p.rules.items() if r['placed'] < 0.95 * r['planned']}
    if short: raise Fail(f'regions not filled (placed, planned): {short}')
    mb = max(v[1][3] for v in p.page.regions.values() if v[0] == 'main'); gbs = {k: v[1][3] for k, v in p.page.regions.items() if v[0] == 'gloss' and k not in ('gloss_top',)}
    lowg = {k: round(v / H, 3) for k, v in gbs.items() if v < mb - (0.7 if layout.endswith('outer_gloss') else 1.5) * mh.pitch}
    if lowg: raise Fail(f'gloss stops above the main text (main bottom {mb / H:.3f}): {lowg}')
    ybot = max(b[3] for b in p.boxes)
    xl_, xr2_ = min(b[0] for b in p.boxes), max(b[2] for b in p.boxes); yt_ = min(b[1] for b in p.boxes)
    meas = dict(left=round(xl_ / W, 3), right=round(1 - xr2_ / W, 3), top=round(yt_ / H, 3), bottom=round(1 - ybot / H, 3), tbw=round((xr2_ - xl_) / W, 3))
    side_max = (1 - MG['tbw'][0]) * max(MG['inner'][1], 1 - MG['inner'][0]) + 0.03
    sea = {k: v for k, v in (('left', meas['left']), ('right', meas['right'])) if v > side_max}
    if meas['bottom'] > MG['bottom'][1] + 0.03: sea['bottom'] = meas['bottom']
    if meas['top'] > MG['top'][1] + 0.03: sea['top'] = meas['top']
    if meas['tbw'] < MG['tbw'][0] - 0.03: sea['tbw'] = meas['tbw']
    if sea: raise Fail(f'text block sits in empty parchment vs measured {mk} margins: {sea}')
    wear = rng0.uniform(*job['wear_range'])
    nh = None
    if job.get('note'):
        nh = GStream(*C7.NOTE[job['note']], xh=X * rng0.uniform(0.65, 0.8), skip=rng0.randrange(0, 60), whole_only=True)
        xl, xr_ = min(b[0] for b in p.boxes), max(b[2] for b in p.boxes)
        zout = (xr_ + X, top + 2 * X, W - 0.6 * X, ybot - 4 * X) if recto else (0.6 * X, top + 2 * X, xl - X, ybot - 4 * X)
        CUR_K[0] = 1.0; CUR_KEY[0] = None
        side_notes(p, nh, recto, xl, xr_, W, X, rng0, n_clusters=rng0.randint(2, 3))
    WR.WEAR = wear; op = p.ruling()
    # v6d: show-through OFF (a mirrored ghost of this page's own text is fake; no clean verso source available)
    info = dict(hands=dict(main=msname, gloss=(gh.m if gh else None), gloss_xh_ratio=(round(gh.xh / X, 3) if gh else None), note=(nh.m if nh else None)),
                text_bottom_frac=round(ybot / H, 3), margins_measured_on_page=meas, margins_target=dict(MG, key=mk), showthrough='off', rows=p.rules, ruling_opacity=op, paper_texture=dict(source_bands=ntex, coverage=cov, note='high-pass of blank areas of this codex, ink + 0.4 xh halo inpainted, zero weight there, clip 7%'), lines_dropped_extra_writing=mh.dropped_extra_writing + (gh.dropped_extra_writing if gh else 0), paper_target_rgb=[round(v) for v in paper], source_paper_rgb=list(mh.bg), ink_k=CUR_K[0] if not job.get('note') else INK_K.get(mk, 1.0), paper_source='median blank colour of 60 unused real train bands of this codex')
    finish(p, layout, recto, wear, info, job)

def codex_wear(P, rng, recto, lines, wear, tex, mottle=None):
    """v6d visible wear, strength = the page's sampled wear (range 0.25-0.70):
      * the codex's OWN blank-paper grain (real_texture) is re-applied with gain 0.5 + 1.6*wear (mottling grows with wear)
      * narrow gutter shadow and edge/corner darkening from wear.py, reach and depth scale with wear (local to the leaf
        edges; no page-wide light falloff / vignette, no handling-dirt corner blob)
      * clustered small foxing + paper fibre from wear.py; low-frequency tone variation (neutral-ish, not a yellow wash)
      NOT used: wear.py 'light' (page-wide vignette), 'stain' (big tide-line puddles), show-through (mirrored ghost).
    Contrast hard stop as before: foxing is weakened around any line it would push below the floor."""
    H, W = P.shape[:2]; g = np.random.default_rng(rng.randrange(1 << 30))
    L = WR.wear_layers(H, W, recto, wear, g)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    fore = (W - xx) if recto else xx; gutd = xx if recto else (W - xx)
    sides = [(fore, 1.0), (H - yy, 0.8), (yy, 0.35), (gutd, 0.15)]     # v6e: handling wear at fore-edge and foot, not a frame
    d = np.minimum.reduce([xx, W - xx, yy, H - yy]); reach = (20 + 110 * wear) * (0.6 + 0.8 * np.clip(WR.fbm((H, W), g, [300, 90], [1, .5]) * .5 + .5, 0, 1.4))
    edge = np.ones((H, W), np.float32)
    for dist, wgt in sides: edge *= 1 - wgt * (0.04 + 0.22 * wear) * np.exp(-dist / np.maximum(reach, 5))
    oc = [(W if recto else 0, 0), (W if recto else 0, H)]                 # the two outer corners only
    for cx_, cy_ in oc: edge *= 1 - (0.03 + 0.12 * wear) * np.exp(-np.hypot(xx - cx_, yy - cy_) / (60 + 200 * wear))
    gx = xx / W if recto else 1 - xx / W
    gut = 1 - (0.05 + 0.18 * wear) * np.exp(-gx / (0.02 + 0.04 * wear)) * (0.8 + 0.4 * (WR.fbm((H, W), g, [400, 120], [1, .4]) * .5 + .5))
    tone = 1 - 0.10 * wear * np.clip(0.5 + 0.7 * WR.fbm((H, W), g, [500, 150], [1, .6]), 0, 1.6)
    fib = 1 + (0.010 + 0.016 * wear) * cv2.GaussianBlur(g.standard_normal((H, W)).astype(np.float32), (0, 0), 2.5)     # isotropic fibre (no streaks)
    base = P * (1 + (0.6 + 1.2 * wear) * tex) * (edge * gut * fib)[..., None]
    if mottle is not None: base = base * (1 + (0.7 + 0.8 * wear) * (mottle - 1))     # codex's own band-to-band paper spread
    base = base * (1 - (1 - tone)[..., None] * np.array([0.8, 0.9, 1.0], np.float32))
    S = L['fox']; clean = (P * 255).mean(2)
    for it in range(4):
        img = (np.clip(base * S, 0, 1) * 255).mean(2)
        bad = [ln for ln in lines if WR.contrast(img, ln['box']) < 0.85 * WR.contrast(clean, ln['box'])]
        if not bad: break
        Wk = np.zeros((H, W), np.float32); m = 0
        for ln in bad:
            x0, y0, x1, y1 = ln['box']; m = max(m, int((y1 - y0) * 1.5)); Wk[max(0, y0 - m // 2):y1 + m // 2, max(0, x0 - m // 2):x1 + m // 2] = 1
        Wk = np.clip(cv2.GaussianBlur(Wk, (0, 0), max(4, m)) * 1.5, 0, 1); S = 1 - (1 - S) * (1 - 0.6 * Wk)[..., None]
    P = np.clip(base * S, 0, 1)
    P = np.clip(P + g.normal(0, 0.005 + 0.004 * wear, P.shape).astype(np.float32), 0, 1)
    img = (P * 255).mean(2); cs = [WR.contrast(img, l['box']) for l in lines]; c0s = [WR.contrast(clean, l['box']) for l in lines]
    WR.REPORT.update(contrast_floor=0.30, min_contrast=round(min(cs), 3), median_contrast=round(float(np.median(cs)), 3),
                     lines_below_floor_after=int(sum(c < 0.30 for c in cs)), of_which_faint_in_source_already=int(sum(c < 0.30 and c0 < 0.30 for c, c0 in zip(cs, c0s))),
                     wear_layers=f'codex grain x{0.6 + 1.2 * wear:.2f}, codex mottle x{0.7 + 0.8 * wear:.2f}, gutter, edge, fibre, foxing, tone (no vignette, no big stains, no show-through)')
    return P

def paper_of(P, lines):
    """paper colour measured the SAME way as on the real bands (ink.extract, A<0.02 pixels around main lines)"""
    px = []
    for l in [l for l in lines if l['role'] == 'main'][:40]:
        x0, y0, x1, y1 = l['box']; c = (np.clip(P[max(0, y0 - 10):y1 + 10, x0:x1], 0, 1) * 255).astype(np.uint8)[..., ::-1]
        A = ink.extract(c); b = c[(A < 0.02) & (c.mean(2) > 40)]
        if len(b) > 50: px.append(np.median(b, 0)[::-1])
    return np.median(px, 0) / 255

def plain_scan(P, rng, lines, wear):
    """v6d: NO page-wide vignette, gutter/edge darkening, light falloff, invented stains, foxing or tone wash.  The only
    paper structure is the real_texture grain copied from this codex's own blank band areas.  wear = sensor noise + a 4% paper darkening (calibration).  Reports the same contrast keys as wear.wear_scan."""
    g = np.random.default_rng(rng.randrange(1 << 30)); clean = (P * 255).mean(2)
    # no extra blur: the ink bands are real scans and already carry their own scan softness
    P = np.clip(P + g.normal(0, 0.005 + 0.003 * wear, P.shape).astype(np.float32), 0, 1)
    img = (P * 255).mean(2); cs = [WR.contrast(img, l['box']) for l in lines]; c0s = [WR.contrast(clean, l['box']) for l in lines]
    WR.REPORT.update(contrast_floor=0.30, min_contrast=round(min(cs), 3), median_contrast=round(float(np.median(cs)), 3),
                     lines_below_floor_after=int(sum(c < 0.30 for c in cs)), of_which_faint_in_source_already=int(sum(c < 0.30 and c0 < 0.30 for c, c0 in zip(cs, c0s))),
                     wear_layers='none (no vignette, stains, foxing, gutter, edge, tone)', stain_weakenings=0)
    return P

def finish(s, layout, recto, wear, info, job):
    page = s.page
    from medhw_copy.layout import Region, PageLayout, validate
    regs = [Region(rid, {'main': 'main', 'gloss': 'gloss'}.get(role, 'note'), i, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), 0, 1) for i, (rid, (role, b)) in enumerate(page.regions.items())]
    validate(PageLayout(layout, s.W, s.H, tuple(regs)))
    keys = [(l['dataset'], l['image'], tuple(l.get('char_span') or ())) for l in page.lines]; assert len(keys) == len(set(keys)), 'duplicate unit'
    WR.WEAR = wear; WR.REPORT.clear()
    P = codex_wear(page.P, s.rng, recto, page.lines, wear, s.tex, getattr(s, 'mottle', None))
    bx = np.array([l['box'] for l in page.lines]); x0, y0 = bx[:, :2].min(0); x1, y1 = bx[:, 2:].max(0)
    pap = paper_of(P, page.lines)
    tgt = np.array(info['paper_target_rgb'], np.float32) / 255 * (1 - 0.03 * wear)      # v6d: real unused-band paper, no hue shift
    P = np.clip(P * (tgt / np.maximum(pap, 1e-3))[None, None], 0, 1)
    pap2 = paper_of(P, page.lines) * 255
    if not (pap2[0] + 1.5 >= pap2[1] > pap2[2]): raise Fail(f'parchment not cream {pap2}')   # v6e: real Lisboa bands are R~=G>B
    rep = dict(WR.REPORT); g8 = (P * 255).mean(2)
    rep['min_contrast_after_calibration'] = round(min(WR.contrast(g8, l['box']) for l in page.lines), 3)
    if rep['median_contrast'] < 0.30: raise Fail(f"main ink too faint to read (median contrast {rep['median_contrast']}); source extraction loses strokes")
    if rep['lines_below_floor_after'] - rep['of_which_faint_in_source_already'] > 0: raise Fail(f'contrast hard stop: {rep}')
    out = (np.clip(P, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    cv2.imwrite(f'{OUT}/{s.name}.png', out); os.makedirs(OUT + '/preview', exist_ok=True)
    cv2.imwrite(f'{OUT}/preview/{s.name}.jpg', cv2.resize(out, (int(out.shape[1] * 1600 / out.shape[0]), 1600)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(dict(page=s.name, generator='gen.py (v6d)', layout=layout, seed=job['seed'], wear=round(wear, 3), wear_range=list(job['wear_range']),
                   size=[out.shape[1], out.shape[0]], recto=recto, background='crop (leaf only)', paper_measured_rgb=[round(float(v)) for v in pap2], **info,
                   contrast_check=rep, regions={k: dict(role=v[0], box=list(v[1])) for k, v in page.regions.items()}, lines=page.lines),
              open(f'{OUT}/{s.name}.json', 'w'), ensure_ascii=False, indent=1, default=float)
    print('OK', s.name, layout, out.shape, len(page.lines), 'lines, wear', round(wear, 2), 'text_bottom', info['text_bottom_frac'], rep, flush=True)

SO, LIS, AVR, LEH = 'Saint-Omer, BM 716, Tome 7', 'Lisboa, Bibi. nac., mss illum., 134', 'Avranches, Bibliothèque municipale, 0210', 'Le Havre, Bm 332'
BNF248 = ['15.BnFLatin248_f377r', '16.BnFLatin248_89r_Leuiticus']; FRIB = ['51.FribourgMsL84_f108v_Isaiah', '52.FribourgMsL84_60r_Ezechiel']
J = lambda name, seed, layout, d, ms, msname, note=None, recto=True, **k: dict(name=name, seed=seed, layout=layout, d=d, ms=ms, msname=msname, note=note, recto=recto, **k)
JOBS = [
    J('v6_saintomer_two_col', 601, 'two_col', CM, SO, SO, 'LL110'),
    J('v6_saintomer_outer_gloss', 602, ['two_col_outer_gloss', 'one_col_outer_gloss'], CM, SO, SO, 'Glouc', recto=False, skip=165, gloss_skip=290),
    J('v6_lisboa_heavy_gloss', 613, 'heavy_gloss', CM, LIS, LIS, 'Macon', skip=0, gloss_skip=140),
    J('v6_lisboa_glossed_single', 603, 'glossed_single', CM, LIS, LIS, 'Glouc', recto=False, skip=260, gloss_skip=330),
    J('v6_lisboa_two_col', 604, 'two_col', CM, LIS, LIS, 'LL106B', recto=False),
    J('v6_avranches_one_col_notes', 605, 'one_col', CM, AVR, AVR, 'Glouc', recto=False),
    J('v6_lehavre_one_col_notes', 606, 'one_col', CM, LEH, LEH, 'Macon'),
    J('v6_lehavre_one_col_notes_b', 607, 'one_col', CM, LEH, LEH, 'LL110', recto=False),
    J('v6_pbp_bnf248_two_col', 608, 'two_col', PBP, BNF248, 'Paris, BnF lat. 248 (PBP 15+16)', 'LL106B'),
    J('v6_pbp_fribourg', 609, ['two_col', 'one_col'], PBP, FRIB, 'Fribourg, BCU Ms. L 84 (PBP 51+52)', 'Macon', recto=False),
    # DROPPED 01:19 (reads as a fragment; file kept in keep_v6c):  J('v6_pbp_schaffhausen', 610, ['two_col', 'one_col'], PBP, '37.SchaffhausenMin6_f87v_IIKings', 'Schaffhausen Min. 6 (PBP 37)', 'Glouc'),
    J('v6_pbp_madrid', 611, ['two_col', 'one_col'], PBP, '30.Madrid12802_f373_Corinthios', 'Madrid 12802 (PBP 30)', 'LL110', recto=False),
    J('v6_BONUS_onb2160_carolingian', 612, ['two_col', 'one_col'], ONB, None, 'Wien, ÖNB Cod. 2160 (9th-c. CAROLINGIAN, not Gothic; bonus only)', 'Glouc'),
]
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('jobs', nargs='+'); ap.add_argument('--wear', nargs=2, type=float, default=[0.25, 0.70]); ap.add_argument('--out')
    a = ap.parse_args()
    if a.out: OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    for j in JOBS:
        if j['ms'] is None: j['ms'] = sorted({json.loads(l)['manuscript'] for l in open(f'/workspace/cs224v/extra_data/{ONB}/train.jsonl')})
    todo = JOBS if a.jobs == ['all'] else [j for j in JOBS if j['name'] in a.jobs]
    for j in todo:
        j = dict(j, wear_range=tuple(a.wear))
        try: build_any(j)
        except Fail as e:
            print('REJECTED', j['name'], e, flush=True); open(OUT + '/build_log.txt', 'a').write(f"REJECTED {j['name']}: {e}\n")
            os.makedirs(OUT + '/rejected', exist_ok=True)
            for ext in ('.png', '.json'):            # never delete: move an older render of this job aside
                if os.path.exists(f"{OUT}/{j['name']}{ext}"): os.replace(f"{OUT}/{j['name']}{ext}", f"{OUT}/rejected/{j['name']}{ext}")
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', j['name'], e, flush=True)
