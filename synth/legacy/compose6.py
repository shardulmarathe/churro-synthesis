"""v4b (round 2, after Claude consult): per-line source ink colour (no flat x0.8 darkening), ruled pitch from the hand's own ink height (~1.9-2.2 xh), no per-line tilt/pitch jitter, max 2 note hands per page, notes tilt <=4 deg, rails end with main text.
v4_human: fixes for the 'assembled' look. Real ink only, CPU, no fonts, labels = source GT.
- size by x-height relative to the leaf; column width is FITTED to the hand's natural line width (never blow lines up)
- honest justification: a column only takes lines whose natural width is 88-100% of the column (others are left
  unused; short lines only where the source line ends a sentence)
- per-hand ink colour measured from that manuscript's own scan
- crops with blobs / bars / neighbour fragments rejected
- notes scattered as later additions (many hands, sizes, tilts, collision-checked)
- per-page leaf: parchment tint from the main hand's own scan, varied aging, gutter shadow, optional show-through,
  varied backgrounds (dark cradle, grey card, tight crop)
- no unit used twice on a page"""
import json, sys, os, random, cv2, numpy as np
from scipy import ndimage as ndi
os.environ.setdefault('OUTDIR', os.path.dirname(os.path.abspath(__file__)) + '/out/v4_human')
import compose2 as C2
from compose import load_hand, Hand, scaled, Page, lowfreq, D
import blocklist as B, ink
CM, PBP = 'catmus_medieval_latin', 'paris_bible_project'
OUT = os.environ['OUTDIR']; os.makedirs(OUT, exist_ok=True)
is_body = lambda r: not any(k in r['role_raw'] for k in ('RunningTitle', 'Numbering', 'Interlinear'))
is_head = lambda r: 'Heading' in r['role_raw']

def clean(l):
    a = l['a']; h, w = a.shape
    dens = float((a > 0.3).mean())
    if not (0.03 < dens < 0.42): return False
    lab, n = ndi.label(a > 0.3)
    if n == 0: return False
    for i, s in enumerate(ndi.find_objects(lab), 1):
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start; ar = (lab[s] == i).sum()
        if ar > 0.35 * h * h and ar / (hh * ww) > 0.55: return False          # solid blob
        if ww > 2.5 * h and hh < 0.25 * h and ar / (hh * ww) > 0.5: return False  # bar / rule
    return True

_lc = {}
def line_colour(l):
    k = (l['d'], l['r']['image'])
    if k not in _lc:
        im = cv2.imread(f"{D}/{l['d']}/{l['r']['image']}"); c = None
        if im is not None:
            A = ink.extract(im); px = im[A > 0.6]
            if len(px) > 30: c = tuple(int(v) for v in np.clip(np.median(px, 0)[::-1] * 0.95, 8, 200))
        _lc[k] = c
    return _lc[k]
_col = {}
def hand_colour(d, m, L):
    if m in _col: return _col[m]
    inks, bgs = [], []
    for l in L[:25]:
        im = cv2.imread(f"{D}/{d}/{l['r']['image']}");
        if im is None: continue
        A = ink.extract(im); px = im[A > 0.7]; bg = im[(A < 0.02) & (im.mean(2) > 40)]
        if len(px) > 30: inks.append(np.median(px, 0))
        if len(bg) > 30: bgs.append(np.median(bg, 0))
    ic = np.median(inks, 0)[::-1] if inks else np.array([40, 28, 20]); bc = np.median(bgs, 0)[::-1] if bgs else np.array([225, 208, 175])
    _col[m] = (tuple(int(v) for v in np.clip(ic * 0.95, 10, 140)), tuple(int(v) for v in bc))
    return _col[m]

class H:
    """One hand at one size. width = natural p85 line width at that size (layout fits the ink)."""
    def __init__(s, d, m, xh, skip=0, keep=is_body):
        L = [l for l in load_hand(d, m) if keep(l['r']) and clean(l)][skip:]
        assert len(L) > 10, (m, len(L))
        s.d, s.m, s.L, s.i = d, m, L, 0
        med = float(np.median([l['xh'] for l in L])); s.s = xh / med; s.xh = xh
        s.width = float(np.percentile([l['w'] * s.s for l in L], 85))
        s.ink, s.bg = hand_colour(d, m, L)
        s.pitch = max(1.9 * xh, 0.88 * float(np.median([l['a'].shape[0] for l in L])) * s.s)
    def take(s, width, lo=0.88, allow_short=0.18, rng=None):
        j = s.i
        while j < len(s.L):
            l = s.L[j]; w = l['w'] * s.s
            if w <= width and (w >= lo * width or (l['r']['target'].rstrip()[-1:] in '.:;' and rng and rng.random() < allow_short)):
                s.i = j + 1; return l
            j += 1
        return None

def scan_leaf(P, rng, bg_kind, recto, main_bg):
    """page-level aging. P already has ink multiplied in."""
    H_, W_ = P.shape[:2]; yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    # gutter shadow on the binding side + a soft fold of light across (no geometry change)
    gx = xx / W_ if recto else 1 - xx / W_
    P = P * (1 - rng.uniform(0.10, 0.22) * np.exp(-gx / rng.uniform(0.035, 0.07)))[..., None]
    lx, ly = rng.uniform(0, 1), rng.uniform(0, 1)
    P = P * (1.05 - rng.uniform(0.08, 0.2) * np.hypot(xx / W_ - lx, yy / H_ - ly))[..., None]
    for _ in range(rng.randint(1, 5)):                                       # stains / foxing
        cx, cy, r = rng.uniform(0, W_), rng.uniform(0, H_), rng.uniform(30, 380)
        s = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))) * (0.4 + 0.6 * lowfreq((H_, W_), rng, 50))
        P = P * (1 - rng.uniform(0.04, 0.12) * s[..., None] * np.array([0.5, 0.9, 1.6], np.float32))
    ew = rng.uniform(40, 140) * (0.5 + lowfreq((H_, W_), rng, 250))
    d = np.minimum.reduce([xx, W_ - xx, yy, H_ - yy])
    P *= (rng.uniform(0.78, 0.92) + (1 - 0.85) * np.clip(d / ew, 0, 1))[..., None] ** np.array([1.0, 1.2, 1.6], np.float32)
    g = np.random.default_rng(rng.randrange(1 << 30))
    P = cv2.GaussianBlur(P, (0, 0), rng.uniform(0.5, 0.9))
    P += g.normal(0, rng.uniform(0.008, 0.016), P.shape).astype(np.float32)
    P = np.clip(P, 0, 1)
    pad = 0 if bg_kind == 'crop' else int(rng.uniform(50, 110))
    if pad == 0: return P, 0
    Hc, Wc = H_ + 2 * pad, W_ + 2 * pad
    base = {'dark': (0.11, 0.11, 0.12), 'grey': (0.55, 0.55, 0.56), 'blue': (0.22, 0.26, 0.32)}[bg_kind]
    can = np.ones((Hc, Wc, 3), np.float32) * np.array(base) * (0.85 + 0.25 * lowfreq((Hc, Wc), rng, 400))[..., None]
    def wob(n, amp):
        v = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, n).cumsum(); v = cv2.GaussianBlur(v.reshape(1, -1), (0, 0), rng.uniform(20, 80)).ravel()
        v -= v.mean(); return v / (np.abs(v).max() + 1e-6) * amp
    YY, XX = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
    t, b, l_, r_ = wob(Wc, rng.uniform(3, 12)), wob(Wc, rng.uniform(3, 14)), wob(Hc, rng.uniform(2, 10)), wob(Hc, rng.uniform(3, 14))
    m = ((YY > pad + t[None] + 2) & (YY < pad + H_ + b[None] - 2) & (XX > pad + l_[:, None] + 2) & (XX < pad + W_ + r_[:, None] - 2)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    sh = cv2.GaussianBlur(np.roll(m, (8, 6), (0, 1)), (0, 0), 12); can *= (1 - 0.45 * sh)[..., None]
    big = cv2.copyMakeBorder(P, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    return can * (1 - m[..., None]) + big * m[..., None], pad

class Pg:
    def __init__(s, name, seed, W, H, main_bg):
        s.name = name; s.rng = random.Random(seed); s.W, s.H = W, H; s.page = Page(W, H, s.rng); s.used = set(); s.boxes = []
        base = np.array(main_bg, np.float32) / 255 * s.rng.uniform(0.98, 1.04)
        P = np.ones((H, W, 3), np.float32) * base
        P *= (0.9 + 0.12 * lowfreq((H, W), s.rng, 500) + 0.05 * lowfreq((H, W), s.rng, 90) + 0.025 * lowfreq((H, W), s.rng, 20))[..., None]
        P += lowfreq((H, W), s.rng, 300)[..., None] * np.array([0, -0.02, -0.05], np.float32) * s.rng.uniform(0.5, 1.5)
        g = np.random.default_rng(s.rng.randrange(1 << 30))
        for _ in range(int(W * H / s.rng.uniform(4000, 12000))):
            x, y = int(g.integers(0, W)), int(g.integers(0, H)); cv2.circle(P, (x, y), int(g.integers(1, 3)), (P[y, x] * g.uniform(0.8, 0.93)).tolist(), -1)
        s.page.P = np.clip(P, 0, 1)
    def meta(s, l, extra=None):
        r = l['r']; m = dict(dataset=l['d'], manuscript=r['manuscript'], leaf=r['leaf'], unit=r['unit'], image=f"{D}/{l['d']}/{r['image']}", gt=r['target'], license=r['license'])
        if extra: m.update(extra)
        return m
    def put(s, l, A, base, x, y, col, rid, role, extra=None):
        if l['r']['unit'] in s.used: return None
        b = s.page.put(A, x, y, base, col, s.meta(l, extra), rid, role)
        if b: s.used.add(l['r']['unit']); s.boxes.append(b)
        return b
    def column(s, rid, role, h, x, y0, ymax, width=None, pm=(2.45, 2.65), wander=0.25, rubric=True, lo=0.88):
        width = width or h.width; rng = s.rng; pitch = h.pitch; y = y0 + h.xh * 1.9
        drift = rng.uniform(-0.15, 0.15)       # whole-column slope in degrees: one scribe, one ruling
        while y + h.xh * 1.9 < ymax:
            l = h.take(width, lo=lo, rng=rng)
            if l is None: break
            A, base = scaled(l, h.s); A, base = C2.rot(A, base, drift + rng.uniform(-0.05, 0.05))
            col = line_colour(l) or hand_colour(l['d'], l['r']['manuscript'], h.L)[0]
            if rubric and is_head(l['r']): col = rubric_colour(l)
            s.put(l, A, base, x + rng.uniform(-0.04, 0.04) * h.xh, y, col, rid, role)
            y += pitch
        return y
    def scatter_notes(s, zones, hands, n_clusters, prefix='note'):
        """later additions: clusters of 1-4 lines, random hand/size/tilt, collision-checked against all ink."""
        rng = s.rng; k = 0; tries = 0
        while k < n_clusters and tries < n_clusters * 12:
            tries += 1
            zx0, zy0, zx1, zy1 = rng.choice(zones); h = rng.choice(hands)
            nl = rng.choice([1, 1, 2, 2, 3, 4]); tilt = rng.choice([1, -1]) * rng.uniform(0.5, 4); x = rng.uniform(zx0, max(zx0 + 1, zx1 - 60)); y = rng.uniform(zy0, zy1)
            pl = []; yy = y; j0 = h.i
            for _ in range(nl):
                l = h.take(zx1 - x, lo=0.0, rng=rng)
                if l is None: break
                A, base = scaled(l, h.s); A, base = C2.rot(A, base, tilt + rng.uniform(-0.3, 0.3))
                bx = (x, yy - base, x + A.shape[1], yy - base + A.shape[0])
                if bx[3] > min(zy1 + 40, s.H - 12) or bx[2] > s.W - 12 or bx[0] < 12 or bx[1] < 12: break
                pl.append((l, A, base, x + rng.uniform(-6, 6), yy, bx)); yy += h.pitch
            if not pl: h.i = j0; continue
            U = (min(p[5][0] for p in pl) - 12, min(p[5][1] for p in pl) - 12, max(p[5][2] for p in pl) + 12, max(p[5][3] for p in pl) + 12)
            if any(U[0] < b[2] and b[0] < U[2] and U[1] < b[3] and b[1] < U[3] for b in s.boxes) or \
               any(U[0] < b[2] and b[0] < U[2] and U[1] < b[3] and b[1] < U[3] for (_, b) in [(r, v[1]) for r, v in s.page.regions.items()]):
                continue
            for (l, A, base, xx, yb, _) in pl: s.put(l, A, base, xx, yb, line_colour(l) or hand_colour(h.d, h.m, h.L)[0], f'{prefix}{k}', 'note')
            k += 1
    def folio(s, x, y, unit):
        L = [l for l in load_hand(CM, 'Paris, Archives nationales, LL 110') if l['r']['unit'] == unit]
        if L:
            l = L[0]; A, base = scaled(l, 30 / l['a'].shape[0]); s.put(l, A, base, x, y, hand_colour(CM, 'Paris, Archives nationales, LL 110', L)[0], 'folio', 'folio', dict(note='folio number, own region'))
    def showthrough(s, h, strength):
        """faint mirrored ghost of the main hand's OWN unused lines, as if from the verso; unlabeled, like real show-through."""
        rng = s.rng; ghost = np.zeros((s.H, s.W), np.float32); y = rng.uniform(100, 200)
        while y < s.H - 100:
            l = h.L[rng.randrange(len(h.L))]; A, base = scaled(l, h.s); A = A[:, ::-1]
            x = rng.uniform(80, max(81, s.W - A.shape[1] - 80)); yi = int(y); xi = int(x)
            hh, ww = min(A.shape[0], s.H - yi), min(A.shape[1], s.W - xi)
            ghost[yi:yi + hh, xi:xi + ww] = np.maximum(ghost[yi:yi + hh, xi:xi + ww], A[:hh, :ww]); y += h.xh * 2.6
        ghost = cv2.GaussianBlur(ghost, (0, 0), 2.2) * strength
        s.page.P *= (1 - ghost[..., None] * np.array([0.55, 0.6, 0.65], np.float32))
    def finish(s, layout, recto, bg_kind, info):
        page = s.page
        from medhw_copy.layout import Region, PageLayout, validate
        regs = [Region(rid, {'main': 'main', 'gloss': 'gloss'}.get(role, 'note'), i, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), 0, 1) for i, (rid, (role, b)) in enumerate(page.regions.items())]
        validate(PageLayout(layout, s.W, s.H, tuple(regs)))
        units = [l['unit'] for l in page.lines]; assert len(units) == len(set(units)), 'duplicate unit'
        P, pad = scan_leaf(page.P, s.rng, bg_kind, recto, None)
        img = (np.clip(P, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(f'{OUT}/{s.name}.png', img)
        cv2.imwrite(f'{OUT}/../preview/{s.name}.jpg', cv2.resize(img, (int(img.shape[1] * 1600 / img.shape[0]), 1600)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for ln in page.lines: ln['box'] = [v + pad for v in ln['box']]
        json.dump(dict(page=s.name, layout=layout, size=[img.shape[1], img.shape[0]], recto=recto, background=bg_kind, **info,
                       regions={k: dict(role=v[0], box=[c + pad for c in v[1]]) for k, v in page.regions.items()}, lines=page.lines),
                  open(f'{OUT}/{s.name}.json', 'w'), ensure_ascii=False, indent=1)
        print(s.name, layout, img.shape, len(page.lines), 'lines', len(page.regions), 'regions')

_rc = {}
def rubric_colour(l):
    k = l['r']['image']
    if k not in _rc:
        im = cv2.imread(f"{D}/{l['d']}/{k}"); A = ink.extract(im); px = im[A > 0.6]
        _rc[k] = tuple(int(v) for v in (np.median(px, 0)[::-1] * 0.85)) if len(px) > 20 else (140, 40, 30)
    return _rc[k]

def note_hands(xh, skipseed):
    pool = [(CM, 'Paris, Archives nationales, LL 106B'), (CM, 'Toronto, Thomas Fisher Rare Book Library, MSS 01125'),
            (CM, 'Mâcon, Archives de Saône et Loire, G 443'), (CM, 'Oxford, Christ Church Archives, D&C VI.1'),
            (CM, 'Oxford, Bodleian Library, MS. Top. Glouc. d. 2'), (CM, 'Paris, Archives nationales, LL 110')]
    r = random.Random(skipseed); out = []
    for d, m in pool:
        try: out.append(H(d, m, xh * r.uniform(0.75, 1.1), skip=r.randrange(0, 120)))
        except AssertionError: pass
    r.shuffle(out); return out[:2]

# ---------------- layouts ----------------
def ti(seed, recto, main, gloss, strip, name):
    rng0 = random.Random(seed)
    mh = H(*main, xh=rng0.uniform(28, 31)); gh = H(*gloss, xh=mh.xh / rng0.uniform(1.4, 1.55), skip=0 if recto else 300); sh = H(*strip, xh=gh.xh) if strip else gh
    Cw, Wg = mh.width, gh.width; Ws = sh.width if strip else 0.5 * Wg; g = int(gh.xh * 1.8)
    inner, outer = int(rng0.uniform(60, 90)), int(rng0.uniform(300, 380))
    oL, oR = (inner, outer) if recto else (outer, inner)
    W = int(oL + Wg + g + Cw + g + Ws + g + Cw + g + Wg + oR); Hh = int(W / rng0.uniform(0.64, 0.68))
    p = Pg(name, seed, W, Hh, mh.bg)
    top = int(rng0.uniform(110, 150)); nt = rng0.randint(5, 8); gp = gh.xh * 2.45
    xL = oL; xc0 = xL + Wg + g; xs = xc0 + Cw + g; xc1 = xs + Ws + g; xR = xc1 + Cw + g
    y0 = top + nt * gp + g
    nmain = sum(1 for l in mh.L if 0.88 * Cw <= l['w'] * mh.s <= Cw) // 2
    y1 = min(Hh - 420, y0 + nmain * mh.pitch + mh.xh)
    p.column('main0', 'main', mh, xc0, y0, y1, Cw, pm=(2.5, 2.6))
    p.column('main1', 'main', mh, xc1, y0, y1, Cw, pm=(2.5, 2.6))
    y1 = max(p.page.regions['main0'][1][3], p.page.regions['main1'][1][3]) + mh.xh
    # top band: gloss columns at rail width across the leaf, staggered heights like a real gloss that runs on
    span = xR + Wg - xL; n = max(2, int((span + g) // (Wg + g))); step = (span - Wg) / (n - 1)
    for j in range(n): p.column(f'gloss_top{j}', 'gloss', gh, xL + j * step, top + (rng0.randint(0, 2) * gp if 0 < j < n - 1 else 0), y0 - g, Wg, pm=(2.35, 2.5))
    p.column('gloss_left', 'gloss', gh, xL, y0, y1 + rng0.uniform(0, 2) * gp, Wg, pm=(2.35, 2.5))
    p.column('gloss_strip', 'gloss', sh, xs, y0, y1, Ws, pm=(2.35, 2.5), lo=0.6)
    p.column('gloss_right', 'gloss', gh, xR, y0, y1 + rng0.uniform(0, 2) * gp, Wg, pm=(2.35, 2.5))
    yb = max(b[3] for b in p.boxes) + g
    for j in range(n): p.column(f'gloss_bot{j}', 'gloss', gh, xL + j * step, yb, Hh - rng0.uniform(170, 260), Wg, pm=(2.35, 2.5))
    nh = note_hands(gh.xh, seed)
    zo = (xR + Wg + 30, y0 - 200, W - 20, Hh - 200) if recto else (20, y0 - 200, xL - 30, Hh - 200)
    p.scatter_notes([zo, zo, (xL, Hh - 240, W - oR, Hh - 40), (xL, 20, W - 300, top - 10)], nh, rng0.randint(8, 13))
    p.folio((W - oR // 2) if recto else (oL // 2 - 30), 70, 'train015427' if recto else 'train015305' if False else 'train015315')
    p.showthrough(mh, rng0.uniform(0.05, 0.1))
    p.finish('textus_inclusus_f60_v4', recto, rng0.choice(['dark', 'grey', 'blue']), dict(hands=dict(main=main[1], gloss=gloss[1], strip=strip[1] if strip else gloss[1] + ' (same gloss hand)', notes=[h.m for h in nh])))

def two_col(seed, main, name, outer_gloss=None, recto=True):
    rng0 = random.Random(seed)
    mh = H(*main, xh=rng0.uniform(24, 28)); g = int(mh.xh * 2.2)
    gh = H(*outer_gloss, xh=mh.xh / 1.45) if outer_gloss else None
    inner = int(rng0.uniform(110, 160)); outer = int(rng0.uniform(260, 330)) + (int(gh.width + g) if gh else 0)
    W = int(inner + 2 * mh.width + g + outer); Hh = int(W / rng0.uniform(0.67, 0.72))
    p = Pg(name, seed, W, Hh, mh.bg)
    x0 = inner if recto else outer; top = int(rng0.uniform(170, 230)); bot = Hh - int(rng0.uniform(300, 380))
    p.column('main0', 'main', mh, x0, top, bot); p.column('main1', 'main', mh, x0 + mh.width + g, top, bot)
    if gh:
        xg = x0 + 2 * mh.width + 2 * g if recto else x0 - g - gh.width
        p.column('gloss0', 'gloss', gh, xg, top - gh.xh * 2, bot + 3 * gh.xh, gh.width, pm=(2.35, 2.5))
    nh = note_hands(mh.xh * 0.6, seed)
    zout = (W - outer + (gh.width + 2 * g if gh and recto else 0) + 10, top, W - 20, bot) if recto else (20, top, outer - (gh.width + 2 * g if gh else 0) - 10, bot)
    p.scatter_notes([zout, zout, (x0, bot + 20, x0 + 2 * mh.width, Hh - 60), (x0, 30, W - 200, top - 20)], nh, rng0.randint(5, 10))
    p.folio(W - 170 if recto else 60, 80, 'train015266')
    p.showthrough(mh, rng0.uniform(0.04, 0.09))
    p.finish('two_col_gloss_outer_v4' if gh else 'two_col_v4', recto, rng0.choice(['dark', 'grey', 'crop']), dict(hands=dict(main=main[1], gloss=outer_gloss[1] if gh else None, notes=[h.m for h in nh])))

def one_col(seed, main, name, recto, glossrails=None):
    rng0 = random.Random(seed)
    mh = H(*main, xh=rng0.uniform(25, 29)); g = int(mh.xh * 1.6)
    gh = H(*glossrails, xh=mh.xh / 1.5) if glossrails else None
    rail = gh.width if gh else 0
    inner = int(rng0.uniform(110, 150)); outer = int(rng0.uniform(380, 470))
    W = int(inner + (rail + g) * (2 if gh else 0) + mh.width + outer); Hh = int(W / rng0.uniform(0.67, 0.72))
    p = Pg(name, seed, W, Hh, mh.bg)
    x = (inner if recto else outer) + (rail + g if gh else 0); top = int(rng0.uniform(170, 220)); bot = Hh - int(rng0.uniform(280, 360))
    yend = p.column('main0', 'main', mh, x, top, bot)
    if gh:
        p.column('gloss0', 'gloss', gh, x - g - rail, top - gh.xh, yend + gh.xh * 3, rail, pm=(2.35, 2.5))
        p.column('gloss1', 'gloss', gh, x + mh.width + g, top - gh.xh, yend + gh.xh * 2, rail, pm=(2.35, 2.5))
    nh = note_hands(mh.xh * 0.6, seed)
    xr0 = x + mh.width + (g + rail + g if gh else g)
    zout = (xr0 + 10, top - 60, W - 15, bot) if recto else (15, top - 60, x - (rail + 2 * g if gh else g) - 10, bot)
    p.scatter_notes([zout, zout, zout, (x - 40, yend + 30, x + mh.width, Hh - 50), (x, 30, x + mh.width, top - 20)], nh, rng0.randint(9, 15))
    p.folio(W - 170 if recto else 60, 80, 'train015371')
    p.showthrough(mh, rng0.uniform(0.04, 0.1))
    p.finish('glossed_single_v4' if gh else 'one_col_notes_v4', recto, rng0.choice(['dark', 'grey', 'blue', 'crop']), dict(hands=dict(main=main[1], gloss=glossrails[1] if gh else None, notes=[h.m for h in nh])))

JOBS = {
 'ti_recto': lambda: ti(201, True, (CM, 'Saint-Omer, BM 716, Tome 7'), (CM, 'Lisboa, Bibi. nac., mss illum., 134'), (PBP, '15.BnFLatin248_f377r'), 'v4b_ti_recto'),
 'ti_verso': lambda: ti(202, False, (CM, 'Oxford, Christ Church Archives, D&C VI.1'), (CM, 'Lisboa, Bibi. nac., mss illum., 134'), (PBP, '16.BnFLatin248_89r_Leuiticus'), 'v4b_ti_verso'),
 'two_col': lambda: two_col(203, (CM, 'Saint-Omer, BM 716, Tome 7'), 'v4b_two_col'),
 'two_col_gloss': lambda: two_col(204, (CM, 'Oxford, Christ Church Archives, D&C VI.1'), 'v4b_two_col_outer_gloss', outer_gloss=(CM, 'Lisboa, Bibi. nac., mss illum., 134'), recto=False),
 'glossed_single': lambda: one_col(205, (CM, 'Avranches, Bibliothèque municipale, 0210'), 'v4b_glossed_single', True, glossrails=(PBP, '30.Madrid12802_f373_Corinthios')),
 'one_col_notes': lambda: one_col(206, (CM, 'Edimburgh, National Library of Scotland, Adv. ms. 34.5.3'), 'v4b_one_col_notes', False),
}
if __name__ == '__main__':
    for j in sys.argv[1:]:
        try: JOBS[j]()
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', j, e)
