"""v5_wear: same page as v5 (same seed -> same lines, same boxes, same labels), only the leaf changes with one
parameter wear in [0,1]. CPU only, real ink only.
 - ink: each stroke keeps its own darkness/colour from the scan (per-pixel transmittance T = scan / local paper),
   mixed with the old flat colour only at low wear (k = min(1, 0.55 + wear)); no per-letter jitter; rubrics = source red.
 - leaf: irregular tide-line water stains near gutter / lower corners, clustered irregular foxing, uneven edge and corner
   darkening, heavier gutter shadow, varied lighting, stronger show-through, paper fibre; all scale with wear.
 - wear >= 0.5: a few extra later notes (real allowed train lines, labelled, collision-checked).
 - hard stop: every labelled line must keep ink clearly darker than the local paper; stains are weakened where not.
Usage: python3 wear.py two_col 0.15 0.5 0.85"""
import os, sys, json, random, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import compose7 as C7, compose6 as C6, compose2 as C2, compose as C0, ink
from compose import lowfreq, D
OUTW = HERE + '/out/v5_wear'; os.makedirs(OUTW, exist_ok=True)
C7.OUT = OUTW
WEAR = 0.0; ANG = {}; CUR_T = [None]; REPORT = {}

# ---------- per-stroke ink from the scan ----------
_src = {}
def source_T(l):
    """per-pixel transmittance of the line's own scan, aligned with load_hand's alpha (same column crop)."""
    k = (l['d'], l['r']['image'])
    if k not in _src:
        im = cv2.imread(f"{D}/{l['d']}/{l['r']['image']}").astype(np.float32)
        A = ink.extract(im.astype(np.uint8)); tb = ink.tight(A)
        g = im.mean(2)
        bgm = cv2.medianBlur(np.clip(im, 0, 255).astype(np.uint8), 2 * (max(3, im.shape[0] // 3) // 2) + 1).astype(np.float32)
        bgm = cv2.GaussianBlur(bgm, (0, 0), 3)
        paper = np.where(A[..., None] < 0.05, im, bgm)
        paper = cv2.blur(paper, (31, 31))
        T = np.clip(im / np.maximum(paper, 1), 0.02, 1.0)[..., ::-1]        # RGB
        _src[k] = T[:, tb[0]:tb[1]]
    return _src[k]

_orig_piece = C7.Stream._piece
def _piece(s, l, i0, i1, x0, x1):
    p = _orig_piece(s, l, i0, i1, x0, x1)
    if p is None: return p
    T = source_T(l)[:, x0:x1]; a = l['a'][:, x0:x1]; tb = ink.tight(a)
    T = T[:, tb[0]:tb[1]]
    p['T'] = cv2.resize(T, (p['a'].shape[1], p['a'].shape[0]), interpolation=cv2.INTER_AREA)
    return p
C7.Stream._piece = _piece

_orig_rot = C2.rot
def rot(A, base, deg):
    out = _orig_rot(A, base, deg); ANG[id(out[0])] = (deg, A.shape, base); return out
C7.C2.rot = rot

def rotT(T, A_shape, base, deg):
    if abs(deg) < 1e-3: return T
    h, w = A_shape; pad = int(abs(np.sin(np.radians(deg))) * w) + 4
    big = np.ones((h + 2 * pad, w, 3), np.float32); big[pad:pad + h] = T
    M = cv2.getRotationMatrix2D((w / 2, pad + base), deg, 1.0)
    return cv2.warpAffine(1 - big, M, (w, h + 2 * pad), flags=cv2.INTER_LINEAR)[..., :3] * -1 + 1

_orig_pg_put = C7.Pg.put
def pg_put(s, l, A, base, x, y, col, rid, role, extra=None):
    T = l.get('T')
    if T is not None:
        a = ANG.get(id(A))
        if a is not None and a[1] == T.shape[:2]: T = rotT(T, a[1], a[2], a[0])
        if T.shape[:2] != A.shape: T = None
    CUR_T[0] = T
    try: return _orig_pg_put(s, l, A, base, x, y, col, rid, role, extra)
    finally: CUR_T[0] = None
C7.Pg.put = pg_put

_orig_page_put = C0.Page.put
def page_put(self, A, x, ybase, base, color, meta, rid, role):
    T = CUR_T[0]
    if T is None: return _orig_page_put(self, A, x, ybase, base, color, meta, rid, role)
    # same bookkeeping as Page.put (dup check, rng use, boxes), but ink = the stroke's own scan darkness
    k = (meta.get('dataset'), meta.get('image') or meta.get('unit'), tuple(meta.get('char_span') or ()))
    if not hasattr(self, '_used'): self._used = {}
    sp = meta.get('char_span'); prev = self._used.get(k[:2], [])
    if any(p is None or sp is None or (sp[0] < p[1] and p[0] < sp[1]) for p in prev): return None
    y = int(round(ybase - base)); x = int(round(x)); h, w = A.shape
    ya, yb, xa, xb = max(0, y), min(self.H, y + h), max(0, x), min(self.W, x + w)
    Ac = A[ya - y:yb - y, xa - x:xb - x]; Tc = T[ya - y:yb - y, xa - x:xb - x]
    lowfreq(Ac.shape, self.rng, 18)                                   # keep the rng stream identical to v5
    kmix = min(1.0, 0.55 + WEAR)
    c = np.array(color, np.float32)[None, None] / 255
    flat = 1 - np.clip(Ac, 0, 1)[..., None] * (1 - c)
    m = np.clip(Ac * 1.7, 0, 1)[..., None]
    own = 1 - m * (1 - Tc)
    self.P[ya:yb, xa:xb] *= (1 - kmix) * flat + kmix * own
    ys, xs = np.where(Ac > 0.15)
    box = (int(xa + xs.min()), int(ya + ys.min()), int(xa + xs.max() + 1), int(ya + ys.max() + 1)) if len(xs) else None
    if box:
        self._used.setdefault(k[:2], []).append(sp)
        meta = dict(meta, region=rid, role=role, box=box); self.lines.append(meta)
        rb = self.regions.get(rid, (role, box))[1]
        self.regions[rid] = (role, (min(rb[0], box[0]), min(rb[1], box[1]), max(rb[2], box[2]), max(rb[3], box[3])))
    return box
C0.Page.put = page_put

_orig_show = C7.Pg.showthrough
def showthrough(s, h, strength):
    """stronger but softer show-through: more blur so it reads as a ghost, never as legible writing."""
    rng = s.rng; ghost = np.zeros((s.H, s.W), np.float32); y = rng.uniform(100, 200)
    while y < s.H - 100:
        l = h.L[rng.randrange(len(h.L))]; A = cv2.resize(l['a'], (max(1, int(l['a'].shape[1] * h.xh / l['xh'])), max(1, int(l['a'].shape[0] * h.xh / l['xh'])))); A = A[:, ::-1]
        x = rng.uniform(80, max(81, s.W - A.shape[1] - 80)); yi = int(y); xi = int(x)
        hh, ww = min(A.shape[0], s.H - yi), min(A.shape[1], s.W - xi)
        ghost[yi:yi + hh, xi:xi + ww] = np.maximum(ghost[yi:yi + hh, xi:xi + ww], A[:hh, :ww]); y += h.pitch
    ghost = cv2.GaussianBlur(ghost, (0, 0), 2.6 + 3.0 * WEAR) * strength * (1 + 1.6 * WEAR)
    REPORT['showthrough_strength'] = round(strength * (1 + 1.6 * WEAR), 3); REPORT['showthrough_blur_px'] = round(2.6 + 3.0 * WEAR, 1)
    s.page.P *= (1 - ghost[..., None] * np.array([0.55, 0.6, 0.65], np.float32))
C7.Pg.showthrough = showthrough

# ---------- the leaf ----------
def fbm(shape, g, scales, weights):
    H, W = shape; out = np.zeros(shape, np.float32)
    for sc, wt in zip(scales, weights):
        n = g.standard_normal((max(2, int(H / sc) + 2), max(2, int(W / sc) + 2))).astype(np.float32)
        out += wt * cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
    return out / sum(weights)

def wear_layers(H, W, recto, wear, g):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx = xx / W if recto else 1 - xx / W
    gut = 1 - (0.08 + 0.32 * wear) * np.exp(-gx / (0.03 + 0.06 * wear)) * (0.8 + 0.4 * (fbm((H, W), g, [400, 120], [1, .4]) * .5 + .5))
    lx, ly = g.uniform(0.1, 0.9), g.uniform(0.1, 0.9)
    light = 1.04 - (0.06 + 0.22 * wear) * np.hypot(xx / W - lx, yy / H - ly) + 0.03 * wear * fbm((H, W), g, [700], [1])
    # uneven edge / corner darkening: distance to edge with a noisy reach, corners extra
    d = np.minimum.reduce([xx, W - xx, yy, H - yy])
    reach = (30 + 160 * wear) * (0.6 + 0.8 * np.clip(fbm((H, W), g, [300, 90], [1, .5]) * .5 + .5, 0, 1.4))
    edge = 1 - (0.06 + 0.36 * wear) * np.exp(-d / np.maximum(reach, 5))
    cd = np.minimum.reduce([np.hypot(xx, yy), np.hypot(W - xx, yy), np.hypot(xx, H - yy), np.hypot(W - xx, H - yy)])
    edge *= 1 - (0.04 + 0.30 * wear) * np.exp(-cd / (120 + 300 * wear))
    # handling dirt in the lower outer corner (where the leaf is turned), irregular, grows with wear
    ox = (W if recto else 0); thumb = np.exp(-np.hypot((xx - ox) / (0.22 * W), (yy - H) / (0.16 * H)) ** 1.5) * np.clip(0.6 + 0.6 * fbm((H, W), g, [160, 50], [1, .5]), 0, 1.5)
    edge *= 1 - 0.20 * max(0.0, wear - 0.3) * thumb
    tone = 1 - 0.12 * wear * np.clip(0.7 + 0.5 * fbm((H, W), g, [600, 200], [1, .5]), 0, 1.5)
    # tide-line water stains: irregular blobs from thresholded fbm, near the gutter and lower corners
    stain = np.ones((H, W, 3), np.float32); nst = int(round(1 + 4 * wear))
    anchors = [((0.0 if recto else 1.0), g.uniform(0.3, 0.9)), (g.uniform(0, 0.2) if recto else g.uniform(0.8, 1.0), 1.0), ((0.9 if recto else 0.1), 1.0), (g.uniform(0, 1), 1.0), ((0.0 if recto else 1.0), g.uniform(0.0, 0.3))]
    for i in range(nst):
        ax, ay = anchors[i % len(anchors)]; R = min(H, W) * g.uniform(0.12, 0.22 + 0.25 * wear)
        dd = np.hypot((xx - ax * W) / R, (yy - ay * H) / (R * g.uniform(0.7, 1.4)))
        f = dd + 0.30 * fbm((H, W), g, [R / 1.5, R / 5], [1, .35]) + 0.02 * fbm((H, W), g, [R / 40], [1])
        inside = np.clip((1.0 - f) * 3, 0, 1) * (0.6 + 0.4 * np.clip(f, 0, 1))    # interior, darker toward the rim
        rim = np.where(f < 1.0, np.exp(-np.clip((1.0 - f) / 0.06, 0, 50)), 0) * np.clip((1.06 - f) / 0.06, 0, 1)   # sharp outer tide line, fading inward
        rim2 = 0.35 * np.where(f < 0.85, np.exp(-np.clip((0.85 - f) / 0.05, 0, 50)), 0) * np.clip((0.9 - f) / 0.05, 0, 1)
        amt = (0.03 + 0.20 * wear) * g.uniform(0.7, 1.2)
        tint = np.array([0.35, 0.65, 1.25], np.float32)                   # brownish: blue drops most
        stain *= 1 - (amt * inside + 1.4 * amt * (rim + rim2 * (wear > 0.4)))[..., None] * tint
    # clustered foxing: irregular small spots grouped around a few centres
    fox = np.ones((H, W, 3), np.float32); ncl = int(round(1 + 10 * wear))
    for _ in range(ncl):
        cx, cy = g.uniform(0, W), g.uniform(0, H); spread = g.uniform(40, 180)
        for _ in range(int(g.integers(4, 10 + int(70 * wear)))):
            px, py = cx + g.normal(0, spread), cy + g.normal(0, spread); r = g.uniform(2.0, 5 + 13 * wear)
            x0, x1, y0, y1 = int(max(0, px - 3 * r)), int(min(W, px + 3 * r + 1)), int(max(0, py - 3 * r)), int(min(H, py + 3 * r + 1))
            if x1 <= x0 or y1 <= y0: continue
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            n = g.standard_normal((y1 - y0, x1 - x0)).astype(np.float32); n = cv2.GaussianBlur(n, (0, 0), max(0.6, r / 3))
            sh = np.hypot((sx - px) / r, (sy - py) / (r * g.uniform(0.6, 1.5))) + 0.8 * n / (np.abs(n).max() + 1e-6)
            spot = np.clip(1.0 - sh, 0, 1) ** 0.7 * g.uniform(0.10, 0.20 + 0.30 * wear)
            fox[y0:y1, x0:x1] *= 1 - spot[..., None] * np.array([0.25, 0.6, 1.1], np.float32)
    fibre = 1 + (0.012 + 0.02 * wear) * cv2.GaussianBlur(g.standard_normal((H, W)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=1.2)
    return dict(gut=gut, light=light, edge=edge, stain=stain, fox=fox, fibre=fibre, tone=tone)

def contrast(img, box):
    x0, y0, x1, y1 = box; h = y1 - y0; H, W = img.shape
    region = img[y0:y1, x0:x1]
    if region.size < 20: return 1.0
    inkv = np.percentile(region, 8)
    X0, Y0, X1, Y1 = max(0, x0 - h), max(0, y0 - h // 2), min(W, x1 + h), min(H, y1 + h // 2)
    ring = img[Y0:Y1, X0:X1]
    paper = np.percentile(ring, 70)
    return float((paper - inkv) / max(paper, 1e-3))

def wear_scan(P, rng, bg_kind, recto, lines, pad):
    H_, W_ = P.shape[:2]; g = np.random.default_rng(rng.randrange(1 << 30))
    L = wear_layers(H_, W_, recto, WEAR, g)
    base = P * L['gut'][..., None] * L['light'][..., None] * L['edge'][..., None] * L['fibre'][..., None]
    base = base * (1 - (1 - L['tone'])[..., None] * np.array([0.0, 0.45, 1.0], np.float32))   # yellowing/browning
    S = L['stain'] * L['fox']
    floor = 0.30; weakened = 0; fails0 = []
    clean_g = (base * 255).mean(2)
    for it in range(4):
        img = (np.clip(base * S, 0, 1) * 255).mean(2); bad = []
        for ln in lines:
            c = contrast(img, ln['box']); c0 = contrast(clean_g, ln['box'])
            if (c < floor and c0 >= floor) or c < 0.85 * c0: bad.append((ln, c, c0))
        if it == 0: fails0 = len(bad)
        if not bad: break
        Wk = np.zeros((H_, W_), np.float32); m = 0
        for ln, c, c0 in bad:                                  # weaken the stain around this line (feathered, no hard patch)
            x0, y0, x1, y1 = ln['box']; m = max(m, int((y1 - y0) * 1.5))
            Wk[max(0, y0 - m // 2):y1 + m // 2, max(0, x0 - m // 2):x1 + m // 2] = 1; weakened += 1
        Wk = np.clip(cv2.GaussianBlur(Wk, (0, 0), max(4, m)) * 1.5, 0, 1)
        S = 1 - (1 - S) * (1 - 0.6 * Wk)[..., None]
    img = (np.clip(base * S, 0, 1) * 255).mean(2)
    cs = [contrast(img, ln['box']) for ln in lines]; c0s = [contrast(clean_g, ln['box']) for ln in lines]
    REPORT.update(contrast_floor=floor, min_contrast=round(min(cs), 3), median_contrast=round(float(np.median(cs)), 3),
                  min_ratio_vs_unstained=round(min(c / max(c0, 1e-3) for c, c0 in zip(cs, c0s)), 3),
                  lines_failing_before_weakening=fails0, stain_weakenings=weakened,
                  lines_below_floor_after=int(sum(c < floor for c in cs)), of_which_faint_in_source_already=int(sum(c < floor and c0 < floor for c, c0 in zip(cs, c0s))),
                  lines_losing_over_15pct_contrast=int(sum(c < 0.85 * c0 for c, c0 in zip(cs, c0s))))
    P = np.clip(base * S, 0, 1)
    P = cv2.GaussianBlur(P, (0, 0), 0.6 + 0.3 * WEAR)
    P = np.clip(P + g.normal(0, 0.006 + 0.004 * WEAR, P.shape).astype(np.float32), 0, 1)
    if pad == 0: return P, 0
    # same canvas recipe as v5 scan_leaf, with the original pad
    Hc, Wc = H_ + 2 * pad, W_ + 2 * pad
    basec = {'dark': (0.11, 0.11, 0.12), 'grey': (0.55, 0.55, 0.56), 'blue': (0.22, 0.26, 0.32)}[bg_kind]
    can = np.ones((Hc, Wc, 3), np.float32) * np.array(basec) * (0.85 + 0.25 * lowfreq((Hc, Wc), rng, 400))[..., None]
    def wob(n, amp):
        v = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, n).cumsum(); v = cv2.GaussianBlur(v.reshape(1, -1), (0, 0), rng.uniform(20, 80)).ravel()
        v -= v.mean(); return v / (np.abs(v).max() + 1e-6) * amp
    YY, XX = np.mgrid[0:Hc, 0:Wc].astype(np.float32); k = 1 + 1.5 * WEAR
    t, b, l_, r_ = wob(Wc, rng.uniform(3, 12) * k), wob(Wc, rng.uniform(3, 14) * k), wob(Hc, rng.uniform(2, 10) * k), wob(Hc, rng.uniform(3, 14) * k)
    m = ((YY > pad + t[None] + 2) & (YY < pad + H_ + b[None] - 2) & (XX > pad + l_[:, None] + 2) & (XX < pad + W_ + r_[:, None] - 2)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    sh = cv2.GaussianBlur(np.roll(m, (8, 6), (0, 1)), (0, 0), 12); can *= (1 - 0.45 * sh)[..., None]
    big = cv2.copyMakeBorder(P, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    return can * (1 - m[..., None]) + big * m[..., None], pad

ORIG = {}
_orig_finish = C7.Pg.finish
def finish(s, layout, recto, bg_kind, info):
    o = ORIG['json']; pad = (o['size'][0] - s.W) // 2
    assert o['size'][1] - s.H == 2 * pad, ('canvas mismatch', o['size'], s.W, s.H)
    bg_kind = o['background']
    n_before = len(s.page.lines)
    if WEAR >= 0.5:                                          # a few more later notes, real labelled lines
        X = np.median([l['box'][3] - l['box'][1] for l in s.page.lines]) / 2.2
        tb = [l['box'] for l in s.page.lines if l['role'] in ('main', 'gloss')]
        x0b = min(b[0] for b in tb); x1b = max(b[2] for b in tb); y0b = min(b[1] for b in tb); y1b = max(b[3] for b in tb)
        zones = [(18, 30, x0b - X, s.H - 30), (x1b + X, 30, s.W - 18, s.H - 30), (x0b, y1b + X, x1b, s.H - 30), (x0b, 20, x1b, y0b - X)]
        h = C7.Stream(*ORIG['note'], xh=X * 0.55, skip=ORIG.get('note_skip', 150))
        s.notes(zones, h, int(round(2 + 12 * (WEAR - 0.5))), prefix='latenote', maxlines=2, tilt=6)
    page = s.page
    from medhw_copy.layout import Region, PageLayout, validate
    regs = [Region(rid, {'main': 'main', 'gloss': 'gloss'}.get(role, 'note'), i, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), 0, 1) for i, (rid, (role, b)) in enumerate(page.regions.items())]
    validate(PageLayout(layout, s.W, s.H, tuple(regs)))
    keys = [(l['dataset'], l['image'], tuple(l.get('char_span') or ())) for l in page.lines]; assert len(keys) == len(set(keys)), 'duplicate unit'
    P, pad2 = wear_scan(page.P, s.rng, bg_kind, recto, page.lines, pad)
    img = (np.clip(P, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    cv2.imwrite(f'{OUTW}/{s.name}.png', img)
    cv2.imwrite(f'{HERE}/out/preview/{s.name}.jpg', cv2.resize(img, (int(img.shape[1] * 1600 / img.shape[0]), 1600)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for ln in page.lines: ln['box'] = [v + pad2 for v in ln['box']]
    json.dump(dict(page=s.name, source_page=o['page'], wear=WEAR, layout=layout, size=[img.shape[1], img.shape[0]], pad=pad2, recto=recto, background=bg_kind, **info,
                   lines_from_source_page=n_before, extra_late_notes=len(page.lines) - n_before, contrast_check=dict(REPORT),
                   regions={k: dict(role=v[0], box=[c + pad2 for c in v[1]]) for k, v in page.regions.items()}, lines=page.lines),
              open(f'{OUTW}/{s.name}.json', 'w'), ensure_ascii=False, indent=1)
    print(s.name, img.shape, len(page.lines), 'lines', 'extra', len(page.lines) - n_before, REPORT)
C7.Pg.finish = finish

def run(page, wear):
    global WEAR; WEAR = float(wear); REPORT.clear(); ANG.clear()
    tag = f'{int(round(wear * 100)):03d}'
    if page == 'two_col':
        ORIG['json'] = json.load(open(HERE + '/out/v5_human/v5_two_col.json')); ORIG['note'] = C7.NOTE['LL110']; ORIG['note_skip'] = 120
        C7.two_col(303, (C7.CM, 'Saint-Omer, BM 716, Tome 7'), ['LL110', 'LL106B'], f'v5_two_col_wear_{tag}')
    elif page == 'ti_recto':
        ORIG['json'] = json.load(open(HERE + '/out/v5_human/v5_ti_recto.json')); ORIG['note'] = C7.NOTE['LL106B']; ORIG['note_skip'] = 70
        C7.f60(301, True, (C7.PBP, C7.BNF248, dict(name='Paris, BnF lat. 248 (PBP 15+16)')), (C7.PBP, '43.BritishLibRoyal1DI_f241_Psalms'), (C7.CM, C7.ADD3020), C7.NOTE['LL106B'], f'v5_ti_recto_wear_{tag}')
if __name__ == '__main__':
    pg = sys.argv[1]
    for w in sys.argv[2:]: run(pg, float(w))
