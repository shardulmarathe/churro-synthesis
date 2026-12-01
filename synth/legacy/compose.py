"""Real-ink look test: textus-inclusus page (two columns + gloss around + notes + folio + initial).
Order: ink only -> layout fitted to ink widths -> one parchment, whole-page aging. CPU only.
Every ink line is a whole real line (no squeezing, no cuts) except the initial: its first letter's
ink is removed and the same letter is painted as a coloured initial; the line label keeps the letter."""
import json, sys, random, os, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import ink, blocklist as B
sys.path.insert(0, os.path.dirname(__file__) + '/medhw_copy/..')
from medhw_copy.layout import Region, PageLayout, validate   # our medhw invariant (copied, not edited in place)

D = '/workspace/cs224v/extra_data'
OUT = os.path.dirname(os.path.abspath(__file__)) + '/out'
os.makedirs(OUT, exist_ok=True)
FONT = '/usr/share/fonts/truetype/sand-box/google/Cardo/Cardo-Bold.ttf'

import pickle, hashlib
CACHE = os.path.dirname(os.path.abspath(__file__)) + '/inkcache'
def load_hand(d, m, skip=0):
    os.makedirs(CACHE, exist_ok=True)
    cp = f"{CACHE}/{hashlib.md5((d + '|' + m).encode()).hexdigest()}.pkl"
    if os.path.exists(cp):
        out = pickle.load(open(cp, 'rb'))
        for o in out: o['a'] = o['a'].astype(np.float32) / 255
        out = [o for o in out if B.blocked(o['r']) is None]      # re-check with the current blocklist every time
        return out[skip:]
    out = _load_hand(d, m)
    pickle.dump([dict(o, a=(o['a'] * 255).astype(np.uint8)) for o in out], open(cp, 'wb'))
    return out[skip:]

def _load_hand(d, m):
    rows = [json.loads(l) for l in open(f'{D}/{d}/train.jsonl')]
    rows = [r for r in rows if r['manuscript'] == m]
    out = []
    for r in rows:
        why = B.blocked(r)
        assert not B.bad_ms(r['manuscript'])
        if why: continue
        img = cv2.imread(f"{D}/{d}/{r['image']}")
        if img is None: continue
        a = ink.extract(img); tb = ink.tight(a)
        if tb is None or not r['target'].strip(): continue
        t, b = ink.core_band(a)
        if b - t < 4: continue
        out.append(dict(r=r, d=d, a=a[:, tb[0]:tb[1]], xh=b - t, base=b, w=tb[1] - tb[0]))
    return out

class Hand:
    def __init__(self, lines, xh_target):
        self.lines = lines; self.i = 0
        med = float(np.median([l['xh'] for l in lines]))
        self.s = xh_target / med; self.xh = xh_target
        self.natw = float(np.percentile([l['w'] * self.s for l in lines], 92))
    def take(self, maxw=None):
        while self.i < len(self.lines):
            l = self.lines[self.i]; self.i += 1
            if maxw is None or l['w'] * self.s <= maxw: return l
            self.skipped = getattr(self, 'skipped', 0) + 1
        return None

def scaled(l, s):
    a = l['a']; h, w = a.shape
    return cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA), l['base'] * s

class Page:
    def __init__(self, W, H, rng):
        self.W, self.H, self.rng = W, H, rng
        self.P = parchment(W, H, rng); self.lines = []; self.regions = {}
    def put(self, A, x, ybase, base, color, meta, rid, role):
        # v5 hygiene: never place the same source unit (or the same char span of it) twice on one page
        k = (meta.get('dataset'), meta.get('image') or meta.get('unit'), tuple(meta.get('char_span') or ()))   # PBP unit ids repeat across leaves: key on image
        if not hasattr(self, '_used'): self._used = {}
        if meta.get('unit') is not None:
            sp = meta.get('char_span'); prev = self._used.get(k[:2], [])
            if any(p is None or sp is None or (sp[0] < p[1] and p[0] < sp[1]) for p in prev): return None
        y = int(round(ybase - base)); x = int(round(x))
        h, w = A.shape
        ya, yb, xa, xb = max(0, y), min(self.H, y + h), max(0, x), min(self.W, x + w)
        A = A[ya - y:yb - y, xa - x:xb - x]
        flow = 0.82 + 0.18 * lowfreq(A.shape, self.rng, 18)            # uneven ink flow
        Aeff = np.clip(A * flow, 0, 1)[..., None]
        c = np.array(color, np.float32)[None, None] / 255
        self.P[ya:yb, xa:xb] *= 1 - Aeff * (1 - c)                    # multiply blend onto one parchment
        ys, xs = np.where(A > 0.15)
        box = (int(xa + xs.min()), int(ya + ys.min()), int(xa + xs.max() + 1), int(ya + ys.max() + 1)) if len(xs) else None
        if box:
            if meta.get('unit') is not None: self._used.setdefault(k[:2], []).append(meta.get('char_span'))
            meta = dict(meta, region=rid, role=role, box=box); self.lines.append(meta)
            rb = self.regions.get(rid, (role, box))[1]
            self.regions[rid] = (role, (min(rb[0], box[0]), min(rb[1], box[1]), max(rb[2], box[2]), max(rb[3], box[3])))
        return box

def lowfreq(shape, rng, sigma):
    h, w = shape[:2]
    n = np.random.default_rng(rng.randrange(1 << 30)).standard_normal((max(2, h // 4 + 2), max(2, w // 4 + 2))).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), max(0.5, sigma / 4)); n = cv2.resize(n, (w, h))
    n -= n.min(); return n / (n.max() + 1e-6)

def parchment(W, H, rng):
    base = np.array([228, 212, 180], np.float32) / 255 * rng.uniform(0.97, 1.02)
    P = np.ones((H, W, 3), np.float32) * base
    m = 0.92 + 0.10 * lowfreq((H, W), rng, 400) + 0.04 * lowfreq((H, W), rng, 60)
    P *= m[..., None]
    tint = lowfreq((H, W), rng, 300)[..., None] * np.array([0.0, -0.025, -0.06], np.float32)
    P += tint
    g = np.random.default_rng(rng.randrange(1 << 30))
    for _ in range(int(W * H / 9000)):                                   # follicles / flecks
        x, y = g.integers(0, W), g.integers(0, H); r = g.integers(1, 3)
        cv2.circle(P, (int(x), int(y)), int(r), (P[y, x] * 0.86).tolist(), -1)
    return P

def age(P, rng):
    H, W = P.shape[:2]; g = np.random.default_rng(rng.randrange(1 << 30))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lx, ly = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.6)
    light = 1.03 - 0.13 * (((xx / W - lx) ** 2 + (yy / H - ly) ** 2) ** 0.5)
    P = P * light[..., None]
    for _ in range(rng.randint(2, 4)):                                   # mild stains
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(80, 320)
        s = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        s *= 0.6 + 0.4 * lowfreq((H, W), rng, 90)
        P = P * (1 - 0.07 * s[..., None] * np.array([0.6, 0.9, 1.4], np.float32))
    edge = np.minimum.reduce([xx, W - xx, yy, H - yy]) / 140
    P *= (0.90 + 0.10 * np.clip(edge, 0, 1))[..., None]                 # darkened leaf edge
    P = cv2.GaussianBlur(P, (0, 0), 0.55)
    P += g.normal(0, 0.012, P.shape).astype(np.float32)
    P = np.clip(P, 0, 1) ** 1.05
    return P

def leaf_on_background(P, rng, pad=70):
    H, W = P.shape[:2]
    can = np.ones((H + 2 * pad, W + 2 * pad, 3), np.float32) * np.array([0.13, 0.13, 0.14])
    m = np.zeros(can.shape[:2], np.uint8)
    pts = []
    for (x0, y0, x1, y1, n) in [(0, 0, W, 0, 14), (W, 0, W, H, 18), (W, H, 0, H, 14), (0, H, 0, 0, 18)]:
        for k in range(n):
            t = k / n; pts.append((pad + x0 + (x1 - x0) * t + rng.uniform(-6, 6), pad + y0 + (y1 - y0) * t + rng.uniform(-6, 6)))
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)[..., None]
    big = np.zeros_like(can); big[pad:pad + H, pad:pad + W] = P
    return can * (1 - m) + big * m, pad

def paint_initial(page, letter, x, ytop, size, color, rid, meta):
    f = ImageFont.truetype(FONT, size)
    im = Image.new('L', (int(size * 1.4), int(size * 1.5)), 0); dr = ImageDraw.Draw(im)
    bb = dr.textbbox((0, 0), letter, font=f); dr.text((-bb[0] + 4, -bb[1] + 4), letter, font=f, fill=255)
    A = np.array(im, np.float32) / 255
    A = cv2.GaussianBlur(A, (0, 0), 1.0); A = np.clip((A - 0.25) * 1.6, 0, 1)       # soften font edges
    A *= 0.75 + 0.25 * lowfreq(A.shape, page.rng, 10)                                 # pigment texture
    ys, xs = np.where(A > 0.1); A = A[: ys.max() + 3, : xs.max() + 3]
    box = page.put(A, x, ytop + 0, 0, color, meta, rid, 'initial')
    return box

def cut_first_letter(l, s):
    t = l['r']['target']
    if not t[:1].isalpha() or not t[:1].isupper(): return None
    a = l['a']; prof = a.max(0); W = a.shape[1]
    cw = W / len(t)
    lo, hi = int(0.5 * cw), int(1.8 * cw)
    for x in range(lo, min(hi, W - 1)):
        if prof[x] < 0.12 and prof[x + 1] < 0.12: return x
    # fallback: hairline join between capital and next letter (thin column, not a stroke)
    colsum = a.sum(0); thin = 0.06 * a.shape[0]
    for x in range(int(0.6 * cw), min(int(1.6 * cw), W - 1)):
        if colsum[x] < thin and colsum[x + 1] < thin: return x
    return None

def build(seed, spec):
    rng = random.Random(seed)
    mh = Hand(load_hand(*spec['main'], skip=spec.get('main_skip', 0)), spec['xh_main'])
    gh = Hand(load_hand(*spec['gloss']), spec['xh_gloss'])
    gh2 = Hand(load_hand(*spec['gloss2']), spec['xh_gloss']) if spec.get('gloss2') else gh
    nh = Hand(load_hand(*spec['notes']), spec['xh_note'])
    fol = [l for l in load_hand(*spec['folio_src']) if l['r']['unit'] == spec['folio_unit']]
    Cw = int(mh.natw); wg = int(max(gh.natw, gh2.natw)); gap = int(gh.xh * 2.2); gut = int(mh.xh * 2.6)
    mpitch = int(mh.xh * rng.uniform(2.9, 3.2)); gpitch = int(gh.xh * rng.uniform(2.9, 3.2))
    nsub = max(1, int((Cw + gap) // (wg + gap)))
    outer_r = int(nh.xh * 17); outer_l = int(rng.uniform(70, 110)); top_m = int(rng.uniform(150, 200))
    W = outer_l + wg + gap + Cw + gut + Cw + gap + wg + outer_r
    nmain = spec['nmain']
    nt = [rng.randint(2, 5), rng.randint(2, 5)]; nb = [rng.randint(3, 6), rng.randint(3, 6)]
    main_h = nmain * mpitch
    H = top_m + max(nt) * gpitch + gap + main_h + gap + max(nb) * gpitch + int(rng.uniform(300, 380))
    page = Page(W, H, rng)
    ink_main = (rng.randint(32, 48), rng.randint(22, 30), rng.randint(16, 22))
    ink_gloss = (rng.randint(60, 80), rng.randint(42, 52), rng.randint(28, 36))
    ink_gloss2 = tuple(int(v * rng.uniform(0.9, 1.1)) for v in ink_gloss)
    ink_note = (rng.randint(40, 48), rng.randint(38, 44), rng.randint(40, 48))
    colL = outer_l + wg + gap; colR = colL + Cw + gut
    ytop_main = top_m + max(nt) * gpitch + gap
    def meta(l, extra=None):
        r = l['r']; m = dict(dataset=l['d'], manuscript=r['manuscript'], leaf=r['leaf'], unit=r['unit'],
                             image=f"{D}/{l['d']}/{r['image']}", gt=r['target'], license=r['license'])
        if extra: m.update(extra)
        return m
    # --- main columns, lines in source order; initial at the first capital-led line in col 0 after line 3
    ini_done = False; indent_left = 0; ini_col = -1; size = 0
    for ci, cx in enumerate((colL, colR)):
        k = 0
        while k < nmain:
            l = mh.take(Cw)
            if l is None: break
            ybase = ytop_main + (k + 0.78) * mpitch
            A, base = scaled(l, mh.s)
            if not ini_done and k >= 2 and k <= nmain - 4:
                xc = cut_first_letter(l, mh.s)
                if xc is not None:
                    xcs = int(xc * mh.s); A2 = A[:, xcs:].copy()
                    size = int(mpitch * 2 + mh.xh * 0.9)
                    ini_w = int(size * 0.85)
                    col = rng.choice([(168, 44, 32), (44, 64, 140)])
                    rid = f'initial0'
                    paint_initial(page, l['r']['target'][0], cx - 2, ybase - mh.xh * 1.9, size, col, rid,
                                  meta(l, dict(gt=l['r']['target'][0], initial_of_line=l['r']['unit'],
                                               note='painted letter (Cardo-Bold) replacing the line\'s own first-letter ink')))
                    page.put(A2, cx + ini_w + int(mh.xh * 0.4), ybase, base, ink_main,
                             meta(l, dict(initial_region='initial0', ink_cut_px=xcs,
                                          note='line label includes the initial letter as written; that letter is in region initial0')),
                             f'main{ci}', 'main')
                    ini_done = True; indent_left = 2; ini_col = ci; k += 1; continue
            x = cx
            if indent_left and ci == ini_col:
                # lines beside the initial still have to fit: re-check width
                if l['w'] * mh.s > Cw - int(size * 0.85) - mh.xh:
                    mh.i -= 1; l = mh.take(Cw - int(size * 0.85) - mh.xh)
                    if l is None: break
                    A, base = scaled(l, mh.s)
                x = cx + int(size * 0.85) + int(mh.xh * 0.4); indent_left -= 1
            page.put(A, x, ybase, base, ink_main, meta(l), f'main{ci}', 'main')
            k += 1
    # --- gloss: per side top band (nsub sub-blocks over column + one over rail), rail, bottom band
    def gloss_block(rid, x, y0, nlines, hand=None):
        hand = hand or gh
        for k in range(nlines):
            l = hand.take(wg)
            if l is None: return
            A, base = scaled(l, hand.s); page.put(A, x, y0 + (k + 0.78) * gpitch, base, ink_gloss if hand is gh else ink_gloss2, meta(l), rid, 'gloss')
    rail_lines = int((main_h) / gpitch)
    gi = 0
    for side in (0, 1):
        if side == 0:
            xs_top = [outer_l] + [colL + j * (wg + gap) for j in range(nsub)]; xr = outer_l
        else:
            xs_top = [colR + j * (wg + gap) for j in range(nsub)] + [colR + Cw + gap]; xr = colR + Cw + gap
        ytb = top_m + (max(nt) - nt[side]) * gpitch
        hd = gh if side == 0 else gh2
        for x in xs_top: gloss_block(f'gloss{gi}', x, ytb, nt[side], hd); gi += 1
        fill = rng.uniform(0.6, 1.0)
        gloss_block(f'gloss{gi}', xr, ytop_main, int(rail_lines * fill), hd); gi += 1
    ybb = ytop_main + main_h + gap
    for side in (0, 1):
        xs_b = ([outer_l] + [colL + j * (wg + gap) for j in range(nsub)]) if side == 0 else \
               ([colR + j * (wg + gap) for j in range(nsub)] + [colR + Cw + gap])
        for x in xs_b: gloss_block(f'gloss{gi}', x, ybb, nb[side], gh if side == 0 else gh2); gi += 1
    # --- later notes in the wide outer (right) margin and bottom margin; folio top-right
    xn = colR + Cw + gap + wg + int(nh.xh * 1.5); npitch = int(nh.xh * 3.0)
    nn = rng.randint(2, 3)
    for ni in range(nn):
        y0 = int(ytop_main + main_h * (ni + rng.uniform(0.02, 0.35)) / nn)
        for k in range(rng.randint(2, 4)):
            l = nh.take(W - xn - 20)
            if l is None: break
            A, base = scaled(l, nh.s); page.put(A, xn, y0 + (k + 0.78) * npitch, base, ink_note, meta(l), f'note{ni}', 'note')
    l = nh.take(Cw)
    if l is not None:
        A, base = scaled(l, nh.s); page.put(A, colL + int(Cw * 0.3), H - int(nh.xh * 9), base, ink_note, meta(l), 'note_bottom', 'note')
    if fol:
        l = fol[0]; fs = nh.xh * 2.0 / max(l['a'].shape[0] * 0.6, 1)
        A, base = scaled(l, fs); page.put(A, W - outer_r // 2 - A.shape[1] // 2, int(top_m * 0.6), base, ink_note,
                                          meta(l, dict(note='folio number, own region')), 'folio', 'folio')
    # --- regions + medhw no-overlap invariant
    regs = []
    order = {}
    for rid, (role, box) in page.regions.items():
        b = (box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2)
        regs.append(Region(rid, {'main': 'main', 'gloss': 'gloss'}.get(role, 'note'), len(regs), b, 0, 1))
    # initials sit inside their column's bounding box (like a real drop cap): check them against LINE boxes,
    # and every other region pair with the medhw invariant.
    ini = [r for r in regs if r.rid.startswith('initial')]
    validate(PageLayout('textus_inclusus_realink', W, H, tuple(r for r in regs if not r.rid.startswith('initial'))))
    for r in ini:
        for ln in page.lines:
            if ln['region'] != r.rid:
                bx = ln['box']; assert not (r.box[0] < bx[2] and bx[0] < r.box[2] and r.box[1] < bx[3] and bx[1] < r.box[3]), f'initial overlaps line {ln["unit"]}'
    P = age(page.P, rng)
    can, pad = leaf_on_background(P, rng)
    img = (np.clip(can, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    name = f"page_{seed}"
    cv2.imwrite(f'{OUT}/{name}.png', img)
    for ln in page.lines: ln['box'] = [ln['box'][0] + pad, ln['box'][1] + pad, ln['box'][2] + pad, ln['box'][3] + pad]
    json.dump(dict(page=name, size=[img.shape[1], img.shape[0]], spec=spec, seed=seed,
                   regions={k: dict(role=v[0], box=[v[1][0] + pad, v[1][1] + pad, v[1][2] + pad, v[1][3] + pad]) for k, v in page.regions.items()},
                   lines=page.lines), open(f'{OUT}/{name}.json', 'w'), ensure_ascii=False, indent=1)
    print(name, img.shape, len(page.lines), 'lines', len(page.regions), 'regions', 'main skipped(too wide):', getattr(mh, 'skipped', 0))

SPECS = {
 1: dict(main=('paris_bible_project', '52.FribourgMsL84_60r_Ezechiel'), xh_main=22,
         gloss=('paris_bible_project', '15.BnFLatin248_f377r'), xh_gloss=12,
         notes=('catmus_medieval_latin', 'Paris, Archives nationales, LL 106B'), xh_note=14,
         folio_src=('catmus_medieval_latin', 'Paris, Archives nationales, LL 110'), folio_unit='train015266', nmain=30, gloss2=('paris_bible_project', '16.BnFLatin248_89r_Leuiticus')),
 2: dict(main=('catmus_medieval_latin', 'Saint-Omer, BM 716, Tome 7'), xh_main=19,
         gloss=('paris_bible_project', '21.Harvard446_f437_Marcus'), xh_gloss=11,
         notes=('catmus_medieval_latin', 'Paris, Archives nationales, LL 106B'), xh_note=14,
         folio_src=('catmus_medieval_latin', 'Paris, Archives nationales, LL 110'), folio_unit='train015315', nmain=32, main_skip=40, gloss2=('paris_bible_project', '23.Harvard261_f64_Deuter')),
 3: dict(main=('paris_bible_project', '37.SchaffhausenMin6_f87v_IIKings'), xh_main=19,
         gloss=('paris_bible_project', '30.Madrid12802_f373_Corinthios'), xh_gloss=11,
         notes=('catmus_medieval_latin', 'Toronto, Thomas Fisher Rare Book Library, MSS 01114'), xh_note=14,
         folio_src=('catmus_medieval_latin', 'Paris, Archives nationales, LL 110'), folio_unit='train015371', nmain=32, gloss2=('paris_bible_project', '3.UCB012_f4_Genesis')),
}
if __name__ == '__main__':
    for s in map(int, sys.argv[1:] or SPECS):
        build(s, SPECS[s])
