"""v2 look test: no fonts anywhere; jittered lines; two layout families; stronger leaf.
Every mark on the page is real ink from a train-split, non-Clm-3501, non-eval line (see blocklist.py)."""
import json, sys, random, os, cv2, numpy as np
import ink, blocklist as B
from compose import load_hand, Hand, scaled, Page, lowfreq, cut_first_letter, D, OUT
from medhw_copy.layout import Region, PageLayout, validate

def rot(A, base, deg):
    if abs(deg) < 1e-3: return A, base
    h, w = A.shape; pad = int(abs(np.sin(np.radians(deg))) * w) + 4
    big = np.zeros((h + 2 * pad, w), np.float32); big[pad:pad + h] = A
    M = cv2.getRotationMatrix2D((w / 2, pad + base), deg, 1.0)
    return cv2.warpAffine(big, M, (w, h + 2 * pad), flags=cv2.INTER_LINEAR), pad + base

def parchment2(W, H, rng):
    base = np.array([224, 206, 170], np.float32) / 255 * rng.uniform(0.95, 1.02)
    P = np.ones((H, W, 3), np.float32) * base
    m = 0.86 + 0.16 * lowfreq((H, W), rng, 600) + 0.06 * lowfreq((H, W), rng, 120) + 0.03 * lowfreq((H, W), rng, 25)
    P *= m[..., None]
    P += lowfreq((H, W), rng, 350)[..., None] * np.array([0.0, -0.035, -0.08], np.float32)   # yellowing
    # flesh/hair side patchiness
    patch = (lowfreq((H, W), rng, 200) > 0.62).astype(np.float32); patch = cv2.GaussianBlur(patch, (0, 0), 40)
    P *= (1 - 0.05 * patch)[..., None]
    g = np.random.default_rng(rng.randrange(1 << 30))
    for _ in range(int(W * H / 5000)):
        x, y = int(g.integers(0, W)), int(g.integers(0, H)); r = int(g.integers(1, 3))
        cv2.circle(P, (x, y), r, (P[y, x] * g.uniform(0.78, 0.92)).tolist(), -1)
    return P

def age2(P, rng):
    H, W = P.shape[:2]; g = np.random.default_rng(rng.randrange(1 << 30))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lx, ly = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.7)
    P = P * (1.04 - 0.18 * (((xx / W - lx) ** 2 + (yy / H - ly) ** 2) ** 0.5))[..., None]
    for _ in range(rng.randint(3, 6)):
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(60, 420)
        s = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))) * (0.5 + 0.5 * lowfreq((H, W), rng, 70))
        P = P * (1 - rng.uniform(0.05, 0.13) * s[..., None] * np.array([0.5, 0.85, 1.5], np.float32))
    # dirty, thumbed edge zone of irregular width
    ew = 90 + 90 * lowfreq((H, W), rng, 300)
    d = np.minimum.reduce([xx, W - xx, yy, H - yy])
    P *= (0.80 + 0.20 * np.clip(d / ew, 0, 1))[..., None] ** np.array([1.0, 1.15, 1.5], np.float32)
    P = cv2.GaussianBlur(P, (0, 0), 0.6)
    P += g.normal(0, 0.014, P.shape).astype(np.float32)
    return np.clip(P, 0, 1)

def leaf2(P, rng, pad=90):
    H, W = P.shape[:2]; Hc, Wc = H + 2 * pad, W + 2 * pad
    yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
    bgc = np.array([0.20, 0.19, 0.18]) 
    can = np.ones((Hc, Wc, 3), np.float32) * bgc * (0.75 + 0.45 * lowfreq((Hc, Wc), rng, 300))[..., None]
    # irregular edge: smooth displacement of each side, plus a few nicks
    def wob(n, amp): 
        v = np.cumsum(np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, n)); v = cv2.GaussianBlur(v.reshape(1, -1), (0, 0), 6).ravel() + 0.15 * np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, n).cumsum()[:n] * 0
        v -= v.mean(); return v / (np.abs(v).max() + 1e-6) * amp
    top, bot = wob(Wc, 9), wob(Wc, 11); lef, rig = wob(Hc, 8), wob(Hc, 12)
    m = ((yy > pad + top[None, :] + 4) & (yy < pad + H + bot[None, :] - 4) &
         (xx > pad + lef[:, None] + 4) & (xx < pad + W + rig[:, None] - 4)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    sh = cv2.GaussianBlur(np.roll(np.roll(m, 10, 0), 8, 1), (0, 0), 14)
    can *= (1 - 0.5 * sh)[..., None]
    big = np.zeros_like(can); big[pad:pad + H, pad:pad + W] = P
    # leaf content beyond P (edge wobble outward) uses edge-replicated parchment
    big = cv2.copyMakeBorder(P, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    return can * (1 - m[..., None]) + big * m[..., None], pad

class Ctx:
    def __init__(s, seed, W, H):
        s.ini_done = False; s.rng = random.Random(seed); s.page = Page(W, H, s.rng); s.page.P = parchment2(W, H, s.rng)
    def meta(s, l, extra=None):
        r = l['r']; m = dict(dataset=l['d'], manuscript=r['manuscript'], leaf=r['leaf'], unit=r['unit'],
                             image=f"{D}/{l['d']}/{r['image']}", gt=r['target'], license=r['license'])
        if extra: m.update(extra)
        return m
    def block(s, rid, role, hand, x, y0, width, ymax, color, pitch_mul=(2.7, 3.0), wander=0.35, maxlines=999, tilt=0.0, initial=False):
        """fill lines in source order; jitter pitch, baseline, left edge, tiny tilt. Returns last baseline y."""
        rng = s.rng; pitch = hand.xh * rng.uniform(*pitch_mul); y = y0 + hand.xh * 1.9; n = 0
        while y + hand.xh * 1.9 < ymax and n < maxlines:
            l = hand.take(width)
            if l is None: break
            A, base = scaled(l, hand.s)
            if False and initial and not s.ini_done and n >= 1 and l['r']['target'].startswith('C'):
                xc = cut_first_letter(l, hand.s)
                size = int(pitch * 2 + hand.xh)
                if xc is not None and (l['w'] - xc) * hand.s + size * 0.9 <= width:
                    box, gt, iw = real_initial(s, hand, x - 4, y - hand.xh * 2.3, RED, 'initial0', size)
                    s.page.lines[-1]['initial_of_line'] = l['r']['unit']
                    s.page.put(A[:, int(xc * hand.s):], x + iw + hand.xh * 0.5, y, base, color,
                               s.meta(l, dict(initial_region='initial0', note='label keeps the first letter; its ink is the real drop capital in initial0')), rid, role)
                    s.ini_done = True; y += pitch; n += 1
                    l2 = hand.take(width - iw - hand.xh)
                    if l2 is not None:
                        A, base = scaled(l2, hand.s); s.page.put(A, x + iw + hand.xh * 0.5, y, base, color, s.meta(l2), rid, role)
                        y += pitch; n += 1
                    continue
            A, base = rot(A, base, tilt + rng.uniform(-wander, wander))
            xj = x + rng.uniform(-0.3, 0.3) * hand.xh
            s.page.put(A, xj, y + rng.uniform(-0.07, 0.07) * pitch, base, jitter_col(color, rng), s.meta(l), rid, role)
            y += pitch * rng.uniform(0.93, 1.08); n += 1
        return y

def jitter_col(c, rng): return tuple(int(np.clip(v * rng.uniform(0.92, 1.08), 0, 255)) for v in c)

def real_initial(*a, **k):
    """REMOVED (v5 hygiene): the only drop capital was CREMMA 'Latin8236' = BnF lat. 8236, an eval manuscript. Never use."""
    raise RuntimeError('real_initial removed: Latin8236 is an eval manuscript')

def take_line_starting(hand, letter, width):
    for j in range(hand.i, min(hand.i + 80, len(hand.lines))):
        l = hand.lines[j]
        if l['r']['target'].startswith(letter) and l['w'] * hand.s <= width and cut_first_letter(l, hand.s) is not None:
            return j
    return None

def finish(ctx, name, layout_name, extra):
    page = ctx.page; W, H = page.W, page.H
    regs = [Region(rid, {'main': 'main', 'gloss': 'gloss'}.get(role, 'note'), i, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), 0, 1)
            for i, (rid, (role, b)) in enumerate(page.regions.items())]
    try: validate(PageLayout(layout_name, W, H, tuple(r for r in regs if not r.rid.startswith('initial'))))
    except AssertionError as e:
        for r in regs: print(r.rid, r.box)
        raise
    for r in regs:
        if r.rid.startswith('initial'):
            for ln in page.lines:
                bx = ln['box']
                if ln['region'] != r.rid: assert not (r.box[0] < bx[2] and bx[0] < r.box[2] and r.box[1] < bx[3] and bx[1] < r.box[3]), 'initial overlaps a line'
    P = age2(page.P, ctx.rng); can, pad = leaf2(P, ctx.rng)
    img = (np.clip(can, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    os.makedirs(OUTDIR, exist_ok=True); cv2.imwrite(f'{OUTDIR}/{name}.png', img)
    for ln in page.lines: ln['box'] = [v + pad for v in ln['box']]
    json.dump(dict(page=name, layout=layout_name, size=[img.shape[1], img.shape[0]], **extra,
                   regions={k: dict(role=v[0], box=[c + pad for c in v[1]]) for k, v in page.regions.items()},
                   lines=page.lines), open(f'{OUTDIR}/{name}.json', 'w'), ensure_ascii=False, indent=1)
    print(name, layout_name, img.shape, len(page.lines), 'lines', len(page.regions), 'regions')

CM = 'catmus_medieval_latin'
CROWD = float(os.environ.get('CROWD', '0'))   # 0 = v2 spacing, 1 = crowded v3
OUTDIR = os.environ.get('OUTDIR', OUT)
PREFIX = 'v3' if CROWD else 'v2'
MAIN_B = {33: 'Oxford, Christ Church Archives, D&C VI.1'}
def cp(a, b): return (a - 0.35 * CROWD, b - 0.35 * CROWD)
INK_MAIN, INK_GLOSS, INK_NOTE, RED = (38, 26, 18), (66, 46, 30), (44, 40, 44), (150, 42, 30)

def layout_glossed_single(seed):
    """medhw 'glossed_single' idea, made dense: one main column, gloss rails both sides + bottom gloss band."""
    rng0 = random.Random(seed)
    mh = Hand(load_hand(CM, 'Lisboa, Bibi. nac., mss illum., 134', skip=45 if CROWD else 60), 18 - 3 * CROWD)
    gl = Hand(load_hand(CM, 'Cambridge, University Library, ms. Add. 3020'), 10)
    gr = Hand(load_hand(CM, 'Toronto, Thomas Fisher Rare Book Library, MSS 01053'), 10)
    nh = Hand(load_hand(CM, 'Paris, Archives nationales, LL 106B'), 12)
    Cw = int(mh.natw); wl, wr = int(gl.natw * 0.98), int(gr.natw * 0.98); gap = int(22 - 8 * CROWD)
    oL, oR = int(rng0.uniform(60, 90)), int(rng0.uniform(170, 220))
    W = oL + wl + gap + Cw + gap + wr + oR; H = int(W / rng0.uniform(0.68, 0.72))
    ctx = Ctx(seed, W, H); rng = ctx.rng
    top = int(rng.uniform(150, 200) - 50 * CROWD); band = int(H * rng.uniform(0.13, 0.17)); bot = H - int(rng.uniform(230, 300) - 110 * CROWD)
    xm = oL + wl + gap
    ctx.block('main0', 'main', mh, xm, top, Cw, bot - band - gap, INK_MAIN, cp(2.9, 3.2), 0.3 + 0.3 * CROWD, initial=True)
    ctx.block('gloss0', 'gloss', gl, oL, top, wl, bot - band - gap, INK_GLOSS, cp(2.55, 2.8), 0.45 + 0.3 * CROWD)
    ctx.block('gloss1', 'gloss', gr, xm + Cw + gap, top + rng.uniform(0, 40), wr, bot - band - gap, INK_GLOSS, cp(2.55, 2.8), 0.45 + 0.3 * CROWD)
    # bottom band: two halves, continuing the two gloss hands
    half = (W - oL - oR - gap) // 2
    ctx.block('gloss2', 'gloss', gl, oL, bot - band, min(half, wl * 2), bot, INK_GLOSS, cp(2.55, 2.8), 0.45 + 0.3 * CROWD)
    ctx.block('gloss3', 'gloss', gr, oL + half + gap, bot - band, min(half, wr * 2), bot, INK_GLOSS, cp(2.55, 2.8), 0.45 + 0.3 * CROWD)
    # later notes squeezed in the outer margin, tilted, irregular
    xn = W - oR + 18
    for i, fy in enumerate(sorted(rng.sample([0.18, 0.33, 0.52, 0.7], 2))):
        ctx.block(f'note{i}', 'note', nh, xn + rng.uniform(-8, 20), int(H * fy), oR - 40, int(H * fy) + 160, INK_NOTE, cp(2.6, 3.0), 0.8, maxlines=rng.randint(2, 4), tilt=rng.uniform(-3, 3))
    fol = [l for l in load_hand(CM, 'Paris, Archives nationales, LL 110') if l['r']['unit'] == 'train015427']
    l = fol[0]; s = 26 / l['a'].shape[0]; A, base = scaled(l, s)
    ctx.page.put(A, W - oR + 40, 90, base, INK_NOTE, ctx.meta(l, dict(note='folio number, own region')), 'folio', 'folio')
    finish(ctx, f'{PREFIX}_page_{seed}', 'glossed_single_dense', dict(seed=seed, initial_placed=ctx.ini_done, hands=dict(main=mh.lines[0]['r']['manuscript'], gloss_left=gl.lines[0]['r']['manuscript'], gloss_right=gr.lines[0]['r']['manuscript'], notes=nh.lines[0]['r']['manuscript'])))

def layout_single_notes(seed):
    """medhw 'single_notes' idea: one cursive main block, heavy later notes in the outer margin; real-ink initial."""
    rng0 = random.Random(seed)
    mh = Hand(load_hand(CM, MAIN_B.get(seed, 'Mâcon, Archives de Saône et Loire, G 443'), skip=(seed * 7) % 60), 20)
    n1 = Hand(load_hand(CM, 'Paris, Archives nationales, LL 106B', skip=60), 13)
    n2 = Hand(load_hand(CM, 'Toronto, Thomas Fisher Rare Book Library, MSS 01125'), 12)
    Cw = int(mh.natw); oL = int(rng0.uniform(110, 150)); oR = int(Cw * rng0.uniform(0.5, 0.58) * (1 + 0.15 * CROWD))
    W = oL + Cw + 40 + oR; H = int(W / rng0.uniform(0.68, 0.72))
    ctx = Ctx(seed, W, H); rng = ctx.rng
    top = int(rng.uniform(170, 220) - 60 * CROWD); bot = H - int(rng.uniform(280, 360) - 160 * CROWD)
    # initial: pick an upcoming main line starting with C, cut its own first letter, put real-ink drop C
    y = top + mh.xh * 1.9; pitch = mh.xh * (3.0 - 0.4 * CROWD)
    done_ini = False; rid = 'main0'; nline = 0
    while y + mh.xh * 1.2 < bot:
        if not done_ini and nline >= 3:
            j = take_line_starting(mh, 'C', Cw)
            if j is not None and j - mh.i <= 12 and False: pass
        l = mh.take(Cw)
        if l is None: break
        A, base = scaled(l, mh.s)
        if False:  # initial path removed (v5 hygiene)
            xc = cut_first_letter(l, mh.s)
            if xc is not None and (l['w'] - xc) * mh.s + mh.xh * 3.6 <= Cw:
                size = int(pitch * 2 + mh.xh)
                box, gt, iw = real_initial(ctx, mh, oL - 4, y - mh.xh * 2.4, RED, 'initial0', size)
                ctx.page.lines[-1]['initial_of_line'] = l['r']['unit']
                A2 = A[:, int(xc * mh.s):]
                ctx.page.put(A2, oL + iw + mh.xh * 0.5, y, base, INK_MAIN, ctx.meta(l, dict(initial_region='initial0',
                             note='label keeps the first letter; its ink is the real drop capital in initial0')), rid, 'main')
                done_ini = True; y += pitch * rng.uniform(0.95, 1.06); nline += 1
                # next line beside the initial must fit the indent
                l2 = mh.take(Cw - iw - mh.xh)
                if l2 is not None:
                    A, base = scaled(l2, mh.s); ctx.page.put(A, oL + iw + mh.xh * 0.5, y, base, INK_MAIN, ctx.meta(l2), rid, 'main')
                    y += pitch * rng.uniform(0.95, 1.06); nline += 1
                continue
        A, base = rot(A, base, rng.uniform(-0.3, 0.3))
        ctx.page.put(A, oL + rng.uniform(-0.3, 0.3) * mh.xh, y + rng.uniform(-0.06, 0.06) * pitch, base, jitter_col(INK_MAIN, rng), ctx.meta(l), rid, 'main')
        y += pitch * rng.uniform(0.94, 1.07); nline += 1
    # heavy outer notes, two later hands, clustered at irregular heights
    xn = oL + Cw + 40; yy = top + rng.uniform(0, 60); k = 0
    while yy < bot - 100:
        hand = n1 if k % 2 == 0 else n2
        ycut = yy + rng.uniform(150, 330)
        yend = ctx.block(f'note{k}', 'note', hand, xn + rng.uniform(0, 30), yy, oR - 60, min(ycut, bot), INK_NOTE if hand is n1 else (70, 52, 40),
                         cp(2.6, 3.0), 0.9, tilt=rng.uniform(-2.5, 2.5))
        yy = yend + rng.uniform(60, 220) * (1 - 0.7 * CROWD); k += 1
    fol = [l for l in load_hand(CM, 'Paris, Archives nationales, LL 110') if l['r']['unit'] == 'train015484']
    l = fol[0]; s = 28 / l['a'].shape[0]; A, base = scaled(l, s)
    ctx.page.put(A, W - oR // 2, 100, base, INK_NOTE, ctx.meta(l, dict(note='folio number, own region')), 'folio', 'folio')
    finish(ctx, f'{PREFIX}_page_{seed}', 'single_column_heavy_notes', dict(seed=seed, initial_placed=done_ini,
           hands=dict(main=mh.lines[0]['r']['manuscript'], notes_a=n1.lines[0]['r']['manuscript'], notes_b=n2.lines[0]['r']['manuscript'])))

if __name__ == '__main__':
    which = sys.argv[1]
    {'A': layout_glossed_single, 'B': layout_single_notes}[which](int(sys.argv[2]))
