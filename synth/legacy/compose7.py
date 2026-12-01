"""v5_human. Real ink only, CPU, no fonts, labels = exact source GT (whole line, or an exact substring when a line is
cut at a verified space by cutter.py, with parent unit + char span recorded). Never joins lines, never stretches.
Hands: book scripts only for main text; main/gloss in the same (Gothic textualis) family; <=4 hands per page;
notes are a later cursive hand. f.60 proportions: narrow main columns, dense pitch, gloss 0.65-0.72 x main xh,
gloss pitch 0.75 x main pitch, two half-width top/bottom gloss blocks (rail+column), rails, narrow gap between the
columns holding 0-3 tiny real notes (no mismatched strip)."""
import os, sys, json, random, re, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['OUTDIR'] = HERE + '/out/v5_human'
import compose6 as C6
import compose2 as C2
from compose import load_hand, scaled, D
import blocklist as B, ink, cutter
CM, PBP = 'catmus_medieval_latin', 'paris_bible_project'
OUT = os.environ['OUTDIR']; os.makedirs(OUT, exist_ok=True)
STATS = {'cuts': 0, 'pieces_from_cuts': 0}

def clean2(l):
    """v5: reject crops that hold a second (neighbour/interlinear) text line or a ruling/column bar."""
    a = l['a']; xh = l['xh']; t, b = ink.core_band(a); prof = a.sum(1); tot = prof.sum() + 1e-6
    m = prof.max()
    for y in range(len(prof)):
        if (y < t - 1.3 * xh or y > b + 1.3 * xh) and prof[y] > 0.35 * m: return False   # second band of writing
    out = prof[:max(0, int(t - 1.1 * xh))].sum() + prof[int(b + 1.1 * xh):].sum()
    if out / tot > 0.10: return False
    from scipy import ndimage as ndi
    lab, n = ndi.label(a > 0.3)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hh > 1.6 * xh and ww < 0.18 * xh and (sl[1].start < 0.04 * a.shape[1] or sl[1].stop > 0.96 * a.shape[1]): return False  # edge bar
        if ww > 3.0 * xh and hh < 0.2 * xh: return False                                          # horizontal rule
    return True

class Stream:
    """One hand (possibly several leaves of ONE codex) at one x-height, per-line scaled. take() returns a pre-scaled
    piece: a whole line, or (rarely) a run of words cut at verified spaces."""
    def __init__(s, d, ms, xh, skip=0, stop=None, keep=C6.is_body, name=None):
        ms = [ms] if isinstance(ms, str) else ms
        L = []
        for m in ms: L += [l for l in load_hand(d, m) if keep(l['r']) and C6.clean(l) and clean2(l)]
        med = float(np.median([l['xh'] for l in L]))
        L = [l for l in L if 0.82 < l['xh'] / med < 1.2][skip:stop]          # per-line scale; drop xh outliers
        assert len(L) > 8, (ms, len(L))
        s.d, s.m, s.L, s.xh, s.i, s.k = d, name or ms[0], L, xh, 0, 0
        s.ms = ms; s.s = 1.0
        s.width = float(np.percentile([l['w'] * xh / l['xh'] for l in L], 85))
        s.pitch = max(1.95 * xh, 0.72 * float(np.median([l['a'].shape[0] * xh / l['xh'] for l in L])))
        s.ink, s.bg = C6.hand_colour(d, ms[0], L)
        s._g = {}
    def _piece(s, l, i0, i1, x0, x1):
        sc = s.xh / l['xh']; a = l['a'][:, x0:x1]
        t = l['r']['target']; ws = cutter.word_spans(t)
        whole = (i0 == 0 and i1 == len(ws))
        cs, ce = (0, len(t)) if whole else (ws[i0][0], ws[i1 - 1][1])
        tb = ink.tight(a)
        if tb is None: return None
        a = a[:, tb[0]:tb[1]]
        A = cv2.resize(a, (max(1, int(a.shape[1] * sc)), max(1, int(a.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        r = dict(l['r'])
        if not whole:
            r = dict(r, target=t[cs:ce]); STATS['pieces_from_cuts'] += 1
        return dict(a=A, base=l['base'] * sc, w=A.shape[1], xh=s.xh, d=l['d'], r=r, src=l,
                    cut=None if whole else dict(parent_unit=l['r']['unit'], char_span=[cs, ce], parent_gt=t))
    def take(s, width, lo=0.88, allow_short=0.0, rng=None):
        while s.i < len(s.L):
            l = s.L[s.i]; sc = s.xh / l['xh']; t = l['r']['target']; ws = cutter.word_spans(t)
            if s.k == 0:
                w = l['w'] * sc
                if lo * width <= w <= width or (w <= width and allow_short and t.rstrip()[-1:] in '.:;' and rng and rng.random() < allow_short):
                    s.i += 1; p = s._piece(l, 0, len(ws), 0, l['a'].shape[1])
                    if p: return p
                    continue
            # try a verified cut (locked rule): only if every space is a verified gap
            if l['r']['unit'] not in s._g: s._g[l['r']['unit']] = cutter.gaps(l['a'], t, l['xh'])
            g = s._g[l['r']['unit']]
            if g is not None and s.k < len(ws):
                best = None
                for i1 in range(s.k + 1, len(ws) + 1):
                    ok, x0, x1 = cutter.piece_ok(l['a'], t, g, s.k, i1)
                    if (x1 - x0) * sc > width: break
                    if ok and (x1 - x0) * sc >= lo * width: best = (i1, x0, x1)
                if best:
                    if s.k == 0: STATS['cuts'] += 1
                    p = s._piece(l, s.k, best[0], best[1], best[2]); s.k = best[0]
                    if s.k >= len(ws): s.i += 1; s.k = 0
                    if p: return p
                    continue
            s.i += 1; s.k = 0          # skip (rest of) this line; never stretch, never join
        return None

class Pg(C6.Pg):
    def meta(s, l, extra=None):
        m = super().meta(l, extra)
        if l.get('cut'): m.update(l['cut'])
        return m
    def put(s, l, A, base, x, y, col, rid, role, extra=None):
        b = s.page.put(A, x, y, base, col, s.meta(l, extra), rid, role)
        if b: s.boxes.append(b)
        return b
    def column(s, rid, role, h, x, y0, ymax, width=None, lo=0.88, pitch=None, rubric=True, allow_short=0.15):
        width = width or h.width; rng = s.rng; pitch = pitch or h.pitch; y = y0 + h.xh * 1.6
        drift = rng.uniform(-0.12, 0.12); n = 0
        while y + h.xh * 1.0 < ymax:
            l = h.take(width, lo=lo, allow_short=allow_short, rng=rng)
            if l is None: break
            A, base = l['a'], l['base']; A, base = C2.rot(A, base, drift + rng.uniform(-0.04, 0.04))
            col = C6.line_colour(l['src']) or h.ink
            if rubric and C6.is_head(l['r']): col = C6.rubric_colour(l['src'])
            if s.put(l, A, base, x + rng.uniform(-0.03, 0.03) * h.xh, y, col, rid, role): n += 1
            y += pitch
        return y, n
    def notes(s, zones, h, n_clusters, prefix='note', maxlines=4, tilt=4.0):
        rng = s.rng; k = 0; tries = 0
        while k < n_clusters and tries < n_clusters * 15:
            tries += 1
            zx0, zy0, zx1, zy1 = rng.choice(zones)
            if zx1 - zx0 < 3 * h.xh or zy1 - zy0 < 2 * h.xh: continue
            nl = rng.choice([1, 1, 2, 2, 3, maxlines]); tl = rng.choice([1, -1]) * rng.uniform(0.3, tilt)
            x = rng.uniform(zx0, max(zx0 + 1, zx1 - 3 * h.xh)); y = rng.uniform(zy0 + h.xh * 1.5, zy1)
            pl = []; yy = y; st = (h.i, h.k)
            for _ in range(nl):
                l = h.take(zx1 - x, lo=0.0, rng=rng)
                if l is None: break
                A, base = C2.rot(l['a'], l['base'], tl)
                bx = (x, yy - base, x + A.shape[1], yy - base + A.shape[0])
                if bx[3] > min(zy1 + h.xh, s.H - 12) or bx[2] > min(zx1 + 4, s.W - 12) or bx[0] < 12 or bx[1] < 12: break
                pl.append((l, A, base, x + rng.uniform(-4, 4), yy, bx)); yy += h.pitch
            if not pl: h.i, h.k = st; continue
            U = (min(p[5][0] for p in pl) - 10, min(p[5][1] for p in pl) - 10, max(p[5][2] for p in pl) + 10, max(p[5][3] for p in pl) + 10)
            hit = lambda b: U[0] < b[2] and b[0] < U[2] and U[1] < b[3] and b[1] < U[3]
            if any(hit(b) for b in s.boxes) or any(hit(v[1]) for v in s.page.regions.values()): h.i, h.k = st; continue
            for (l, A, base, xx, yb, _) in pl: s.put(l, A, base, xx, yb, C6.line_colour(l['src']) or h.ink, f'{prefix}{k}', 'note')
            k += 1
        return k
    def finish(s, layout, recto, bg_kind, info):
        page = s.page
        from medhw_copy.layout import Region, PageLayout, validate
        regs = [Region(rid, {'main': 'main', 'gloss': 'gloss'}.get(role, 'note'), i, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), 0, 1) for i, (rid, (role, b)) in enumerate(page.regions.items())]
        validate(PageLayout(layout, s.W, s.H, tuple(regs)))
        keys = [(l['dataset'], l['image'], tuple(l.get('char_span') or ())) for l in page.lines]; assert len(keys) == len(set(keys)), 'duplicate unit'
        P, pad = C6.scan_leaf(page.P, s.rng, bg_kind, recto, None)
        img = (np.clip(P, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(f'{OUT}/{s.name}.png', img)
        cv2.imwrite(f'{OUT}/../preview/{s.name}.jpg', cv2.resize(img, (int(img.shape[1] * 1600 / img.shape[0]), 1600)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for ln in page.lines: ln['box'] = [v + pad for v in ln['box']]
        json.dump(dict(page=s.name, layout=layout, size=[img.shape[1], img.shape[0]], recto=recto, background=bg_kind, **info,
                       cut_stats=dict(STATS), regions={k: dict(role=v[0], box=[c + pad for c in v[1]]) for k, v in page.regions.items()}, lines=page.lines),
                  open(f'{OUT}/{s.name}.json', 'w'), ensure_ascii=False, indent=1)
        print(s.name, layout, img.shape, len(page.lines), 'lines', len(page.regions), 'regions', 'cuts', STATS)

NOTE = {'LL106B': (CM, 'Paris, Archives nationales, LL 106B'), 'Macon': (CM, 'Mâcon, Archives de Saône et Loire, G 443'),
        'Glouc': (CM, 'Oxford, Bodleian Library, MS. Top. Glouc. d. 2'), 'LL110': (CM, 'Paris, Archives nationales, LL 110')}

def f60(seed, recto, main, rail, band, note, name, gr=0.7):
    rng0 = random.Random(seed)
    X = rng0.uniform(24, 27)
    mh = Stream(*main[:2], xh=X, **(main[2] if len(main) > 2 else {})); bh = Stream(*band[:2], xh=X * gr, **(band[2] if len(band) > 2 else {}))
    rh = Stream(*rail[:2], xh=X * gr, **(rail[2] if len(rail) > 2 else {}))
    nh = Stream(*note, xh=X * 0.5, skip=rng0.randrange(0, 60))
    Cw = mh.width; gap = int(1.4 * X); mid = int(rng0.uniform(3.6, 4.4) * X)
    Rw = rh.width                                   # rail width = the rail hand's natural line width (never blow up / squeeze)
    Wb = Rw + gap + Cw                              # half-width gloss block spans rail + gap + column (f.60)
    fitn = lambda h, w, lo: sum(1 for l in h.L if lo * w <= l['w'] * h.xh / l['xh'] <= w)
    nmain = fitn(mh, Cw, 0.88); nband = fitn(bh, Wb, 0.84); nrail = fitn(rh, Rw, 0.78)
    ncol = min(nmain // 2, int((nrail // 2) * 0.75 * 1.15) + 2)      # main column length follows what the rail gloss can cover
    assert nband >= 10, ('band hand has too few lines at block width', nband, Wb / bh.xh)
    TW = 2 * (Rw + gap + Cw) + mid
    W = int(TW / (1 - rng0.uniform(0.19, 0.22))); inner = int(W * rng0.uniform(0.045, 0.06)); outer = W - TW - inner
    gp = mh.pitch * 0.75
    est = W * 0.075 + 5 * gp + bh.xh * 3 + X * 0.6 + ncol * mh.pitch + X * 2 + 5 * gp + bh.xh * 2
    Hh = int(max(est / rng0.uniform(0.80, 0.83), W / 0.80))     # f.60-like deep bottom margin; page height follows the text the bank can fill
    p = Pg(name, seed, W, Hh, mh.bg)
    xL = inner if recto else outer
    xc0 = xL + Rw + gap; xm = xc0 + Cw; xc1 = xm + mid; xR = xc1 + Cw + gap
    top = int(W * rng0.uniform(0.07, 0.08))
    ntL, ntR = rng0.randint(3, 5), rng0.randint(3, 5)
    yL, _ = p.column('gloss_topL', 'gloss', bh, xL, top, top + ntL * gp + bh.xh * 1.6, Wb, lo=0.84, pitch=gp)
    yR, _ = p.column('gloss_topR', 'gloss', bh, xc1, top, top + ntR * gp + bh.xh * 1.6, Wb, lo=0.84, pitch=gp)
    yrl = p.page.regions['gloss_topL'][1][3] + bh.xh * 0.8; yrr = p.page.regions['gloss_topR'][1][3] + bh.xh * 0.8
    y0 = max(yrl, yrr) + X * 0.6
    ymax = min(Hh * 0.76, y0 + ncol * mh.pitch + X * 1.6)
    p.column('main0', 'main', mh, xc0, y0, ymax, Cw, lo=0.88)
    p.column('main1', 'main', mh, xc1, y0, ymax, Cw, lo=0.88)
    yend = max(p.page.regions['main0'][1][3], p.page.regions['main1'][1][3])
    # rails: one stream, left rail then right rail, ending with the text (or earlier if the gloss runs out)
    p.column('gloss_left', 'gloss', rh, xL, yrl, min(yend + X * 0.5, yrl + (nrail // 2 + 1) * gp + bh.xh * 1.6), Rw, lo=0.78, pitch=gp, allow_short=0.4)
    p.column('gloss_right', 'gloss', rh, xR, yrr, yend + X * 0.5, Rw, lo=0.78, pitch=gp, allow_short=0.4)
    yb = max(b[3] for b in p.boxes) + bh.xh * 1.2
    nbL, nbR = rng0.randint(3, 6), rng0.randint(3, 6)
    p.column('gloss_botL', 'gloss', bh, xL, yb, yb + nbL * gp + bh.xh * 1.6, Wb, lo=0.84, pitch=gp)
    p.column('gloss_botR', 'gloss', bh, xc1, yb, yb + nbR * gp + bh.xh * 1.6, Wb, lo=0.84, pitch=gp)
    # 0-3 tiny real notes in the narrow gap between the columns, then outer-margin notes (same later hand)
    p.notes([(xm + 0.4 * X, y0, xc1 - 0.4 * X, yend)], nh, rng0.randint(0, 3), prefix='gapnote', maxlines=2, tilt=1.5)
    zo = (xR + Rw + 0.8 * X, y0 - 3 * X, W - 18, Hh * 0.85) if recto else (18, y0 - 3 * X, xL - 0.8 * X, Hh * 0.85)
    yfoot = max(b[3] for b in p.boxes)
    p.notes([zo, zo, (xL, yfoot + 2 * X, xL + TW, Hh - 3 * X)], nh, rng0.randint(4, 8), prefix='note')
    p.showthrough(mh, rng0.uniform(0.04, 0.08))
    p.finish('textus_inclusus_f60_v5', recto, rng0.choice(['dark', 'grey']), dict(hands=dict(main=mh.m, gloss_blocks=bh.m, gloss_rails=rh.m, notes=[nh.m]),
             geometry=dict(main_xh=round(X, 1), gloss_xh=round(X * gr, 1), col_width_xh=round(Cw / X, 1), rail_px=int(Rw), block_px=int(Wb),
                           main_pitch_xh=round(mh.pitch / X, 2), gloss_pitch_vs_main=0.75)))

def two_col(seed, main, notes, name, recto=True, outer_gloss=None, skip=0):
    rng0 = random.Random(seed); X = rng0.uniform(24, 27)
    mh = Stream(*main, xh=X, skip=skip); g = int(X * 2.0)
    gh = Stream(*outer_gloss[:2], xh=X * 0.68, **(outer_gloss[2] if len(outer_gloss) > 2 else {})) if outer_gloss else None
    nhs = [Stream(*NOTE[n], xh=X * rng0.uniform(0.5, 0.6), skip=rng0.randrange(0, 60)) for n in notes]
    inner = int(rng0.uniform(110, 150)); outer = int(rng0.uniform(280, 340)) + (int(gh.width + g) if gh else 0)
    W = int(inner + 2 * mh.width + g + outer); Hh = int(W / rng0.uniform(0.67, 0.71))
    p = Pg(name, seed, W, Hh, mh.bg)
    x0 = inner if recto else outer; top = int(Hh * rng0.uniform(0.065, 0.085)); bot = Hh * rng0.uniform(0.80, 0.84)
    p.column('main0', 'main', mh, x0, top, bot); p.column('main1', 'main', mh, x0 + mh.width + g, top, bot)
    yend = max(p.page.regions['main0'][1][3], p.page.regions['main1'][1][3])
    if gh:
        xg = x0 + 2 * mh.width + g + int(1.4 * X) if recto else x0 - int(1.4 * X) - gh.width
        p.column('gloss0', 'gloss', gh, xg, top - gh.xh, yend + X, gh.width, lo=0.8, pitch=mh.pitch * 0.75, allow_short=0.3)
    xo0 = (max(b[2] for b in p.boxes) + X) if recto else 18; xo1 = (W - 18) if recto else (min(b[0] for b in p.boxes) - X)
    zout = (xo0, top, xo1, bot)
    for hi, h in enumerate(nhs): p.notes([zout, zout, (x0, yend + 2 * X, x0 + 2 * mh.width, Hh - 2 * X), (x0, 25, W - 200, top - X)], h, rng0.randint(3, 6), prefix=f'note{hi}_')
    p.showthrough(mh, rng0.uniform(0.04, 0.08))
    p.finish('two_col_gloss_outer_v5' if gh else 'two_col_v5', recto, rng0.choice(['dark', 'grey', 'crop']),
             dict(hands=dict(main=mh.m, gloss=gh.m if gh else None, notes=[h.m for h in nhs])))

def one_col(seed, main, notes, name, recto, rails=None):
    rng0 = random.Random(seed); X = rng0.uniform(25, 28)
    mh = Stream(*main, xh=X); g = int(X * 1.4)
    rh = Stream(*rails[:2], xh=X * 0.68, **(rails[2] if len(rails) > 2 else {})) if rails else None
    nhs = [Stream(*NOTE[n], xh=X * rng0.uniform(0.5, 0.6), skip=rng0.randrange(0, 60)) for n in notes]
    rail = rh.width if rh else 0
    inner = int(rng0.uniform(110, 150)); outer = int(rng0.uniform(330, 420))
    W = int(inner + (rail + g) * (2 if rh else 0) + mh.width + outer); Hh = int(W / rng0.uniform(0.67, 0.71))
    if rh:
        nr = sum(1 for l in rh.L if 0.8 * rail <= l['w'] * rh.xh / l['xh'] <= rail)
        ncol = int((nr // 2) * 0.75 * 1.15) + 2
        Hh = int(max((W * 0.08 + ncol * mh.pitch + 4 * X) / rng0.uniform(0.80, 0.83), W / 0.80))
    p = Pg(name, seed, W, Hh, mh.bg)
    x = (inner if recto else outer) + (rail + g if rh else 0); top = int(W * rng0.uniform(0.07, 0.085)); bot = Hh * rng0.uniform(0.80, 0.84)
    if rh: bot = min(bot, top + ncol * mh.pitch + X * 1.6)
    yend, _ = p.column('main0', 'main', mh, x, top, bot)
    yend = p.page.regions['main0'][1][3]
    if rh:
        p.column('gloss_left', 'gloss', rh, x - g - rail, top - rh.xh, min(yend + X, top + (nr // 2 + 1) * mh.pitch * 0.75 + rh.xh * 1.6), rail, lo=0.8, pitch=mh.pitch * 0.75, allow_short=0.3)
        p.column('gloss_right', 'gloss', rh, x + mh.width + g, top - rh.xh, yend + X, rail, lo=0.8, pitch=mh.pitch * 0.75, allow_short=0.3)
    xr0 = max(b[2] for b in p.boxes) + X; xl1 = min(b[0] for b in p.boxes) - X
    zout = (xr0, top, W - 18, bot) if recto else (18, top, xl1, bot)
    for hi, h in enumerate(nhs): p.notes([zout, zout, (x, yend + 2 * X, x + mh.width, Hh - 2 * X), (x, 25, x + mh.width, top - X)], h, rng0.randint(4, 7), prefix=f'note{hi}_')
    p.showthrough(mh, rng0.uniform(0.04, 0.09))
    p.finish('glossed_single_v5' if rh else 'one_col_notes_v5', recto, rng0.choice(['dark', 'grey', 'blue', 'crop']),
             dict(hands=dict(main=mh.m, gloss=rh.m if rh else None, notes=[h.m for h in nhs])))

BNF248 = ['15.BnFLatin248_f377r', '16.BnFLatin248_89r_Leuiticus']
FRIB = ['51.FribourgMsL84_f108v_Isaiah', '52.FribourgMsL84_60r_Ezechiel']
ADD3020 = 'Cambridge, University Library, ms. Add. 3020'
JOBS = {
 'ti_recto': lambda: f60(301, True, (PBP, BNF248, dict(name='Paris, BnF lat. 248 (PBP 15+16)')), (PBP, '43.BritishLibRoyal1DI_f241_Psalms'), (CM, ADD3020), NOTE['LL106B'], 'v5_ti_recto'),
 'ti_verso': lambda: f60(302, False, (PBP, '43.BritishLibRoyal1DI_f241_Psalms'), (PBP, '20.UCB13026_1v_Iudices'), (CM, ADD3020, dict(skip=50)), NOTE['Macon'], 'v5_ti_verso'),
 'two_col': lambda: two_col(303, (CM, 'Saint-Omer, BM 716, Tome 7'), ['LL110', 'LL106B'], 'v5_two_col'),
 'two_col_gloss': lambda: two_col(304, (CM, 'Saint-Omer, BM 716, Tome 7'), ['Glouc'], 'v5_two_col_outer_gloss', recto=False, outer_gloss=(PBP, '30.Madrid12802_f373_Corinthios'), skip=230),
 'glossed_single': lambda: one_col(305, (CM, 'Lisboa, Bibi. nac., mss illum., 134'), ['Macon'], 'v5_glossed_single', True, rails=(PBP, FRIB, dict(name='Fribourg, BCU Ms. L 84 (PBP 51+52)'))),
 'one_col_notes': lambda: one_col(306, (CM, 'Avranches, Bibliothèque municipale, 0210'), ['Glouc', 'LL106B'], 'v5_one_col_notes', False),
}
if __name__ == '__main__':
    for j in sys.argv[1:]:
        try: JOBS[j]()
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', j, e)
