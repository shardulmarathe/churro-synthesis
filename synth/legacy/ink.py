"""Ink extraction: keep only the strokes of a real line image, as a soft alpha map."""
import numpy as np, cv2
from scipy import ndimage as ndi

def extract(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    # mask black padding (polygon crops) touching the border
    pad = g < 18
    lab, n = ndi.label(pad)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    padm = np.isin(lab, list(border)) if border else np.zeros_like(pad)
    for i, sl in enumerate(ndi.find_objects(lab), 1):          # solid black blocks inside the crop
        if sl is None: continue
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        area = (lab[sl] == i).sum()
        if area > 0.15 * h * h and area / (hh * ww) > 0.6: padm |= (lab == i)
    padm = cv2.dilate(padm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    g2 = g.copy(); g2[padm] = np.median(g[~padm]) if (~padm).any() else 200
    k = max(15, (h // 2) | 1)
    bg = cv2.medianBlur(np.clip(g2, 0, 255).astype(np.uint8), min(k, 255)).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4)
    bg = np.maximum(bg, g2)  # ink never brighter than paper
    dark = 1 - g2 / np.maximum(bg, 1)
    a = np.clip((dark - 0.10) / (0.42 - 0.10), 0, 1)
    a = a * a * (3 - 2 * a)                     # smoothstep -> soft alpha
    a[padm] = 0
    # drop fragments of neighbour lines: components touching top/bottom edge with centroid in outer band
    lab, n = ndi.label(a > 0.25)
    if n:
        sl = ndi.find_objects(lab)
        for i, s in enumerate(sl, 1):
            y0, y1 = s[0].start, s[0].stop
            cy = ndi.center_of_mass(lab == i)[0] if (y1 - y0) < h else h / 2
            if (y0 == 0 and cy < 0.22 * h) or (y1 == h and cy > 0.78 * h):
                a[s][lab[s] == i] = 0
        # ruling / bar artefacts: long, thin, solid components
        for i, s_ in enumerate(ndi.find_objects(lab), 1):
            if s_ is None: continue
            hh, ww = s_[0].stop - s_[0].start, s_[1].stop - s_[1].start
            comp = lab[s_] == i
            if ww > 4 * hh and ww > 0.8 * h and comp.sum() / (hh * ww) > 0.6: a[s_][comp] = 0
        # specks
        sizes = ndi.sum(np.ones_like(a), lab, range(1, n + 1))
        for i, sz in enumerate(sizes, 1):
            if sz < 6: a[lab == i] = 0
    a = cv2.GaussianBlur(a, (0, 0), 0.6)
    return a

def core_band(a):
    """x-height band (top, baseline) from the row profile."""
    p = a.sum(1); p = np.convolve(p, np.ones(3) / 3, 'same')
    m = p.max() if p.max() > 0 else 1
    on = p > 0.45 * m; c = int(np.argmax(p))
    t = c
    while t > 0 and on[t - 1]: t -= 1
    b = c
    while b < len(p) - 1 and on[b + 1]: b += 1
    return t, b + 1

def tight(a):
    cols = np.where(a.max(0) > 0.15)[0]; rows = np.where(a.max(1) > 0.15)[0]
    if len(cols) == 0: return None
    return cols[0], cols[-1] + 1, rows[0], rows[-1] + 1

def word_gaps(a, text, xh):
    """Map each space in text to a blank column run, conservatively. Returns list of (x_cut) or None."""
    sp = [i for i, ch in enumerate(text) if ch == ' ']
    if not sp: return []
    W = a.shape[1]
    empty = a.max(0) < 0.12
    runs = []; x = 0
    while x < W:
        if empty[x]:
            s = x
            while x < W and empty[x]: x += 1
            if s > 0 and x < W: runs.append((s, x))
        else: x += 1
    for thr in np.linspace(0.75, 0.12, 24):
        gs = [r for r in runs if r[1] - r[0] >= thr * xh]
        if len(gs) == len(sp):
            dev = max(abs((g[0] + g[1]) / 2 - (i + .5) / len(text) * W) for g, i in zip(gs, sp))
            if dev < 0.09 * W:
                return [(g[0] + g[1]) // 2 for g in gs]
    return None
