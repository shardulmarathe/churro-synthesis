"""Whole-page realism measurements: ruling, vertical bounding rules, paper colour and edge aging.

The line-strip numbers (synth/realism.py) cannot see page-level gaps. Shardul's side-by-side with
real Saint-Omer f.20r (2026-12-01) showed several anyway: near-invisible ruling, no vertical rules,
grey-olive paper instead of warm cream, and no worn edges. This measures those on a real IIIF scan
and on a synthetic page with the same code, so the generator is calibrated from evidence. Pure
numpy/OpenCV; the CLI prints real vs synthetic.

GOTCHA: IIIF scans may come downscaled (the Saint-Omer server caps at 5000 px). Pass --real-scale
(downloaded width / native canvas width). Thicknesses and waviness are reported in NATIVE pixels;
otherwise a 0.87-scale scan would look as if its rules were thinner than ours.
"""

import argparse
import json

import cv2
import numpy as np


def leaf_box(img):
    """Bounding box (x0, y0, x1, y1) of the leaf: the largest bright region, excluding dark backdrop.

    A synthetic page with no backdrop returns the whole image.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (cv2.GaussianBlur(g, (0, 0), 8) > 90).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return 0, 0, img.shape[1], img.shape[0]
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[i, :4]
    return int(x), int(y), int(x + w), int(y + h)


def _darkness(g, paper):
    """Darkness relative to local paper level, in grey levels (0 = paper)."""
    return np.clip(paper - g, 0, None)


def rules(img, box, scale, axis):
    """Measure long straight thin dark lines along one axis: 'h' = text ruling, 'v' = bounding rules.

    Morphological opening of the darkness map with a 140 native-px line kernel keeps only dark runs
    at least that long, which removes letters and keeps rules. Reports:
    - depth: median darkness on the rule centreline, in grey levels below paper;
    - thickness_px: native px at half depth;
    - coverage: fraction of the leaf's length crossed by rules;
    - wave_std_px / wave_p2p_px: deviation of each rule's centreline from its own best-fit straight
      line, over 600 native px windows.
    """
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 61).astype(np.float32)
    d = _darkness(g, paper)
    d[d > 60] = 0  # ink is far darker than ruling; zeroing it keeps letters from merging into "rules"
    L = max(15, int(140 * scale))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1) if axis == "h" else (1, L))
    op = cv2.morphologyEx(d, cv2.MORPH_OPEN, k)
    on = op > 4
    if on.sum() < 50:
        return {"found": False}
    vals = op[on]
    depth = float(np.median(vals))
    # thickness: per column (h) or row (v), count consecutive "on" pixels across the line
    prof = on if axis == "h" else on.T
    runs = []
    for col in prof.T[:: max(1, prof.shape[1] // 400)]:
        idx = np.flatnonzero(col)
        if len(idx):
            br = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            runs += [len(b) for b in br]
    thick = float(np.median(runs)) / scale if runs else 0.0
    # waviness: label rules, fit a line to each centreline, residuals in native px
    n, lab, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8))
    stds, p2ps, lens = [], [], []
    for i in range(1, n):
        span = st[i, cv2.CC_STAT_WIDTH if axis == "h" else cv2.CC_STAT_HEIGHT]
        if span < 600 * scale:
            continue
        ys, xs = np.nonzero(lab == i)
        a, b = (xs, ys) if axis == "h" else (ys, xs)
        order = np.argsort(a)
        a, b = a[order], b[order]
        ua = np.unique(a)
        cb = np.array([b[a == u].mean() for u in ua[:: 3]])
        ua = ua[:: 3]
        fit = np.polyval(np.polyfit(ua, cb, 1), ua)
        r = (cb - fit) / scale
        stds.append(float(r.std()))
        p2ps.append(float(np.percentile(r, 97) - np.percentile(r, 3)))
        lens.append(span / scale)
    length = (x1 - x0) if axis == "h" else (y1 - y0)
    cover = float(on.any(axis=0 if axis == "h" else 1).mean())
    return {"found": True, "depth": round(depth, 1), "thickness_px": round(thick, 2),
            "coverage": round(cover, 3), "n_long_rules": len(stds),
            "wave_std_px": round(float(np.median(stds)), 2) if stds else None,
            "wave_p2p_px": round(float(np.median(p2ps)), 2) if p2ps else None,
            "leaf_len_px": int(length / scale)}


def aging(img, box):
    """Paper colour and aging over the leaf.

    Reports:
    - paper_rgb: median paper colour;
    - lab: L*, a*, b* (b* is how warm or yellow);
    - large_std: page-scale tone variation, std after a sigma-60 blur, paper only;
    - edge_drop: how much darker paper is in the outer 3% band of each side than in the centre;
    - stain_frac: fraction of paper at least 12 grey levels darker than its surroundings in blobs
      wider than 15 px.
    """
    x0, y0, x1, y1 = box
    im = img[y0:y1, x0:x1]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper_lvl = np.percentile(g, 75)
    pm = g > 0.72 * paper_lvl  # paper (not ink, not ruling)
    rgb = np.median(im[pm], axis=0)[::-1]
    lab = cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    L, a, b = lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128
    gp = g.copy()
    gp[~pm] = np.median(g[pm])
    big = cv2.GaussianBlur(gp, (0, 0), 60)
    h, w = g.shape
    c = big[int(.3 * h):int(.7 * h), int(.3 * w):int(.7 * w)].mean()
    e = lambda sl: float(c - big[sl].mean())
    bw, bh = max(2, int(.03 * w)), max(2, int(.03 * h))
    local = cv2.GaussianBlur(gp, (0, 0), 40)
    stain = ((local - cv2.GaussianBlur(gp, (0, 0), 8)) > 12) & pm
    stain = cv2.morphologyEx(stain.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)).astype(bool)
    return {"paper_rgb": [int(v) for v in rgb], "L": round(L, 1), "a": round(a, 1), "b": round(b, 1),
            "large_std": round(float(big[pm].std()), 2),
            "edge_drop": {"left": round(e(np.s_[:, :bw]), 1), "right": round(e(np.s_[:, -bw:]), 1),
                          "top": round(e(np.s_[:bh, :]), 1), "bottom": round(e(np.s_[-bh:, :]), 1)},
            "stain_frac": round(float(stain.mean()), 4)}


def measure(path, scale=1.0):
    """Run every page-level measurement on one image file and return a dict."""
    img = cv2.imread(path)
    box = leaf_box(img)
    return {"file": path, "leaf_box": box, "ruling_h": rules(img, box, scale, "h"),
            "ruling_v": rules(img, box, scale, "v"), "aging": aging(img, box)}


def main():
    """CLI: measure --real pages (with --real-scale) and --synth pages; print JSON per page."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="*", default=[])
    ap.add_argument("--real-scale", type=float, default=1.0)
    ap.add_argument("--synth", nargs="*", default=[])
    a = ap.parse_args()
    for p in a.real:
        print("REAL ", json.dumps(measure(p, a.real_scale)))
    for p in a.synth:
        print("SYNTH", json.dumps(measure(p, 1.0)))


if __name__ == "__main__":
    main()
