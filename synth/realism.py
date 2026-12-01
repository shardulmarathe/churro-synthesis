"""Realism measurements for one image strip: the numbers behind "does it look real".

Each measurement here was found in Shardul's blind test (2026-12-01) to separate real CATMuS strips
from the old v6 synthetic pages. They are: ink shadow (halo), fine paper grain, large-scale
mottle, pinholes in strokes, texture inside strokes, edge roughness, and ink darkness. The new
generator (synth/page.py) is checked against real strips of the same codex with these, and
compare_strips() runs over blind-test folders. Pure numpy/OpenCV/scipy, no I/O beyond what
the caller passes in.

GOTCHA: these are diagnostics, not targets to optimise. A page can match every number and still
look fake, or help CHURRO for other reasons. They exist to tell us WHICH cue is off, and the blind
test plus the training result stay the real judges.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi


def strip_stats(img_bgr):
    """Measure one BGR strip and return a dict of the seven realism numbers.

    Ink is found with Otsu on grayscale. The halo is paper brightness minus the mean of a 2 px
    ring around the ink. Grain and mottle are measured only on paper at least 6 px from ink.
    """
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    t, _ = cv2.threshold(g.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = g < t
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ink8 = ink.astype(np.uint8)
    ring = cv2.dilate(ink8, k(2)).astype(bool) & ~ink
    far = ~cv2.dilate(ink8, k(6)).astype(bool)
    core = cv2.erode(ink8, np.ones((3, 3), np.uint8)).astype(bool)
    holes = ndi.binary_fill_holes(ink) & ~ink
    lab, n = ndi.label(holes)
    sizes = ndi.sum(np.ones_like(g), lab, range(1, n + 1)) if n else np.array([])
    edge = ink & ~core
    bg = g[far] if far.any() else g.ravel()
    return {
        "halo": float(bg.mean() - (g[ring].mean() if ring.any() else bg.mean())),
        "grain": float((g - cv2.GaussianBlur(g, (0, 0), 3))[far].std()) if far.any() else 0.0,
        "mottle": float(cv2.GaussianBlur(g, (0, 0), 15)[far].std()) if far.any() else 0.0,
        "pinholes_per_1k": float(1000 * ((sizes >= 1) & (sizes <= 12)).sum() / max(ink.sum(), 1)),
        "stroke_texture": float(g[core].std()) if core.any() else 0.0,
        "edge_ratio": float(edge.sum() / max(ink.sum(), 1)),
        "ink_level": float(g[core].mean()) if core.any() else 0.0,
    }


def mean_stats(imgs):
    """Average strip_stats over a list of strips, so single noisy strips do not decide anything."""
    rs = [strip_stats(i) for i in imgs]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
