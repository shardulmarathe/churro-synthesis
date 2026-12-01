"""v6b line QA: reject a source line whose crop holds writing that is not in its label (interlinear words, a
neighbour line's text). Floating ink = connected components that do not touch the line's x-height band. Single
abbreviation marks / superscript letters are small and isolated; an interlinear word is a horizontal run of floating
components. Reject if any run above or below the band is wider than 2.6 x-heights, or if floating ink is > 6% of ink."""
import numpy as np, ink
from scipy import ndimage as ndi
def floating_runs(l):
    a = l['a']; xh = l['xh']; t, b = ink.core_band(a)
    lab, n = ndi.label(a > 0.3); objs = ndi.find_objects(lab)
    up, dn = [], []; fl = 0.0; tot = float((a > 0.3).sum()) + 1e-6
    for i, sl in enumerate(objs, 1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if (lab[sl] == i).sum() < 0.05 * xh * xh or (y1 - y0) < 0.2 * xh: continue          # specks / dust, not writing
        if y1 <= t + 0.12 * xh: up.append((x0, x1)); fl += (lab[sl] == i).sum()
        elif y0 >= b - 0.12 * xh: dn.append((x0, x1)); fl += (lab[sl] == i).sum()
    def runs(iv):
        iv = sorted(iv); out = []
        for x0, x1 in iv:
            if out and x0 - out[-1][1] < 0.6 * xh: out[-1][1] = max(out[-1][1], x1)
            else: out.append([x0, x1])
        return [(r[1] - r[0]) / xh for r in out]
    return runs(up), runs(dn), fl / tot
def no_extra_writing(l):
    up, dn, frac = floating_runs(l)
    return max(up + dn + [0]) <= 2.6 and frac <= 0.06
