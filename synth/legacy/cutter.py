"""Cut a real line only at existing word spaces (v5, locked rule).
A line is cuttable only if: number of blank full-height column gaps >= 0.35 xh equals the number of spaces in GT,
the space gaps are clearly wider than any other blank run, each gap sits near where the text predicts, and every
piece we take has width share == char share within +-20%. Labels are exact substrings of GT. Never joins lines."""
import numpy as np, re

def word_spans(t):
    return [(m.start(), m.end()) for m in re.finditer(r'\S+', t)]

def gaps(a, t, xh):
    """returns list of (x_left_end, x_right_start) for each space, or None if not verifiable."""
    ws = word_spans(t)
    if len(ws) < 2: return None
    if re.search(r'\s{2,}', t.strip()): return None
    k = len(ws) - 1; W = a.shape[1]
    empty = a.max(0) < 0.12
    runs = []; x = 0
    while x < W:
        if empty[x]:
            s = x
            while x < W and empty[x]: x += 1
            if s > 0 and x < W: runs.append((s, x))
        else: x += 1
    big = [r for r in runs if r[1] - r[0] >= 0.35 * xh]
    if len(big) != k: return None
    smaller = [r[1] - r[0] for r in runs if r[1] - r[0] < 0.35 * xh]
    if smaller and max(smaller) > 0.85 * min(r[1] - r[0] for r in big): return None   # no clear separation
    # position check: gap centre vs predicted from char offsets (non-space chars)
    nchar = sum(e - s for s, e in ws)
    acc = 0; pred = []
    for i in range(k):
        acc += ws[i][1] - ws[i][0]; pred.append(acc / nchar * W)
    for (s, e), p in zip(big, pred):
        if abs((s + e) / 2 - p) > 0.12 * W: return None
    return big

def piece_ok(a, t, g, i0, i1):
    """words i0..i1-1 as a piece; check width share vs char share within +-20% (relative)."""
    ws = word_spans(t); W = a.shape[1]
    x0 = 0 if i0 == 0 else g[i0 - 1][1]; x1 = W if i1 == len(ws) else g[i1 - 1][0]
    if i0 == 0 and i1 == len(ws): return True, x0, x1
    nchar = sum(e - s for s, e in ws); pc = sum(ws[j][1] - ws[j][0] for j in range(i0, i1))
    ws_share = (x1 - x0) / W; cs_share = pc / nchar
    return abs(ws_share / cs_share - 1) <= 0.20, x0, x1
