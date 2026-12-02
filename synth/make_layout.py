"""Write a page layout for one train codex, sized from that codex's own measured lines.

Every width comes from the hand's measured line widths and x-height. Under the locked cut rule
lines are placed WHOLE, since the rule verifies almost no CATMuS line (Shardul's option a,
2026-12-01). Four kinds:
- one_col: one text column;
- two_col: two text columns;
- glossed: a central text column with a gloss column each side, in the same hand at 0.68 x-height;
- glossed_real: a real glossed book (synth/hands.py real_gloss_hands). The main column is its
  MainZone main-text lines and the gloss columns are its OWN MarginTextZone commentary, ragged
  (left-aligned, no minimum fill) at the margin hand's measured x-height. Not in KINDS, so
  make_pages.py batches never draw it; the lead decides whether it enters batches.
All kinds can carry a running head (top centre) and a page number (top outer corner) when the
codex has real RunningTitleZone / NumberingZone lines, plus outer-margin notes from a second hand.

Density varies per page from the seeded rng: line pitch 2.0-2.6 x-height, margins, leaf aspect,
and about 10% of pages ending partway down (a chapter end, at least 40% filled). Layouts are written for a recto;
page.build() shifts them for a verso.

Inputs: hand statistics from synth/hands.py (cached), or a fresh measurement for the CLI.
Outputs: a layout dict for synth/page.build(), or synth/layouts/<name>.json from the CLI.

GOTCHA: some ratios are borrowed, not measured per codex: the pitch range and margins come from
Saint-Omer 716 IIIF pages, gloss 0.68 from the legacy v6 rule. Each layout's "source" says which
numbers are measured and which are borrowed.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth"))
import hands as HS  # noqa: E402

GLOSS = 0.68      # legacy v6: gloss at 0.65-0.72 of the text x-height
FILL = 0.80       # a row must be at least this full (paragraph ends excepted, see page.py fits())
KINDS = ("one_col", "two_col", "glossed")
REAL_GLOSS = "glossed_real"
# glossed_real gloss lines are scaled uniformly to the margin hand's median x-height, within
# 0.8-1.25x. Measured 2026-12-01 on usable margin lines: 0.88-1.12 kept 115/173 (Sang. 18) and
# 155/197 (Sang. 863); 0.8-1.25 keeps 150 and 186; 0.7-1.4 adds only 14 and 6 more.
REAL_GLOSS_SCALE = [0.8, 1.25]


def build_layout(hand, note_hand, kind, rng, texture_scans, name, gloss=None):
    """Return a layout dict for one page of `kind` in `hand`, with seeded density variation.

    `hand` is a synth/hands.py stats dict. The main column width is the hand's p80 line width, so
    lines between 80% and 100% of it fill a row whole; gloss columns are GLOSS times that width.
    For kind glossed_real, `gloss` is the hand's hands.gloss_stats() entry: widths and x-heights
    then come from its main DefaultLine and margin lines, rows are capped by real_rows(), and
    real_leaf() shortens the leaf to the rows the book can fill.
    """
    real = kind == REAL_GLOSS
    if real and not gloss:
        raise ValueError("glossed_real needs the codex's hands.gloss_stats() entry")
    xh = gloss["main_xh"] if real else hand["xh"]
    main_w = gloss["main_width_p"][2] if real else hand["width_p"][2]
    gap = rng.uniform(1.6, 2.4) * xh
    pitch = rng.uniform(2.0, 2.6) * xh
    if kind == "one_col":
        cols = [main_w]
    elif kind == "two_col":
        cols = [main_w, main_w]
    elif real:
        # gloss column = p80 of the margin lines' ink widths at their own size, so ~80% fit whole
        cols = [gloss["gloss_width_p"][2], main_w, gloss["gloss_width_p"][2]]
    else:
        cols = [GLOSS * main_w, main_w, GLOSS * main_w]
    block_w = sum(cols) + gap * (len(cols) - 1)
    inner, outer = rng.uniform(0.07, 0.10), rng.uniform(0.12, 0.17)
    W = int(round(block_w / (1 - inner - outer)))
    H = int(round(rng.uniform(1.35, 1.45) * W))
    top, bottom = rng.uniform(0.06, 0.08), rng.uniform(0.15, 0.20)
    has_head = hand.get("running_title", 0) >= 5 and rng.random() < 0.7
    has_num = hand.get("numbering", 0) >= 3 and rng.random() < 0.7
    # GOTCHA (fixes-1): the text starts 2.0 pitches below the head/number row (was 1.3). At 1.3 the
    # head baseline sat 1.2 pitches (~2.8 x-height) above the first main baseline, and main ascenders
    # (up to ~2.8 x-height) plus the head's descenders crossed it: running_head/page_number regions
    # overlapped main blocks on 5 of 52 pages (poster_batch) and on test_two_col (Nero E VI).
    # 2.0 leaves 1.9 pitches (~4.4 x-height). page.fill() still refuses any line that would collide.
    Y0 = top * H + (2.0 * pitch if has_head or has_num else 0)
    Y1 = (1 - bottom) * H
    chapter_end = rng.random() < 0.10
    if chapter_end:  # chapter end: text stops partway down. Capped at 1 in 10 and >= 40% of the
        Y1 = Y0 + rng.uniform(0.40, 0.8) * (Y1 - Y0)  # text block after batch 1 showed near-empty pages
    H0 = H
    # after every rng draw, so the draw sequence is the same as for the other kinds. GOTCHA: never on
    # a chapter-end page: its blank lower part is the point, and shrinking it gave leaves 0.56x as
    # tall as wide (Sang. 18 and 863, layout seed 1)
    if real and not chapter_end:
        H, Y0, Y1 = real_leaf(gloss, xh, pitch, main_w, cols[0], H, top, bottom, Y0, Y1)
    xs, x = [], inner * W
    for w in cols:
        xs.append((round(x, 1), round(x + w, 1)))
        x += w + gap
    rows = lambda y0, p: [round(y0 + i * p, 1) for i in range(max(0, int((Y1 - y0) // p) + 1))]
    blk = lambda i, role, x_, r, x_h, sr, codex="main", **kw: dict(
        {"id": i, "role": role, "codex": codex, "x0": x_[0], "x1": x_[1], "rows": r, "xh": round(x_h, 2),
         "scale_range": sr, "fill_min": FILL, "cut": False}, **kw)
    blocks = []
    tx0, tx1 = xs[0][0], xs[-1][1]
    if has_head:
        blocks.append(blk("running_head", "running_head", (tx0, tx1), [round(top * H + 0.5 * pitch, 1)], xh,
                          [0.6, 1.5], "head", fill_min=0.0, align="center"))
    if has_num:
        blocks.append(blk("page_number", "page_number", (tx1 - 8 * xh, tx1 + 1.5 * xh), [round(top * H + 0.5 * pitch, 1)],
                          xh, [0.6, 1.5], "number", fill_min=0.0, align="right", outer=True))
    if real:
        # The main column keeps FILL (0.80). Measured 2026-12-01 on MainZone DefaultLine lines, i.e.
        # with the interlinear glosses out: lowering it to 0.5 adds only 1-3 fitting lines per book
        # (Sang. 18 84->87, Sang. 863 107->108, Bamberg 311->313). These books failed the justified
        # filter because CATMuS mixes their interlinear glosses into MainZone, not because the
        # main text itself is ragged.
        main_rows = rows(Y0 + 0.4 * pitch, pitch)
        main_rows = main_rows[:real_rows(gloss["main_xw"], xh, [0.88, 1.12], main_w, FILL)]
        blocks.append(blk("main", "main", xs[1], main_rows, xh, [0.88, 1.12]))
        gxh = gloss["gloss_xh"]
        gp = pitch * gxh / xh   # same pitch in x-heights as the main column, in the gloss hand's size
        # left and right gloss share one pool, so each column gets half the lines that fit
        cap = real_rows(gloss["gloss_xw"], gxh, REAL_GLOSS_SCALE, xs[0][1] - xs[0][0], 0.0) // 2
        for bid, x_ in (("gloss_left", xs[0]), ("gloss_right", xs[2])):
            blocks.append(blk(bid, "gloss", x_, rows(Y0, gp)[:cap], gxh, REAL_GLOSS_SCALE, "gloss",
                              fill_min=0.0, align="left"))
    elif kind == "glossed":
        blocks.append(blk("main", "main", xs[1], rows(Y0 + 0.4 * pitch, pitch), xh, [0.88, 1.12]))
        gp = GLOSS * pitch
        blocks.append(blk("gloss_left", "gloss", xs[0], rows(Y0, gp), GLOSS * xh, [0.58, 0.80]))
        blocks.append(blk("gloss_right", "gloss", xs[2], rows(Y0, gp), GLOSS * xh, [0.58, 0.80]))
    else:
        for i, c in enumerate(xs):
            blocks.append(blk(f"main{i}" if len(xs) > 1 else "main", "main", c, rows(Y0 + 0.4 * pitch, pitch), xh, [0.88, 1.12]))
    lay = {
        "name": name, "kind": kind, "main_codex": hand["shelfmark"], "size": [W, H], "xh": round(xh, 2),
        "density": {"pitch_xh": round(pitch / xh, 3), "margins": {"inner": round(inner, 3), "outer": round(outer, 3),
                    "top": round(top, 3), "bottom": round(bottom, 3)}, "text_end_frac": round(Y1 / H, 3)},
        "source": (f"synth/make_layout.py from measured {hand['shelfmark']}: x-height {xh:.1f}px, main column = p80 line "
                   f"width {main_w:.0f}px. Borrowed: pitch range 2.0-2.6 xh and margins (Saint-Omer 716 IIIF), gloss "
                   f"{GLOSS} xh (legacy v6). Glossed shape after Andrew's 60-OUTLINED.jpg / Bruno's medhw glossed_single."),
        "reading_order_convention": "running head, page number, main column(s) left to right, gloss left, gloss right, "
                                    "then margin notes (each linked to its anchor main line). Chosen 2026-12-01 without Andrew.",
        "texture_scans": texture_scans, "texture_scale": 1.0,
        "texture_source": "blank-margin grime from Saint-Omer 716 IIIF scans (train codex; paper only, no ink)",
        "mottle_std": 8.0, "blocks": blocks,
        # BORROWED: the per-channel factor measured on Saint-Omer 716 (CATMuS crops vs 4 library scans).
        # CATMuS crops of other codices look similarly light, but this was not measured per codex.
        "paper_calibration_bgr": [0.906, 0.945, 0.954],
        "paper_calibration_source": "borrowed from Saint-Omer 716 IIIF calibration (2026-12-01); not measured for this codex",
    }
    if real:
        lay["main_line_types"] = list(HS.REAL_MAIN_TYPES)
        lay["grain_tries"] = HS.REAL_GRAIN_TRIES
        lay["leaf_fit"] = {"height_from_aspect": H0, "height": H}
        lay["source"] = (f"synth/make_layout.py glossed_real from measured {hand['shelfmark']}: main column = p80 width "
                         f"{main_w:.0f}px of usable MainZone DefaultLine lines at x-height {xh:.1f}px; gloss columns = p80 "
                         f"width {cols[0]:.0f}px of its own usable MarginTextZone lines at their median x-height {gxh:.1f}px, "
                         f"ragged (fill_min 0); rows capped at the lines that fit. Borrowed: pitch range 2.0-2.6 xh and "
                         f"margins (Saint-Omer 716 IIIF).")
    if note_hand and rng.random() < 0.75:
        nx0 = tx1 + 1.0 * gap
        lay["note_codex"] = note_hand
        lay["note_slot"] = {"x0": round(nx0, 1), "x1": round(W - 0.5 * gap, 1), "xh": round(0.62 * xh, 2),
                            "pitch": round(0.62 * pitch, 2), "scale_range": [0.4, 1.8]}
    return lay


def real_rows(xw, xh, scale_range, width, fill_min):
    """How many rows of a glossed_real block the codex can fill: its usable lines that fit the block.

    `xw` is the measured [x-height, ink width] list from hands.measure_gloss(). A line fits when
    page.build() fits() would accept it: uniform scale xh / line x-height inside scale_range, and
    scaled width within [fill_min, 1] of the block width. build_layout() caps the block's rows at
    this count, so a page never plans rows that the book's ink cannot fill.
    GOTCHA: the cap is what lets a small book (Cod. Sang. 18: 111 usable main lines) make a full
    page; the QA gate in make_pages.py rejects a block under 90% filled, and the leaf height
    from the borrowed aspect would otherwise plan ~60 main and ~135 gloss rows per column.
    """
    n = 0
    for lxh, w in xw:
        s = xh / lxh
        if scale_range[0] <= s <= scale_range[1] and fill_min * width <= w * s <= width:
            n += 1
    return n


def real_leaf(gloss, xh, pitch, main_w, gloss_w, H, top, bottom, Y0, Y1):
    """Shrink a glossed_real leaf so its text block ends where the book's fillable rows end.

    build_layout() first sizes the leaf from the borrowed aspect (1.35-1.45 x width). A small book
    cannot fill that: Cod. Sang. 18 left the lower ~35% blank (2026-12-01). This keeps the margin
    fractions (top, bottom) and the head offset, and returns (H, Y0, Y1) for a text block just tall
    enough for min(rows that fit, real_rows() cap) in the main column and in each gloss column.
    GOTCHA: the leaf can come out squat (Sang. 18 about 1.0 x width, not ~1.4), because its width
    is fixed by the measured line widths. Leaves that the book can fill are returned unchanged.
    """
    gp = pitch * gloss["gloss_xh"] / xh
    n_main = min(int((Y1 - Y0 - 0.4 * pitch) // pitch) + 1, real_rows(gloss["main_xw"], xh, [0.88, 1.12], main_w, FILL))
    n_gloss = min(int((Y1 - Y0) // gp) + 1, real_rows(gloss["gloss_xw"], gloss["gloss_xh"], REAL_GLOSS_SCALE, gloss_w, 0.0) // 2)
    need = max(0.4 * pitch + (n_main - 1) * pitch, (n_gloss - 1) * gp) + 1.0   # +1 px: rows() floors
    if need >= Y1 - Y0:
        return H, Y0, Y1
    head = Y0 - top * H
    H2 = int(round((need + head) / (1 - top - bottom))) + 1
    return H2, top * H2 + head, (1 - bottom) * H2


def main():
    """CLI: write synth/layouts/<name>.json for --codex (measured fresh) of --kind."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--codex", required=True)
    ap.add_argument("--note-codex")
    ap.add_argument("--kind", choices=KINDS + (REAL_GLOSS,), default="glossed")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    st = HS.stats()
    hand = st.get(a.codex) or HS.measure(a.codex, {})
    gloss = HS.gloss_stats(st).get(a.codex) if a.kind == REAL_GLOSS else None
    scans = json.load(open(ROOT / "synth" / "layouts" / "saintomer_two_col.json"))["texture_scans"]
    lay = build_layout(hand, a.note_codex, a.kind, random.Random(a.seed), scans, a.name, gloss=gloss)
    out = ROOT / "synth" / "layouts" / f"{a.name}.json"
    out.write_text(json.dumps(lay, indent=1, ensure_ascii=False))
    print(json.dumps({"layout": str(out.relative_to(ROOT)), "size": lay["size"], "density": lay["density"],
                      "rows": {b["id"]: len(b["rows"]) for b in lay["blocks"]}}, indent=1))


if __name__ == "__main__":
    main()
