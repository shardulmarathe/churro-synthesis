"""Write a page layout for one train codex, sized from that codex's own measured lines.

Every width comes from the hand's measured line widths and x-height. Under the locked cut rule
lines are placed WHOLE, since the rule verifies almost no CATMuS line (Shardul's option a,
2026-12-01). Three kinds:
- one_col: one text column;
- two_col: two text columns;
- glossed: a central text column with a gloss column each side, in the same hand at 0.68 x-height.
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

GLOSS = 0.68      # legacy v6: gloss at 0.65-0.72 of the text x-height
FILL = 0.80       # a row must be at least this full (paragraph ends excepted, see page.py fits())
KINDS = ("one_col", "two_col", "glossed")


def build_layout(hand, note_hand, kind, rng, texture_scans, name):
    """Return a layout dict for one page of `kind` in `hand`, with seeded density variation.

    `hand` is a synth/hands.py stats dict. The main column width is the hand's p80 line width, so
    lines between 80% and 100% of it fill a row whole; gloss columns are GLOSS times that width.
    """
    xh = hand["xh"]
    main_w = hand["width_p"][2]
    gap = rng.uniform(1.6, 2.4) * xh
    pitch = rng.uniform(2.0, 2.6) * xh
    if kind == "one_col":
        cols = [main_w]
    elif kind == "two_col":
        cols = [main_w, main_w]
    else:
        cols = [GLOSS * main_w, main_w, GLOSS * main_w]
    block_w = sum(cols) + gap * (len(cols) - 1)
    inner, outer = rng.uniform(0.07, 0.10), rng.uniform(0.12, 0.17)
    W = int(round(block_w / (1 - inner - outer)))
    H = int(round(rng.uniform(1.35, 1.45) * W))
    top, bottom = rng.uniform(0.06, 0.08), rng.uniform(0.15, 0.20)
    has_head = hand.get("running_title", 0) >= 5 and rng.random() < 0.7
    has_num = hand.get("numbering", 0) >= 3 and rng.random() < 0.7
    Y0 = top * H + (1.3 * pitch if has_head or has_num else 0)
    Y1 = (1 - bottom) * H
    if rng.random() < 0.10:  # chapter end: text stops partway down. Capped at 1 in 10 and >= 40% of the
        Y1 = Y0 + rng.uniform(0.40, 0.8) * (Y1 - Y0)  # text block after batch 1 showed near-empty pages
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
    if kind == "glossed":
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
    if note_hand and rng.random() < 0.75:
        nx0 = tx1 + 1.0 * gap
        lay["note_codex"] = note_hand
        lay["note_slot"] = {"x0": round(nx0, 1), "x1": round(W - 0.5 * gap, 1), "xh": round(0.62 * xh, 2),
                            "pitch": round(0.62 * pitch, 2), "scale_range": [0.4, 1.8]}
    return lay


def main():
    """CLI: write synth/layouts/<name>.json for --codex (measured fresh) of --kind."""
    import hands as HS
    ap = argparse.ArgumentParser()
    ap.add_argument("--codex", required=True)
    ap.add_argument("--note-codex")
    ap.add_argument("--kind", choices=KINDS, default="glossed")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    st = HS.stats()
    hand = st.get(a.codex) or HS.measure(a.codex, {})
    scans = json.load(open(ROOT / "synth" / "layouts" / "saintomer_two_col.json"))["texture_scans"]
    lay = build_layout(hand, a.note_codex, a.kind, random.Random(a.seed), scans, a.name)
    out = ROOT / "synth" / "layouts" / f"{a.name}.json"
    out.write_text(json.dumps(lay, indent=1, ensure_ascii=False))
    print(json.dumps({"layout": str(out.relative_to(ROOT)), "size": lay["size"], "density": lay["density"],
                      "rows": {b["id"]: len(b["rows"]) for b in lay["blocks"]}}, indent=1))


if __name__ == "__main__":
    main()
