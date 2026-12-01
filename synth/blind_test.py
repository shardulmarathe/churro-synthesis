"""Make a blind real-vs-synthetic look test: numbered pairs of crops, A and B, one of each.

This checks whether our synthetic pages look like real manuscripts before we spend anything on
training. For each pair it takes a one-line strip from a synthetic page (cut at a line box from
the page's JSON record) and a strip of the same size from a real CATMuS line of the same codex
that is not on that page. It randomly names them A/B and writes the answer key to a separate
file that the person taking the test does not open.

Reads the synthetic page PNG + JSON pairs given on the command line and the CATMuS parquet files
under data/raw/catmus_medieval. Writes pair_NN_A.jpg / pair_NN_B.jpg and KEY.json into --out.

GOTCHA: CATMuS line images are polygon crops whose outside is filled with pure black. A real strip
must be cut from inside the polygon, and both crops must go through the same resize and JPEG
encoding. Otherwise the black edge or the compression gives the answer away, and the test
measures the file format instead of realism.
"""

import argparse
import glob
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CATMUS = ROOT / "data" / "raw" / "catmus_medieval"
MASK_MAX = 6  # a pixel with every channel <= 6 is treated as CATMuS polygon fill, not ink
MIN_H = 60    # round 1 allowed 40 px strips, which cut letters off and were too thin to judge


def real_interior(img):
    """Return the largest mask-free band of a CATMuS line image, or None if under 40 px tall.

    Keeps the longest run of rows with no polygon-fill pixels in the middle 90% of the width,
    then trims columns that still touch fill inside that band.
    """
    mask = (img.max(axis=2) <= MASK_MAX)
    h, w = mask.shape
    x0, x1 = int(w * 0.05), int(w * 0.95)
    clean = ~mask[:, x0:x1].any(axis=1)
    best, start = (0, 0), None
    for y, ok in enumerate(list(clean) + [False]):
        if ok and start is None:
            start = y
        elif not ok and start is not None:
            if y - start > best[1] - best[0]:
                best = (start, y)
            start = None
    if best[1] - best[0] < MIN_H:
        return None
    band = img[best[0]:best[1]]
    cols = ~mask[best[0]:best[1]].any(axis=0)
    xs = np.where(cols)[0]
    return band[:, xs.min():xs.max() + 1] if len(xs) else None


def letters_key(s):
    """Lowercase ASCII letters only, so one line transcribed under two conventions still matches."""
    return "".join(ch for ch in (s or "").lower() if "a" <= ch <= "z")


def real_lines(manuscript, exclude_texts, rng, n):
    """Pick n real interior strips of one codex whose text is not used on the synthetic page.

    GOTCHA: the old pages were built from clean_v1 labels, which may spell abbreviations
    differently from the HF CATMuS text. Exclusion therefore compares letters only. An exact-text
    check could let the very same line appear as the "real" crop, and the test would be trivially easy.
    """
    files = [f for f in glob.glob(str(CATMUS / "*" / "*.parquet"))]
    excl = {letters_key(t) for t in exclude_texts}
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["text", "im", "shelfmark", "region"])
        for r in t.to_pylist():
            if (r["shelfmark"] == manuscript and r["region"] == "MainZone"
                    and letters_key(r["text"]) not in excl):
                rows.append(r)
    rng.shuffle(rows)
    out = []
    for r in rows:
        img = cv2.imdecode(np.frombuffer(r["im"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        band = real_interior(img)
        if band is not None and band.shape[1] >= 500:
            out.append(band)
        if len(out) == n:
            break
    return out


def synth_strip(page, box, h):
    """Cut a strip of height h centred on the ink of one line box on a synthetic page.

    GOTCHA: the box includes ascender/descender room, so its geometric centre can sit in blank
    parchment. Round 1 (2026-12-01) produced two near-blank strips that way. The strip is now
    centred on the darkness-weighted row of the ink inside the box.
    """
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float64)
    dark = np.clip(g.mean() - g, 0, None).sum(axis=1)
    cy = y0 + int(round((dark * np.arange(len(dark))).sum() / max(dark.sum(), 1)))
    top = max(0, cy - h // 2)
    return page[top:top + h, x0:x1]


def has_ink(img):
    """True when at least 10% of the strip is dark, so neither side of a pair is blank parchment."""
    return (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 100).mean() >= 0.10


def main():
    """Build the pairs for every synthetic page given and write the images plus KEY.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", nargs=2, action="append", metavar=("PNG", "JSON"), required=True)
    ap.add_argument("--per-page", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key, n = {}, 0
    for png, js in a.page:
        rec = json.load(open(js))
        page = cv2.imread(png)
        main = [l for l in rec["lines"] if l["role"] == "main"]
        # legacy v6 records use manuscript/gt, synth/page.py records use shelfmark/text
        ms = main[0].get("manuscript") or main[0]["shelfmark"]
        reals = real_lines(ms, {l.get("gt") or l["text"] for l in rec["lines"]}, rng, a.per_page)
        pool = main[:]
        rng.shuffle(pool)
        for real in reals:
            pair = None
            while pool and pair is None:
                line = pool.pop()
                syn = synth_strip(page, line["box"], real.shape[0])
                w = min(real.shape[1], syn.shape[1], 1100)
                cand = {"real": real[:, :w], "synthetic": syn[:real.shape[0], :w]}
                if cand["synthetic"].shape == cand["real"].shape and all(map(has_ink, cand.values())):
                    pair = cand
            if pair is None:
                break
            n += 1
            order = ["real", "synthetic"]
            rng.shuffle(order)
            for label, kind in zip("AB", order):
                cv2.imwrite(str(out / f"pair_{n:02d}_{label}.jpg"), pair[kind], [cv2.IMWRITE_JPEG_QUALITY, 92])
            key[f"pair_{n:02d}"] = {"real": "AB"[order.index("real")], "codex": ms, "page": rec["page"]}
    (out / "KEY.json").write_text(json.dumps(key, indent=1))
    print(f"{n} pairs written to {out}")


if __name__ == "__main__":
    main()
