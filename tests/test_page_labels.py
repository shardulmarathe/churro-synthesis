"""Guard the label contract of synth/page.py on a freshly generated page.

The whole pipeline is worthless if a page's answer key drifts from its ink, so this checks it
directly. It builds one Saint-Omer page with synth.page.build() and verifies:
- every placed line's label is byte-identical to its source CATMuS row text (L2 = exact source);
- every line comes from a codex split.json marks train;
- no line is used twice on the page;
- every ink spot (a blemish) is at least 12 px from all placed ink, so no letter is touched.

Run: ./.venv/bin/python -I tests/test_page_labels.py   (exit 0 = all checks passed)
Needs data/raw/catmus_medieval and split/split.json, CPU only, about 20 s.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth"))
import page as PG  # noqa: E402


def main():
    """Build a page, then run each check and exit non-zero on the first failure."""
    img, rec = PG.build(str(ROOT / "synth" / "layouts" / "saintomer_two_col.json"), 11)
    role = json.load(open(ROOT / "split" / "split.json"))["role"]
    texts = {}
    for l in rec["lines"]:
        f, row = l["line_id"].split("#")
        if f not in texts:
            texts[f] = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f, columns=["text"]).column("text").to_pylist()
        assert l["text"] == texts[f][int(row)], f"label drifted from source for {l['line_id']}"
        assert role.get(l["shelfmark"]) == "train", f"non-train ink: {l['shelfmark']}"
    ids = [l["line_id"] for l in rec["lines"]]
    assert len(ids) == len(set(ids)), "a source line was placed twice"
    assert len(ids) > 0, "page has no lines"
    # rebuild the placed ink from each line's SOURCE crop, not from dark page pixels: an ink spot is
    # itself dark, so a darkness mask would measure the spot's distance to itself (first run,
    # 2026-12-01). box = placement offset + the core's min x/y, which recovers the offset exactly.
    ink = np.zeros(img.shape[:2], bool)
    for l in rec["lines"]:
        f, row = l["line_id"].split("#")
        im = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f, columns=["im"]).column("im")[int(row)].as_py()
        e = PG.extract(cv2.imdecode(np.frombuffer(im["bytes"], np.uint8), cv2.IMREAD_COLOR))
        ys, xs = np.nonzero(e["core"])
        top, left = l["box"][1] - ys.min(), l["box"][0] - xs.min()
        yy, xx = ys + top, xs + left
        ok = (yy >= 0) & (yy < ink.shape[0]) & (xx >= 0) & (xx < ink.shape[1])
        ink[yy[ok], xx[ok]] = True
    D = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    spots = [b for b in rec["blemishes"] if b["type"] == "ink_spot"]
    for b in spots:
        x, y = b["at"]
        assert D[y, x] >= 12, f"ink spot at {b['at']} is {D[y, x]:.1f} px from writing"
    print(f"OK: {len(ids)} lines exact-labelled, train-only, unique; {len(spots)} ink spots clear of writing")


if __name__ == "__main__":
    main()
