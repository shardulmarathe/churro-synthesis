"""Cut the small CATMuS sample the demo runs on (demo/sample/), from the full download.

The demo must run from a fresh clone with no 6 GB download, so it ships a few hundred real line
crops from two TRAIN books: BnF lat. 17226 (main hand; its two-column pages need ~50 lines) and
Cod. Sang. 863 (margin-note hand, MarginTextZone lines only). Rows are copied unchanged except the line image, re-encoded as
LOSSLESS WebP (identical pixels, ~half the size). Also copies those two books' entries from
synth/out/hand_stats.json, which synth/make_layout.py needs to size a layout.

Only maintainers run this (it needs data/raw/catmus_medieval). CATMuS Medieval is CC-BY 4.0
(Clérice et al., 2024); demo/sample/NOTICE.md carries the attribution.
Run: ./.venv/bin/python -I demo/make_sample.py
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "catmus_medieval" / "train"
OUT = ROOT / "demo" / "sample"
BOOKS = {  # shelfmark -> (CATMuS zone, lines kept)
    "Paris, BnF, lat. 17226": ("MainZone", 160),                       # main text pool
    "St. Gallen, Stiftsbibliothek, Cod. Sang. 863": ("MarginTextZone", 80),  # page.build reads notes from this zone
}
SEED = 20261209


def webp_lossless(png_bytes: bytes) -> bytes:
    """Re-encode one crop as lossless WebP and prove the pixels did not change."""
    img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 101])  # >100 = lossless
    assert ok and np.array_equal(cv2.imdecode(buf, cv2.IMREAD_COLOR), img), "WebP round-trip changed pixels"
    return buf.tobytes()


def main() -> None:
    """Write demo/sample/train/<source file>.parquet per book, hand_stats.json and NOTICE.md."""
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    stats_all = json.load(open(ROOT / "synth" / "out" / "hand_stats.json"))
    for book, (zone, keep) in BOOKS.items():
        for f in sorted(RAW.glob("*.parquet")):
            t = pq.read_table(f)
            rows = [i for i, (s, r, lang) in enumerate(zip(t.column("shelfmark").to_pylist(), t.column("region").to_pylist(),
                                                           t.column("language").to_pylist()))
                    if s == book and r == zone and lang == "Latin"]
            if not rows:
                continue
            pick = sorted(random.Random(SEED).sample(rows, min(keep, len(rows))))
            sub = t.take(pa.array(pick)).to_pylist()
            for r in sub:
                r["im"] = {"bytes": webp_lossless(r["im"]["bytes"]), "path": None}
            pq.write_table(pa.Table.from_pylist(sub, schema=t.schema), OUT / "train" / f.name)
            print(f"{book}: {len(sub)} of {len(rows)} {zone} lines -> {f.name}")
    json.dump({b: stats_all[b] for b in BOOKS}, open(OUT / "hand_stats.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
