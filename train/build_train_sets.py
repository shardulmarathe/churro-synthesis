"""Build the two training sets for the first comparison (train/PLAN.md), fixed before any result.

- real_lines.jsonl: up to PER_BOOK real CATMuS MainZone line crops from every book that is train
  in split.json AND eligible_ink in the registry, so the 22 locked OCR-JIT test books are excluded.
  Each target is the line's exact CATMuS text wrapped in churro's HistoricalDocument XML.
- synth_pages.jsonl: train/format.py examples from one synthetic batch directory.
Images are re-encoded as JPEG q92 with longest side <= 2048 px (pages) so Modal payloads stay small.
Real scans are JPEG too, so this is not a train/test format mismatch.
Writes data/raw/train_sets/<name>/*.jpg (not tracked) and train/sets/*.jsonl.

GOTCHA: sampling is seeded (SEED) and per-book capped so no single book dominates. Change neither
after seeing results: that would be tuning on the test set by another name.
"""

import argparse
import csv
import glob
import json
import random
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import format as F  # noqa: E402

sys.path.insert(0, str(ROOT / "synth"))
import page as PG  # noqa: E402

SEED, PER_BOOK = 0, 20


def line_target(text):
    """A single real line as churro HistoricalDocument XML (same metadata policy as format.py)."""
    return (f'<HistoricalDocument xmlns="{F.NS}">\n  <Metadata>\n    <Language>Latin</Language>\n'
            "    <WritingDirection>ltr</WritingDirection>\n    <Script>Latin</Script>\n  </Metadata>\n"
            f"  <Page>\n    <Body>\n      <Paragraph>\n        <Line>{escape(text)}</Line>\n"
            "      </Paragraph>\n    </Body>\n  </Page>\n</HistoricalDocument>")


def jpeg(img, out, max_side=None):
    """Write img as JPEG q92 (optionally downscaled so the longest side <= max_side)."""
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def real_lines():
    """Sample real train-book lines; return example rows."""
    role = json.load(open(ROOT / "split" / "split.json"))["role"]
    ink = {r["shelfmark"] for r in csv.DictReader(open(ROOT / "registry" / "books.csv", encoding="utf-8")) if r["eligible_ink"] == "1"}
    books = {s for s, r in role.items() if r == "train" and s in ink}
    by_book = {}
    for f in sorted(glob.glob(str(ROOT / "data" / "raw" / "catmus_medieval" / "*" / "*.parquet"))):
        rel = str(Path(f).relative_to(ROOT / "data" / "raw" / "catmus_medieval"))
        t = pq.read_table(f, columns=["text", "im", "shelfmark", "region", "language"]).to_pylist()
        for i, r in enumerate(t):
            if r["shelfmark"] in books and r["region"] == "MainZone" and r["language"] == "Latin" and (r["text"] or "").strip():
                by_book.setdefault(r["shelfmark"], []).append((f"{rel}#{i}", r))
    rng = random.Random(SEED)
    dropped = [0]
    od = ROOT / "data" / "raw" / "train_sets" / "real_lines"
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sorted(by_book):
        for lid, r in rng.sample(by_book[s], min(PER_BOOK, len(by_book[s]))):
            img = cv2.imdecode(np.frombuffer(r["im"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            # Amendment 2 (2026-12-01, before training): drop crops holding writing not in their label
            # (neighbour-line fragments, interlinear words). That was 121 of 1,279 sampled lines (9.5%).
            # Same rule synthetic pages use (page.extra_writing), so both arms see equally clean real lines.
            e = PG.extract(img)
            if e is None or PG.extra_writing(e["core"], e["band"], e["xh"]):
                dropped[0] += 1
                continue
            p = od / (lid.replace("/", "__").replace("#", "_") + ".jpg")
            jpeg(img, p)
            rows.append({"id": f"real/{lid}", "image": str(p.relative_to(ROOT)), "system": F.SYSTEM,
                         "target": line_target(r["text"]), "kind": "real_line", "book": s})
    print(f"real_lines: dropped {dropped[0]} sampled lines that fail page.extra_writing")
    return rows


def synth_pages(batch_dir):
    """Format a synthetic batch with train/format.py and re-encode its images; return example rows."""
    d = ROOT / batch_dir
    od = ROOT / "data" / "raw" / "train_sets" / "synth_pages"
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for jf in sorted(d.glob("*.json")):
        if jf.name.endswith(".layout.json") or jf.name == "batch.json":
            continue
        rec = json.loads(jf.read_text())
        p = od / f"{rec['page']}.jpg"
        jpeg(cv2.imread(str(d / f"{rec['page']}.png")), p, max_side=2048)
        rows.append({"id": f"synth/{rec['page']}", "image": str(p.relative_to(ROOT)), "system": F.SYSTEM,
                     "target": F.page_to_xml(rec), "kind": "synthetic_page", "book": rec["main_codex"]})
    return rows


def main():
    """CLI: write train/sets/real_lines.jsonl and, with --synth-batch, train/sets/synth_pages.jsonl."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-batch")
    a = ap.parse_args()
    out = ROOT / "train" / "sets"
    out.mkdir(parents=True, exist_ok=True)
    rl = real_lines()
    (out / "real_lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rl), encoding="utf-8")
    print(f"real_lines: {len(rl)} lines from {len({r['book'] for r in rl})} books")
    if a.synth_batch:
        sp = synth_pages(a.synth_batch)
        (out / "synth_pages.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sp), encoding="utf-8")
        print(f"synth_pages: {len(sp)} pages from {len({r['book'] for r in sp})} hands")


if __name__ == "__main__":
    main()
