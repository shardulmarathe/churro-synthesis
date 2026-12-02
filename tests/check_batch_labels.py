"""Check the answer keys of an already-generated batch, page by page, against the source CATMuS rows.

tests/test_page_labels.py builds fresh pages and checks them; this checks pages that already exist
(e.g. a Modal batch, synth/make_pages_modal.py) before they become training data. For every page
record under the given directories it verifies:
- each line's label is byte-identical to its source row text[c0:c1] (read back by line_id);
- the source book is train in split/split.json, eligible_ink in registry/books.csv, and not locked;
- no (line_id, char_span) is placed twice on a page;
- no InterlinearLine is placed as main or gloss text;
- no two region boxes overlap (page.region_overlaps, the QA gate's rule).
Run: ./.venv/bin/python -I tests/check_batch_labels.py synth/out/batch3_parts   (exit 0 = all pages pass)
"""

import csv
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth"))
import page as PG  # noqa: E402

RAW = ROOT / "data" / "raw" / "catmus_medieval"


def main():
    """CLI: check every page record under argv dirs; print a summary and exit 1 on any failure."""
    role = json.load(open(ROOT / "split" / "split.json"))["role"]
    ink = {r["shelfmark"]: r["eligible_ink"] == "1" for r in csv.DictReader(open(ROOT / "registry" / "books.csv", encoding="utf-8"))}
    locked = {l.strip() for l in open(ROOT / "registry" / "inputs" / "locked_ocrjit_catmus_test.txt", encoding="utf-8")
              if l.strip() and not l.startswith("#")}
    recs = [p for d in sys.argv[1:] for p in sorted(Path(d).rglob("*.json"))
            if not p.name.endswith(".layout.json") and p.name != "batch.json"]
    tables, bad, n_lines = {}, [], 0
    for p in recs:
        rec = json.loads(p.read_text())
        seen = set()
        for l in rec["lines"]:
            n_lines += 1
            f, i = l["line_id"].rsplit("#", 1)
            if f not in tables:
                tables[f] = pq.read_table(RAW / f, columns=["text", "shelfmark", "line_type"]).to_pylist()
            src = tables[f][int(i)]
            c0, c1 = l["char_span"]
            if l["text"] != src["text"][c0:c1]:
                bad.append(f"{p.name}: label != source for {l['line_id']}")
            s = src["shelfmark"]
            if role.get(s) != "train" or not ink.get(s) or s in locked or s != l["shelfmark"]:
                bad.append(f"{p.name}: ink from non-train/ineligible/locked book {s!r}")
            key = (l["line_id"], c0, c1)
            if key in seen:
                bad.append(f"{p.name}: {key} placed twice")
            seen.add(key)
            if l["role"] in ("main", "gloss") and (src["line_type"] or "").startswith("InterlinearLine"):
                bad.append(f"{p.name}: InterlinearLine placed as {l['role']}: {l['line_id']}")
        bad += [f"{p.name}: regions {a} and {b} overlap" for a, b in PG.region_overlaps(rec["regions"])]
    print(f"{len(recs)} pages, {n_lines} lines, {len(bad)} failures")
    for b in bad[:20]:
        print("  " + b)
    sys.exit(1 if bad or not recs else 0)


if __name__ == "__main__":
    main()
