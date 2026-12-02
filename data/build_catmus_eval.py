"""Build the CATMuS line test and dev sets from the frozen split (split/split.json eval_lines).

run2's second real test (train/PLAN.md, run2): the 16 test books' sampled lines (at most 100 per
book, drawn by split/make_split.py before any model was scored on them) and the 10 dev books' lines,
which pick the training epoch. Writes data/raw/catmus_eval/<role>/refs.jsonl (not tracked) as
{id, ref, book, project, zone, line_type, image}, the same shape as data/raw/tq2025_test/refs.jsonl,
so eval/ and train/train_eval_modal.py read both the same way. The ref is the CATMuS text exactly as written.

GOTCHA: InterlinearLine rows are dropped, the same rule as TranscriboQuest Amendment 1 (their crops
overlap the main lines around them). It removes 4 test and 3 dev lines. Nothing else is filtered: editing real
ground truth after looking at it is not allowed.
GOTCHA: `project` is kept because some CATMuS projects (CREMMA, e-NDP, HTRomance...) overlap
CHURRO-DS, which base churro trained on page by page. Reports split results by it.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "catmus_medieval"
OUT = ROOT / "data" / "raw" / "catmus_eval"
SKIP_LINE_TYPES = ("InterlinearLine",)


def build(role, split):
    """Write <role>/refs.jsonl and JPEG crops for every eval line of the split's <role> books; return the count."""
    ids = [i for b, v in split["eval_lines"].items() if split["role"][b] == role for i in v]
    od = OUT / role / "lines"
    od.mkdir(parents=True, exist_ok=True)
    tables, rows = {}, []
    for lid in ids:
        f, i = lid.rsplit("#", 1)
        if f not in tables:
            tables[f] = pq.read_table(RAW / f, columns=["text", "im", "shelfmark", "region", "line_type", "project"]).to_pylist()
        r = tables[f][int(i)]
        if r["line_type"] in SKIP_LINE_TYPES:
            continue
        p = od / (lid.replace("/", "__").replace("#", "_") + ".jpg")
        img = cv2.imdecode(np.frombuffer(r["im"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"id": f"catmus/{lid}", "ref": r["text"], "book": r["shelfmark"], "project": r["project"],
                     "zone": r["region"], "line_type": r["line_type"], "image": str(p.relative_to(ROOT))})
    (OUT / role / "refs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    return len(rows)


def main():
    """CLI: build both roles and print their sizes."""
    split = json.load(open(ROOT / "split" / "split.json"))
    for role in ("test", "dev"):
        print(role, build(role, split), "lines")


if __name__ == "__main__":
    main()
