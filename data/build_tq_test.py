"""Build the real test set from TranscriboQuest 2025 (Zenodo 17062009, CC-BY-NC-SA 4.0).

This is the project's only real page-level ground truth: human ALTO with SegmOnto zones and
CATMuS-convention transcriptions. None of these books is in CATMuS/medieval or CHURRO-DS
(checked 2026-12-01). Two outputs, both under data/raw/tq2025_test/ (not tracked):
- lines/ + refs.jsonl: every human-transcribed line, cropped from its page with a 6 px pad,
  as {id, ref, book, page, zone, line_type}. This is the line test, scored by eval/.
- pages.jsonl: every page of the allowed books with its zones {type, box, n_lines} and
  transcribed fraction. This is the layout test.

Exclusions follow the hard rules: no Vatican books (Vat. lat. 3083, Pal. lat. 1580), and not
Plut. 78.16, which was already scored in the Nov 30 fresh test.

GOTCHA: ALTO here has no ReadingOrder element, so the order of elements in the file is NOT ground
truth; never score reading order against file order. docs/report/reading_order.py scores it
against a stated GEOMETRIC convention (the one our synthetic pages use) on the two fully
transcribed pages only, and every report of that number must name the convention.
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "transcriboquest2025" / "unz" / "TranscriboQuest2025_Medieval_Latin_Team"
OUT = ROOT / "data" / "raw" / "tq2025_test"
NS = "{http://www.loc.gov/standards/alto/ns-v4#}"
EXCLUDE = {"Vat_Lat_3083": "vatican", "pal_lat_1580": "vatican", "plut_78_16": "scored_in_nov30_fresh",
           # amendment 2026-12-01, before any scoring: Basel A VII 3 is a Greek psalter with a Latin gloss
           # written between the Greek lines, so every Latin line crop contains Greek text (the smoke test
           # showed base churro reading the Greek). It is out of scope (Latin only) and its crops are invalid.
           "Basel_UniversitatsBibliothek_AVIII3": "greek_latin_interlinear"}
# Line types whose ALTO box overlaps neighbouring text, or that are not text lines; never line-test items.
# Same amendment: interlinear crops include the main lines around them; reference/technical signs are glyphs.
SKIP_LINE_TYPES = ("InterlinearLine", "CustomLine:signe_de_renvoi", "CustomLine:technical_sign")
GREEK = re.compile("[\u0370-\u03ff\u1f00-\u1fff]")
BOOK = {  # folder -> shelfmark, as the dataset README names them
    "Basel_UniversitatsBibliothek_AVIII3": "Basel, Universitätsbibliothek, A VII 3",
    "BMG_MS_371": "Grenoble, Bibliothèque municipale, Ms. 371 Rés.",
    "BNF_268": "Paris, BnF, lat. 268",
    "BNF_Latin_7900a": "Paris, BnF, lat. 7900A",
    "bnf_ms_lat_11560": "Paris, BnF, lat. 11560",
    "bodleian_library_ms_laud_lat_53": "Oxford, Bodleian Library, Ms. Laud. Lat. 53",
    "Cambridge_Trinity_College_153_B_5_6": "Cambridge, Trinity College, 153 (B.5.6)",
    "Strasbourg_BNU_Ms_044": "Strasbourg, BNU, Ms. 0.044",
    "VadSlg Ms.312": "St. Gallen, Kantonsbibliothek, VadSlg Ms. 312",
}


def box(el):
    """ALTO HPOS/VPOS/WIDTH/HEIGHT -> [x0, y0, x1, y1] ints."""
    x, y, w, h = (float(el.get(k, 0)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    return [int(x), int(y), int(x + w), int(y + h)]


def tag_of(el, tags):
    """The SegmOnto label of a block or line via its TAGREFS (first ref), or 'untyped'."""
    refs = (el.get("TAGREFS") or "").split()
    return tags.get(refs[0], "untyped") if refs else "untyped"


def main():
    """Walk every allowed ALTO page; write line crops, refs.jsonl and pages.jsonl; print a summary."""
    (OUT / "lines").mkdir(parents=True, exist_ok=True)
    refs, pages, summary, n_greek = [], [], {}, {}
    for d in sorted(p for p in SRC.iterdir() if p.is_dir()):
        if d.name in EXCLUDE or d.name not in BOOK:
            continue
        book = BOOK[d.name]
        # GOTCHA: skip dotfiles. The zip carries macOS "._*.xml" resource forks, which are not XML.
        for xf in sorted(x for x in d.glob("*.xml") if not x.name.startswith(".")):
            t = ET.parse(xf).getroot()
            fn = t.find(f".//{NS}fileName")
            img_path = d / (fn.text if fn is not None and fn.text else xf.stem + ".jpg")
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            tags = {o.get("ID"): o.get("LABEL") for o in t.iter(f"{NS}OtherTag")}
            zones, n_lines, n_tx = [], 0, 0
            for b in t.iter(f"{NS}TextBlock"):
                zl = list(b.iter(f"{NS}TextLine"))
                zones.append({"type": tag_of(b, tags), "box": box(b), "n_lines": len(zl)})
                for i, l in enumerate(zl):
                    n_lines += 1
                    text = " ".join(s.get("CONTENT", "") for s in l.iter(f"{NS}String")).strip()
                    if not text:
                        continue
                    n_tx += 1
                    if tag_of(l, tags).startswith(SKIP_LINE_TYPES):
                        continue
                    if GREEK.search(text):
                        n_greek[book] = n_greek.get(book, 0) + 1
                        continue  # scope is Latin only: Basel A VII 3 is a Greek-Latin psalter
                    x0, y0, x1, y1 = box(l)
                    H, W = img.shape[:2]
                    crop = img[max(0, y0 - 6):min(H, y1 + 6), max(0, x0 - 6):min(W, x1 + 6)]
                    if crop.size == 0:
                        continue
                    lid = f"tq25/{d.name.replace(' ', '_')}/{xf.stem}/{b.get('ID')}/{l.get('ID')}"
                    cp = OUT / "lines" / (lid.replace("/", "__") + ".png")
                    cv2.imwrite(str(cp), crop)
                    refs.append({"id": lid, "ref": text, "book": book, "page": f"{d.name}/{xf.stem}",
                                 "zone": tag_of(b, tags), "line_type": tag_of(l, tags), "image": str(cp.relative_to(ROOT))})
            pages.append({"page": f"{d.name}/{xf.stem}", "book": book, "image": str(img_path.relative_to(ROOT)),
                          "size": [img.shape[1], img.shape[0]], "zones": zones, "n_lines": n_lines,
                          "transcribed_frac": round(n_tx / max(1, n_lines), 3)})
            s = summary.setdefault(book, {"pages": 0, "lines": 0, "transcribed": 0})
            s["pages"] += 1; s["lines"] += n_lines; s["transcribed"] += n_tx
    (OUT / "refs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8")
    (OUT / "pages.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages), encoding="utf-8")
    per_book = {}
    for r in refs:
        per_book[r["book"]] = per_book.get(r["book"], 0) + 1
    print(json.dumps({"latin_line_refs_per_book": per_book, "greek_lines_dropped": n_greek, "line_refs": len(refs),
                      "pages": len(pages)}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
