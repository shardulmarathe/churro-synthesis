"""Render report Figure 7 (example transcriptions) as docs/report/figures/examples.png.

Picks two CATMuS test lines (Graz Ms. 1265, Leipzig Ms 758) where Real + Synthetic is letter-exact
and Base and Real are not, re-scores each model's committed run2 output on them with
eval/metrics.py score_prediction(), and lays them out as HTML. The examples are illustrative,
not representative; the report says so. pdfLaTeX's fonts cannot draw medieval abbreviation
characters (U+A751, U+A770, U+204A, ...), so the table is rendered with Noto Serif by headless
Google Chrome, which needs network access for the Google Fonts stylesheet.
Run: ./.venv/bin/python -I docs/report/make_examples.py
"""
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.metrics import score_prediction  # noqa: E402

SCORE = ROOT / "train/runs/run2/score"
OUT = ROOT / "docs/report/figures/examples.png"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PICK = [("Graz", "dicens. deus"), ("Leipzig", "gloriosam ascensionem")]  # (book prefix, text fragment)
ARMS = [("base", "Base"), ("real", "Real"), ("synth", "Real + Synthetic")]


def rows() -> list:
    """Return [(book, reference, [(prediction, letter edits, diplomatic edits) per arm])] for PICK."""
    refs = {r["id"]: r for r in map(json.loads, open(SCORE / "all.refs.jsonl"))}
    preds = {a: {r["id"]: r["pred"] for r in map(json.loads, open(SCORE / f"all.{a}.preds.jsonl"))} for a, _ in ARMS}
    out = []
    for book, frag in PICK:
        i = next(i for i, r in refs.items() if r["book"].startswith(book) and frag in r["ref"])
        recs = [score_prediction(preds[a][i], refs[i]["ref"], is_native_xml=True) for a, _ in ARMS]
        out.append((refs[i]["book"], refs[i]["ref"], [(r["pred_trim"], r["trim_letter_d"], r["trim_raw_d"]) for r in recs]))
    return out


def main() -> None:
    """Write the HTML, screenshot it at 3x with headless Chrome, crop the white margin, save PNG."""
    cell = lambda t, d="": f'<td class="t">{html.escape(t)}</td><td class="d">{d}</td>'
    body = "".join(f'<tr class="book"><td colspan="3">{html.escape(b)}</td></tr><tr><th>Reference</th>{cell(ref)}</tr>'
                   + "".join(f"<tr><th>{n}</th>{cell(t, f'{dl} / {dr}')}</tr>" for (_, n), (t, dl, dr) in zip(ARMS, o))
                   for b, ref, o in rows())
    page = f'''<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Noto+Serif:wght@400;600&display=block" rel="stylesheet">
<style>body{{margin:0;background:#fff;font-family:"Noto Serif",serif;color:#111}}
table{{border-collapse:collapse;width:700px;font-size:15px;margin:6px}}
th{{text-align:left;font-weight:600;width:128px;padding:2px 8px 2px 0;font-size:13px;vertical-align:top}}
td{{padding:2px 0}} td.d{{text-align:right;font-size:12px;color:#555;white-space:nowrap;padding-left:12px}}
tr.head td{{font-size:12px;color:#555;text-align:right}}
tr.book td{{padding-top:9px;font-style:italic;font-size:13px;border-bottom:1px solid #999}}</style></head>
<body><table><tr class="head"><td></td><td></td><td>edits: letter / diplomatic</td></tr>{body}</table></body></html>'''
    with tempfile.TemporaryDirectory() as d:
        src, shot = Path(d) / "examples.html", Path(d) / "shot.png"
        src.write_text(page, encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                        "--window-size=712,400", "--virtual-time-budget=10000", f"--screenshot={shot}", src.as_uri()],
                       check=True, capture_output=True)
        img = cv2.imread(str(shot))
    ys, xs = np.where(img.min(axis=2) < 245)
    pad = 12
    img = img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
    OUT.parent.mkdir(parents=True, exist_ok=True)  # figures/ is not tracked (the paper lives in Overleaf)
    assert cv2.imwrite(str(OUT), img), f"could not write {OUT}"
    print(f"wrote {OUT.relative_to(ROOT)} {img.shape[1]}x{img.shape[0]}")


if __name__ == "__main__":
    main()
