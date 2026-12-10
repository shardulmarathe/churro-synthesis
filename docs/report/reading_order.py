"""Measure reading order on the two fully transcribed real test pages (report Table 6).

TranscriboQuest ALTO has no ReadingOrder element, so the reference order here is GEOMETRIC and set
by the same convention our synthetic pages use: running title, then main text column by column
(left to right, top to bottom), then marginal text top to bottom. Each model's page output
(train/runs/run2/<arm>.preds.jsonl, ids "page/<page>") is split into its emitted <Line> and
<MarginalNote> elements in order; each is matched to the reference line it best transcribes. From
the matches we report coverage (distinct reference lines recovered) and pairwise order accuracy
(fraction of matched line pairs emitted in reference order; 1.0 = perfect, 0.5 = random).

Reads data/raw/tq2025_test/refs.jsonl (line ids carry the ALTO block and line ids) and the ALTO
files under data/raw/transcriboquest2025/unz/. Reuses eval/metrics.py letters() and levenshtein().
"""
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.metrics import letters, levenshtein  # noqa: E402

SRC = ROOT / "data/raw/transcriboquest2025/unz/TranscriboQuest2025_Medieval_Latin_Team"
NS = "{http://www.loc.gov/standards/alto/ns-v4#}"
PAGES = ["VadSlg Ms.312/010", "bnf_ms_lat_11560/14"]  # the only test pages with >95% of lines transcribed
ARMS = ("base", "real", "synth", "synthonly")
MATCH_CER = 0.4    # an emitted line counts as reading a reference line if its letter CER to it is below this
MIN_LETTERS = 6    # shorter emitted lines (numbers, single words) are too ambiguous to place
ZONE_RANK = {"RunningTitleZone": 0, "MainZone": 1}  # anything else (margins) ranks 2, after main text


def line_boxes(page: str) -> dict[str, tuple[float, float]]:
    """Return {ALTO line id: (x centre, y centre)} for one page, read from its ALTO file.

    The page id is "<folder>/<file stem>"; refs.jsonl line ids end in ".../<block id>/<line id>",
    so the ALTO line ID is the join key. Called by reference_order().
    """
    folder, stem = page.split("/")
    alto = next(SRC.glob(f"{folder}/{stem}.xml"))
    out = {}
    for line in ET.parse(alto).iter(f"{NS}TextLine"):
        x, y, w, h = (float(line.get(k, 0)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
        out[line.get("ID")] = (x + w / 2, y + h / 2)
    return out


def reference_order(page: str, refs: list[dict]) -> list[dict]:
    """Sort one page's transcribed lines into the geometric convention described in the module header.

    Main-text columns are found by splitting line x-centres at any gap wider than 20% of the main
    block's horizontal span. GOTCHA: this is our convention, not the editors' order; the report must
    say so, because a different convention (e.g. glosses interleaved with their main lines) would
    change every order score.
    """
    pos = line_boxes(page)
    rows = [{**r, "x": pos[r["id"].rsplit("/", 1)[1]][0], "y": pos[r["id"].rsplit("/", 1)[1]][1]} for r in refs]
    main = [r for r in rows if r["zone"].split(":")[0] == "MainZone"]
    if main:
        xs = sorted(r["x"] for r in main)
        span = max(xs[-1] - xs[0], 1.0)
        # GOTCHA: a cut needs 3+ lines on each side, or one stray short line (an initial, a
        # number) at the block edge becomes a fake column and scrambles the reference order.
        cuts = [(a + b) / 2 for i, (a, b) in enumerate(zip(xs, xs[1:]))
                if b - a > 0.2 * span and i + 1 >= 3 and len(xs) - i - 1 >= 3]
        for r in main:
            r["col"] = sum(r["x"] > c for c in cuts)
    for r in rows:
        r.setdefault("col", 0)
    return sorted(rows, key=lambda r: (ZONE_RANK.get(r["zone"].split(":")[0], 2), r["col"], r["y"]))


def emitted_lines(xml: str) -> list[str]:
    """Text of every emitted line in a CHURRO page output, in emitted order, XML entities decoded.

    GOTCHA: CHURRO nests <Line> elements inside <MarginalNote>, so a note must be split into its
    lines; treating the whole note as one line makes every gloss line unmatchable. A note with no
    inner <Line> counts as one line.
    """
    out = []
    for note, line in re.findall(r"<MarginalNote\b[^>]*>(.*?)</MarginalNote>|<Line\b[^>]*>(.*?)</Line>", xml, re.S):
        parts = (re.findall(r"<Line\b[^>]*>(.*?)</Line>", note, re.S) or [note]) if note else [line]
        out += [html.unescape(re.sub(r"<[^>]+>", "", t)) for t in parts]
    return out


def score(order: list[dict], pred_xml: str) -> dict:
    """Match emitted lines to reference lines and compute coverage and pairwise order accuracy.

    Each emitted line is matched to its closest reference line by letter CER; repeats of an
    already-matched line (loops) are ignored, so only the first reading of a line counts.
    """
    ref_letters = [letters(r["ref"]) for r in order]
    seq, seen = [], set()
    for text in emitted_lines(pred_xml):
        lt = letters(text)
        if len(lt) < MIN_LETTERS:
            continue
        cer, k = min((levenshtein(lt, rl) / max(1, len(rl)), k) for k, rl in enumerate(ref_letters))
        if cer < MATCH_CER and k not in seen:
            seen.add(k)
            seq.append(k)
    pairs = list(combinations(seq, 2))
    block = [order[k]["zone"].split(":")[0] for k in seq]
    same = [(a, b) for (i, a), (j, b) in combinations(enumerate(seq), 2) if block[i] == block[j]]
    return {"ref_lines": len(order), "matched": len(seq),
            "matched_by_block": {z: block.count(z) for z in sorted(set(block))},
            # convention-dependent: main text before margins, as on our synthetic pages
            "order_acc": sum(a < b for a, b in pairs) / len(pairs) if pairs else None,
            # convention-free: order of lines within the same block, and how often the output jumps
            # between blocks beyond the minimum needed to visit each block once
            "within_block_acc": sum(a < b for a, b in same) / len(same) if same else None,
            "extra_block_switches": sum(x != y for x, y in zip(block, block[1:])) - (len(set(block)) - 1) if block else None}


def main() -> None:
    """Print one row per page and arm, plus pooled pair counts, and write reading_order.json."""
    refs = [json.loads(l) for l in open(ROOT / "data/raw/tq2025_test/refs.jsonl")]
    preds = {a: {r["id"]: r["pred"] for r in map(json.loads, open(ROOT / f"train/runs/run2/{a}.preds.jsonl"))
                 if r["id"].startswith("page/")} for a in ARMS}
    out = {}
    for page in PAGES:
        order = reference_order(page, [r for r in refs if r["page"] == page])
        for a in ARMS:
            out[f"{page}|{a}"] = s = score(order, preds[a][f"page/{page}"])
            f = lambda v: "n/a" if v is None else f"{v:.3f}"
            print(f"{page:22} {a:10} matched {s['matched']:3}/{s['ref_lines']} {s['matched_by_block']}  "
                  f"order_acc {f(s['order_acc'])}  within_block {f(s['within_block_acc'])}  "
                  f"extra_switches {s['extra_block_switches']}")
    json.dump(out, open(Path(__file__).with_name("reading_order.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
