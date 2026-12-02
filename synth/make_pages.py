"""Generate a varied batch of synthetic pages from one seed: many hands, layouts and densities.

This is the one command for producing pages. For page i of a batch with --seed S, the rng
Random(S * 100003 + i) picks:
- a main hand from synth/hands.py eligible_hands (train only, colour, never a locked test book);
- a layout kind (one_col / two_col / glossed) and its density (synth/make_layout.py);
- a margin-note hand, which must be a different codex.
synth/page.py then builds the page, and qa_failures() drops any page whose text blocks
are under-filled; the slot is redrawn up to MAX_ATTEMPTS times. Each page writes <out>/<name>.png, .json (answer key),
.xml (PAGE 2019) and .layout.json (the exact layout used), so any page can be rebuilt from its
files alone. A batch summary goes to <out>/batch.json.

GOTCHA: two machines with different numpy/OpenCV versions can produce slightly different pixels
for the same seed, but the same hands, layouts and labels. Labels never depend on those pixels:
they are the source texts.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth"))
import hands as HS  # noqa: E402
import make_layout as ML  # noqa: E402
import page as PG  # noqa: E402

KIND_WEIGHTS = {"one_col": 0.3, "two_col": 0.35, "glossed": 0.35}
GLOSSED_MIN_LINES = 250   # a glossed page places ~190 lines; hands with fewer usable lines get no glossed pages


MAX_ATTEMPTS = 4
MIN_FILL = 0.90   # each main/gloss block must fill >= 90% of its rows (batch 1: a glossed page with one empty gloss column)


def qa_failures(lay, rec):
    """Return the reasons this page fails the page-quality gate (empty list = passes).

    A main or gloss block that placed under MIN_FILL of its rows means the hand ran out of fitting
    lines. The page would teach a half-empty layout that does not match its own plan, so it is
    dropped and redrawn, never kept. A page whose region boxes intersect (page.region_overlaps)
    fails too, because its reading order and region labels are ambiguous.
    """
    bad = []
    for b in lay["blocks"]:
        if b["role"] not in ("main", "gloss") or not b["rows"]:
            continue
        got = rec["regions"].get(b["id"], {}).get("n_lines", 0)
        if got < MIN_FILL * len(b["rows"]):
            bad.append(f"{b['id']} filled {got}/{len(b['rows'])} rows")
    # fixes-1: overlapping region boxes (5 of 52 pages in synth/out on 2026-12-01, e.g. a page
    # number over the first main row). Same check as tests/test_page_labels.py.
    bad += [f"regions {a} and {b_} overlap" for a, b_ in PG.region_overlaps(rec["regions"])]
    return bad


def plan(i, seed, st, hands, notes, scans):
    """Choose hand, kind, note hand and layout for page i; return (name, layout dict, page seed)."""
    rng = random.Random(seed * 100003 + i)
    hand = rng.choice(hands)
    h = st[hand]
    kinds = [k for k in KIND_WEIGHTS if k != "glossed" or h["main_lines"] * h["usable_frac"] >= GLOSSED_MIN_LINES]
    kind = rng.choices(kinds, [KIND_WEIGHTS[k] for k in kinds])[0]
    note = rng.choice([n for n in notes if n != hand] or [None])
    name = f"b{seed}_{i:04d}_{kind}"
    return name, ML.build_layout(h, note, kind, rng, scans, name), rng.randrange(1 << 30)


def main():
    """CLI: --n pages from --seed into --out (default synth/out/batch_<seed>)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "synth" / "out" / f"batch_{a.seed}"
    st = HS.stats()
    hands, notes = HS.eligible_hands(st), HS.note_hands(st)
    scans = json.load(open(ROOT / "synth" / "layouts" / "saintomer_two_col.json"))["texture_scans"]
    summary = []
    rejected = []
    for i in range(a.n):
        t = time.time()
        for attempt in range(MAX_ATTEMPTS):
            name, lay, pseed = plan(i * 1000 + attempt, a.seed, st, hands, notes, scans)
            img, rec = PG.build(lay, pseed)
            bad = qa_failures(lay, rec)
            if not bad:
                break
            rejected.append({"page": name, "hand": lay["main_codex"], "kind": lay["kind"], "why": bad})
            print(json.dumps({"REJECTED": name, "why": bad}, ensure_ascii=False), flush=True)
        else:
            continue  # every attempt failed QA: no page for this slot, recorded in batch.json
        img, rec = PG.finish_page(img, rec, pseed)
        rec["page"] = name
        PG.save_page(img, rec, out, name)
        (out / f"{name}.layout.json").write_text(json.dumps(lay, indent=1, ensure_ascii=False))
        row = {"page": name, "kind": lay["kind"], "hand": lay["main_codex"], "note_hand": lay.get("note_codex"),
               "lines": len(rec["lines"]), "regions": {k: v["n_lines"] for k, v in rec["regions"].items()},
               "pitch_xh": lay["density"]["pitch_xh"], "seconds": round(time.time() - t, 1)}
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (out / "batch.json").write_text(json.dumps({"seed": a.seed, "n": a.n, "hands": hands, "note_hands": notes,
                                                "pages": summary, "qa_rejected": rejected}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
