"""Guard the label contract of synth/page.py on a freshly generated page.

The whole pipeline is worthless if a page's answer key drifts from its ink, so this checks it
directly. It builds one Saint-Omer page with synth.page.build() and verifies:
- every placed line's label is byte-identical to its source CATMuS row text (L2 = exact source);
- every line comes from a codex split.json marks train;
- no ink is placed twice: (line_id, char_span) is unique, and pieces of one line (cut at verified
  spaces, as margin notes may be) have pairwise non-overlapping char_spans and crop_px ranges;
- every ink spot (a blemish) is at least 12 px from all placed ink, so no letter is touched;
- no placed line had a mark-like piece removed by extract() (lost_marks == 0);
- on block layouts: every region in the reading order exactly once, reading indices contiguous,
  note links point at real main lines, and no two region boxes overlap;
- the PAGE XML export validates against schema/pagecontent_2019-07-15.xsd (when xmllint exists).
Covers the two fixed layouts plus one generated layout of each kind (one_col, two_col, glossed),
(maz915_glossed.json is a fixed regression fixture for label correctness, not fill: Mazarine 915 is
still train + eligible_ink but no longer a generated-page hand since fixes-1),
and one glossed_real page, whose gloss lines must be that same book's MarginTextZone rows and
whose main lines must be its MainZone DefaultLine rows (read back from the source parquet).
First, check_fill_mask() checks on two known source lines that interior polygon fill is not copied as
ink while real near-black ink is kept.

Run: ./.venv/bin/python -I tests/test_page_labels.py   (exit 0 = all checks passed)
Needs data/raw/catmus_medieval and split/split.json, CPU only, about 5 min (4:42 on 2026-12-01, fixes-1 final;
plus a one-off gloss_stats measurement when synth/out/gloss_stats.json is out of date).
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
import pagexml  # noqa: E402
import hands as HS  # noqa: E402
import make_layout as ML  # noqa: E402
import random
import shutil
import subprocess


_LT = {}


def line_type_of(f, row):
    """CATMuS line_type of one source row (cached per parquet file)."""
    if f not in _LT:
        _LT[f] = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f, columns=["line_type"]).column("line_type").to_pylist()
    return _LT[f][row] or ""


def check(layout, seed):
    """Build one page from `layout` (a file name in synth/layouts or a layout dict), then run every
    check; raise AssertionError on the first failure. Returns the page record for kind-specific checks."""
    img, rec = PG.build(layout if isinstance(layout, dict) else str(ROOT / "synth" / "layouts" / layout), seed)
    if isinstance(layout, dict):
        layout = layout["name"]
    role = json.load(open(ROOT / "split" / "split.json"))["role"]
    texts = {}
    for l in rec["lines"]:
        f, row = l["line_id"].split("#")
        if f not in texts:
            texts[f] = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f, columns=["text"]).column("text").to_pylist()
        c0, c1 = l["char_span"]
        assert l["text"] == texts[f][int(row)][c0:c1], f"label is not the exact source span for {l['line_id']}"
        if l["label_rule"] == "exact_source_text":
            assert l["text"] == texts[f][int(row)], f"whole-line label drifted for {l['line_id']}"
        assert role.get(l["shelfmark"]) == "train", f"non-train ink: {l['shelfmark']}"
        if l["role"] in ("main", "gloss") and l.get("catmus_zone", "MainZone") == "MainZone":
            lt = line_type_of(f, int(row))
            assert not lt.startswith("InterlinearLine"), f"interlinear line placed as {l['role']}: {l['line_id']}"
    ids = [l["line_id"] for l in rec["lines"]]
    # No ink placed twice (Shardul, 2026-12-01): a line may appear as several pieces cut at verified
    # spaces (margin notes use cut: True), so (line_id, char_span) must be unique, and the pieces of
    # one line_id must have pairwise non-overlapping char spans AND crop_px column ranges.
    keys = [(l["line_id"], tuple(l["char_span"])) for l in rec["lines"]]
    assert len(keys) == len(set(keys)), "a source line piece was placed twice"
    by_line = {}
    for l in rec["lines"]:
        by_line.setdefault(l["line_id"], []).append(l)
    for lid, ps in by_line.items():
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                assert a["char_span"][1] <= b["char_span"][0] or b["char_span"][1] <= a["char_span"][0], \
                    f"overlapping char spans placed from {lid}"
                assert a["crop_px"][1] <= b["crop_px"][0] or b["crop_px"][1] <= a["crop_px"][0], \
                    f"overlapping crop columns placed from {lid}"
    assert len(ids) > 0, "page has no lines"
    # rebuild the placed ink from each line's SOURCE crop, not from dark page pixels: an ink spot is
    # itself dark, so a darkness mask would measure the spot's distance to itself (first run,
    # 2026-12-01). box = placement offset + the core's min x/y, which recovers the offset exactly.
    ink = np.zeros(img.shape[:2], bool)
    for l in rec["lines"]:
        f, row = l["line_id"].split("#")
        im = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f, columns=["im"]).column("im")[int(row)].as_py()
        e = PG.extract(cv2.imdecode(np.frombuffer(im["bytes"], np.uint8), cv2.IMREAD_COLOR))
        # fixes-1: extract() must not have removed a mark-like piece of this line (the label may need it)
        assert e["lost_marks"] == 0, f"line {l['line_id']} placed with {e['lost_marks']} removed mark-like piece(s)"
        px0, px1 = l.get("crop_px", [0, e["core"].shape[1]])
        e = PG.slice_scale(e, px0, px1, l.get("scale", 1.0))   # rebuild exactly what was placed (gloss is scaled)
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
    # layout labels: every region appears once in reading order, line reading indices run 0..n-1,
    # each line's region exists, each note link points at a real main line
    order = rec.get("region_order", [])
    if order:
        assert sorted(order) == sorted(rec["regions"]) and len(order) == len(set(order)), "region order != regions"
        assert sorted(l["reading_index"] for l in rec["lines"]) == list(range(len(rec["lines"]))), "reading index gap"
        assert all(l["region"] in rec["regions"] for l in rec["lines"]), "line in unknown region"
        by_idx = {l["reading_index"]: l for l in rec["lines"]}
        for lk in rec["links"]:
            assert lk["from"] in rec["regions"] and by_idx[lk["to_reading_index"]]["role"] == "main", f"bad link {lk}"
        # no two region boxes may overlap (gloss over text = unreadable page). Same function as the
        # QA gate in make_pages.qa_failures(), so the two cannot disagree.
        bad = PG.region_overlaps(rec["regions"])
        assert not bad, f"regions {bad[0][0]} and {bad[0][1]} overlap"
    # PAGE XML must validate against the pinned 2019 schema (xmllint ships with macOS and most Linux)
    xml = ROOT / "synth" / "out" / "_test_page.xml"
    xml.parent.mkdir(parents=True, exist_ok=True)
    xml.write_text(pagexml.to_page_xml(rec, "_test_page.png"), encoding="utf-8")
    if shutil.which("xmllint"):
        r = subprocess.run(["xmllint", "--noout", "--schema", str(ROOT / "schema" / "pagecontent_2019-07-15.xsd"), str(xml)],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"PAGE XML invalid: {r.stderr[-400:]}"
    print(f"OK {layout}: {len(ids)} lines exact-labelled, train-only, unique; {len(spots)} ink spots clear; "
          f"{len(order)} regions in order, {len(rec.get('links', []))} links valid")
    return rec


def check_real_gloss(rec):
    """glossed_real contract: gloss = the main book's own margin commentary, main = its main text.

    Reads each placed line's CATMuS region and line_type back from its parquet row, so a page whose
    gloss came from another book, or from MainZone lines, or whose main column took interlinear
    glosses, fails here even though its labels are exact. Called by main() on one generated page.
    """
    meta = {}
    n = {"gloss": 0, "main": 0}
    for l in rec["lines"]:
        f, row = l["line_id"].split("#")
        if f not in meta:
            meta[f] = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f,
                                    columns=["shelfmark", "region", "line_type"]).to_pylist()
        m = meta[f][int(row)]
        if l["role"] == "gloss":
            assert m["shelfmark"] == rec["main_codex"] and m["region"] == "MarginTextZone" == l["catmus_zone"], \
                f"gloss line {l['line_id']} is not the main book's own margin text: {m}"
        elif l["role"] == "main":
            assert m["shelfmark"] == rec["main_codex"] and m["region"] == "MainZone" and m["line_type"] == "DefaultLine", \
                f"main line {l['line_id']} is not a main-text line of the main book: {m}"
        n[l["role"]] = n.get(l["role"], 0) + 1
    assert n["gloss"] > 0 and n["main"] > 0, f"glossed_real page lacks a main or gloss line: {n}"
    print(f"OK glossed_real sources: {n['main']} main lines MainZone/DefaultLine and {n['gloss']} gloss lines "
          f"MarginTextZone, all from {rec['main_codex']}")


def source_crop(line_id):
    """Decode one CATMuS line crop from data/raw by its line_id (for the fill_mask checks)."""
    f, row = line_id.split("#")
    im = pq.read_table(ROOT / "data" / "raw" / "catmus_medieval" / f, columns=["im"]).column("im")[int(row)].as_py()
    return cv2.imdecode(np.frombuffer(im["bytes"], np.uint8), cv2.IMREAD_COLOR)


def check_fill_mask():
    """page.fill_mask() removes interior polygon fill and never real ink, on two known real lines.

    Sang. 863 'Vox quondã ...' copied black polygon bridges between its words as ink before
    fixes-1, so its core must now hold no pure-black (max channel <= 4) pixel. Saint-Omer 716 #392
    has 5,943 core pixels of real ink darker than 18, so fill_mask must add nothing to pad_mask there.
    """
    img = source_crop("train/L-Lat.C-11.S-Car.St__Gallen__Stiftsbibliothek__Cod__Sang__863.H-c5263.Part-0.parquet#182")
    assert (PG.fill_mask(img) & ~PG.pad_mask(img)).any(), "fill_mask found no interior fill on Sang. 863 #182"
    core = PG.extract(img)["core"]
    assert not (core & (img.max(axis=2) <= 4)).any(), "polygon fill still copied as ink on Sang. 863 #182"
    img = source_crop("train/L-Lat.C-13.S-Pra.Saint_Omer__BM_716__Tome_7.H-08b02.Part-0.parquet#392")
    assert not (PG.fill_mask(img) & ~PG.pad_mask(img)).any(), "fill_mask masked real dark ink on Saint-Omer #392"
    assert (PG.extract(img)["core"] & (img.max(axis=2) <= 18)).sum() >= 5000, "Saint-Omer #392 lost its dark ink"
    print("OK fill_mask: Sang. 863 #182 fill removed from core; Saint-Omer 716 #392 dark ink untouched")


def main():
    """Run the fill_mask checks, the fixed layouts, then one generated layout of each kind."""
    check_fill_mask()
    check("saintomer_two_col.json", 11)
    check("maz915_glossed.json", 11)   # fixed fixture (labels, not fill); Mazarine is not a generated-page hand
    st = HS.stats()
    hands, notes = HS.eligible_hands(st), HS.note_hands(st)
    scans = json.load(open(ROOT / "synth" / "layouts" / "saintomer_two_col.json"))["texture_scans"]
    rng = random.Random(5)
    for kind in ML.KINDS:
        pool = [h for h in hands if kind != "glossed" or st[h]["main_lines"] * st[h]["usable_frac"] >= 250]
        hand = rng.choice(pool)
        lay = ML.build_layout(st[hand], rng.choice([n for n in notes if n != hand]), kind, rng, scans, f"test_{kind}")
        check(lay, 11)
    # glossed_real is not in ML.KINDS (batches never draw it), so it is checked separately and last,
    # which leaves the rng draws for the three kinds above unchanged
    gs = HS.gloss_stats(st)
    hand = rng.choice(HS.real_gloss_hands(st, gs))
    lay = ML.build_layout(st[hand], rng.choice([n for n in notes if n != hand]), ML.REAL_GLOSS, rng, scans,
                          "test_glossed_real", gloss=gs[hand])
    check_real_gloss(check(lay, 11))


if __name__ == "__main__":
    main()
