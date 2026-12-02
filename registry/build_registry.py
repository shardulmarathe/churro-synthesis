"""Build the book registry: one row per codex (shelfmark) in the downloaded Latin CATMuS files.

The registry is the single gate for the restart. The book-level split is drawn from it, and the
ink bank may only read books it marks as train. It reads only the metadata columns, never the
images, from data/raw/catmus_medieval/*/*.parquet (written by data/fetch_catmus.py). It
cross-checks five lists in registry/inputs/ (locked OCR-JIT test, old fresh-test manuscripts,
known aliases, manual hard-exclusion flags, manual no-test flags, each with written evidence) and
writes registry/books.csv, including eligible_ink, the gate synth/page.py enforces.

GOTCHA: eligibility is decided here, not in the split script. If a rule changes (scope, a newly
found alias), change it here and rebuild. Patching books.csv by hand would let the split and
the ink bank disagree about which books are train.
"""

import collections
import csv
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "catmus_medieval"
INPUTS = ROOT / "registry" / "inputs"
OUT = ROOT / "registry" / "books.csv"

META_COLS = ["text", "language", "century", "region", "script_type", "shelfmark",
             "genre", "project", "line_type", "gen_split"]
MAX_CENTURY = 15  # scope (memory: scope-medieval-latin-only): written before c. 1500, i.e. 15th c. or earlier
HAND_RE = re.compile(r"\.H-([0-9a-f]+)\.Part-\d+\.parquet$")


def norm_key(shelfmark):
    """Fold a shelfmark to a comparison key (lowercase alphanumerics only).

    Used only to detect two spellings of one codex. It is never used as the book id, because a
    loose key could merge two genuinely different manuscripts.
    """
    return re.sub(r"[^0-9a-z]", "", shelfmark.lower())


def read_list(path):
    """Read a snapshot list from registry/inputs, skipping '#' comment lines."""
    return [l.rstrip("\n") for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]


def scan_catmus():
    """Aggregate per-shelfmark statistics over every downloaded Latin CATMuS file.

    Returns {shelfmark: stats}. Non-Latin rows inside L-Lat files are counted and excluded,
    so the line counts used by the split are Latin rows only.
    """
    books = collections.defaultdict(lambda: {
        "lines": 0, "non_latin_rows": 0, "chars": 0, "centuries": collections.Counter(),
        "scripts": collections.Counter(), "regions": collections.Counter(),
        "line_types": collections.Counter(), "projects": collections.Counter(),
        "genres": collections.Counter(), "gen_split": collections.Counter(),
        "folders": collections.Counter(), "hands": set(), "files": 0})
    files = sorted(RAW.glob("*/*.parquet"))
    if not files:
        sys.exit(f"no parquet files under {RAW}; run data/fetch_catmus.py first")
    for f in files:
        t = pq.read_table(f, columns=META_COLS).to_pylist()
        hand = HAND_RE.search(f.name)
        seen = set()
        for r in t:
            b = books[r["shelfmark"]]
            seen.add(r["shelfmark"])
            if r["language"] != "Latin":
                b["non_latin_rows"] += 1
                continue
            b["lines"] += 1
            b["chars"] += len(r["text"] or "")
            b["centuries"][r["century"]] += 1
            b["scripts"][r["script_type"]] += 1
            b["regions"][r["region"]] += 1
            b["line_types"][r["line_type"]] += 1
            b["projects"][r["project"]] += 1
            b["genres"][r["genre"]] += 1
            b["gen_split"][r["gen_split"]] += 1
            b["folders"][f.parent.name] += 1
        for s in seen:
            books[s]["files"] += 1
            if hand:
                books[s]["hands"].add(hand.group(1))
    return books


def exclusion_reasons(shelfmark, b, locked, fresh, alias_keys, manual, no_test_manual):
    """Return (reasons this book can never be used, reasons it can never be a test book).

    Hard exclusions follow the decided scope and the user's rules: Latin only, handwritten only
    (CATMuS script_type "Print" marks incunabula such as Paris, Mazarine, Inc. 59), before c. 1500,
    no Clm 3501 (model-read labels), no Vatican. Test-only exclusions cover books that have already
    been scored (locked OCR-JIT CATMuS test, Nov 30 fresh set) and Rescribe-project books, which
    caused the Clm 6375 alias leak and stay out of test until the near-duplicate check clears them.
    """
    hard, no_test = [], []
    if b["lines"] == 0:
        hard.append("no_latin_rows")
    if b["scripts"].get("Print"):
        hard.append("printed")
    if b["centuries"] and max(b["centuries"]) > MAX_CENTURY:
        hard.append(f"century_gt_{MAX_CENTURY}")
    if "clm3501" in norm_key(shelfmark):
        hard.append("clm3501_model_labels")
    if "vatican" in shelfmark.lower() or "vaticana" in shelfmark.lower():
        hard.append("vatican")
    if shelfmark in manual:
        hard.append(manual[shelfmark])  # registry/inputs/manual_flags.tsv, each with written evidence
    if shelfmark in locked:
        no_test.append("locked_ocrjit_catmus_test")
    if shelfmark in fresh:
        no_test.append("scored_in_nov30_fresh")
    if norm_key(shelfmark) in alias_keys:
        no_test.append("known_alias")
    if any("rescribe" in (p or "").lower() for p in b["projects"]):
        no_test.append("rescribe_project")
    if shelfmark in no_test_manual:
        no_test.append(no_test_manual[shelfmark])  # registry/inputs/no_test_flags.tsv, decided by Shardul
    return hard, no_test


def top(counter, n=4):
    """Render the n most common values of a Counter as 'value:count|value:count' for the CSV."""
    return "|".join(f"{k}:{v}" for k, v in counter.most_common(n))


def main():
    """Scan CATMuS, apply the eligibility rules, write books.csv and print a summary."""
    locked = set(read_list(INPUTS / "locked_ocrjit_catmus_test.txt"))
    fresh = {l.split("\t")[1] for l in read_list(INPUTS / "old_fresh_scored.tsv")}
    alias_keys = {norm_key(l.split("\t")[0]) for l in read_list(INPUTS / "aliases.tsv")}
    manual = {l.split("\t")[0]: l.split("\t")[1] for l in read_list(INPUTS / "manual_flags.tsv")}
    no_test_manual = {l.split("\t")[0]: l.split("\t")[1] for l in read_list(INPUTS / "no_test_flags.tsv")}
    books = scan_catmus()

    collisions = collections.defaultdict(list)
    for s in books:
        collisions[norm_key(s)].append(s)
    collisions = {k: v for k, v in collisions.items() if len(v) > 1}

    rows = []
    for s, b in sorted(books.items()):
        hard, no_test = exclusion_reasons(s, b, locked, fresh, alias_keys, manual, no_test_manual)
        rows.append({
            "shelfmark": s, "norm_key": norm_key(s), "lines": b["lines"], "chars": b["chars"],
            "non_latin_rows": b["non_latin_rows"], "files": b["files"], "hands": len(b["hands"]),
            "century_min": min(b["centuries"]) if b["centuries"] else "",
            "century_max": max(b["centuries"]) if b["centuries"] else "",
            "scripts": top(b["scripts"]), "regions": top(b["regions"], 6),
            "line_types": top(b["line_types"]), "projects": top(b["projects"]),
            "genres": top(b["genres"]), "catmus_folder": top(b["folders"]),
            "catmus_gen_split": top(b["gen_split"]),
            "hard_exclude": "|".join(hard), "no_test": "|".join(no_test),
            "eligible_train": int(not hard), "eligible_test": int(not hard and not no_test),
            # ink = may supply lines to synthetic pages. Never a locked OCR-JIT test book (Shardul,
            # 2026-12-01): its hand on our pages would contaminate that locked test for good.
            "eligible_ink": int(not hard and s not in locked),
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    el_tr = [r for r in rows if r["eligible_train"]]
    el_te = [r for r in rows if r["eligible_test"]]
    print(json.dumps({
        "books": len(rows), "latin_lines": sum(r["lines"] for r in rows),
        "eligible_train_books": len(el_tr), "eligible_train_lines": sum(r["lines"] for r in el_tr),
        "eligible_test_books": len(el_te), "eligible_test_lines": sum(r["lines"] for r in el_te),
        "hard_exclusions": collections.Counter(x for r in rows for x in r["hard_exclude"].split("|") if x),
        "no_test_flags": collections.Counter(x for r in rows for x in r["no_test"].split("|") if x),
        "locked_not_found": sorted(locked - set(books)),
        "fresh_catmus_not_found": sorted(m for m in fresh if m not in books and "," in m),
        "shelfmark_spelling_collisions": collisions,
    }, indent=1, default=dict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
