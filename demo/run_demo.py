"""Five-minute demo: build a synthetic page from real ink, audit its labels, reproduce the paper's results.

Runs from a fresh clone on a laptop CPU: no GPU, no Modal, no 6 GB CATMuS download. Three steps:
1. PAGE: synth/make_layout.py + synth/page.py build one page from the bundled sample of real
   scribal ink (demo/sample/, two CATMuS train books) and write demo/out/pages/<name>.png, its answer key
   (.json), PAGE XML (.xml) and the exact layout used (.layout.json).
2. AUDIT: tests/check_batch_labels.py re-checks that page against the source rows (labels
   byte-identical, train-only ink, no line twice, no overlapping regions).
3. RESULTS: eval/ re-scores the committed run2 model outputs (train/runs/run2/score/) with the
   book-level bootstrap and prints the paper's main numbers (Table 2 overall, Table 3), checking
   each against the committed score report.

GOTCHA: the demo page has no scan "dirt" texture. The full pipeline borrows it from Saint-Omer
IIIF scans whose licence is not recorded, so they are not redistributed; everything else about
the page (ink transfer, parchment, ruling, layout, labels) is the same code as the paper's pages.
Run: ./.venv/bin/python -I demo/run_demo.py [--kind two_col|one_col] [--seed N] [--skip-page]
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "synth"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "docs" / "report"))
sys.path.insert(0, str(ROOT))
import page as PG  # noqa: E402
import make_layout as ML  # noqa: E402
import make_pages as MP  # noqa: E402
import check_batch_labels as CB  # noqa: E402

SAMPLE = ROOT / "demo" / "sample"
OUT = ROOT / "demo" / "out"
PAGES = OUT / "pages"  # page records only: the audit reads every .json under it
SCORE = ROOT / "train" / "runs" / "run2" / "score"
MAIN_HAND = "Paris, BnF, lat. 17226"
NOTE_HAND = "St. Gallen, Stiftsbibliothek, Cod. Sang. 863"
ARMS = {"base": "Base CHURRO-3B", "real": "Real", "synth": "Real + Synthetic", "synthonly": "Synthetic Only"}
PAIRS = ["synth:real", "synthonly:real", "synthonly:base", "real:base"]  # the paper's four planned comparisons


def make_page(kind: str, seed: int) -> Path:
    """Build, quality-gate and save one page from the bundled sample; return its answer-key path.

    Same calls as synth/make_pages.py (plan -> page.build -> qa_failures -> finish_page ->
    save_page), with page.RAW pointed at demo/sample so only the bundled lines are used. The
    train-only gate in page.load_codex still applies.
    """
    PG.RAW = SAMPLE
    stats = json.load(open(SAMPLE / "hand_stats.json"))
    for attempt in range(MP.MAX_ATTEMPTS):
        rng = random.Random(seed * 100003 + attempt)
        name = f"demo_{kind}_s{seed}"
        lay = ML.build_layout(stats[MAIN_HAND], NOTE_HAND, kind, rng, [], name)
        img, rec = PG.build(lay, rng.randrange(1 << 30))
        bad = MP.qa_failures(lay, rec)
        if not bad:
            break
        print(f"  attempt {attempt + 1} rejected by the page-quality gate: {bad}")
    else:
        sys.exit("no page passed the quality gate; try another --seed")
    img, rec = PG.finish_page(img, rec, seed)
    rec["page"] = name
    PG.save_page(img, rec, PAGES, name)
    (PAGES / f"{name}.layout.json").write_text(json.dumps(lay, indent=1, ensure_ascii=False))
    roles = {}
    for l in rec["lines"]:
        roles[l["role"]] = roles.get(l["role"], 0) + 1
    print(f"  wrote demo/out/pages/{name}.png  ({img.shape[1]}x{img.shape[0]} px)")
    print(f"  answer key: {len(rec['lines'])} lines {roles}; reading order: {' -> '.join(rec['region_order'])}")
    print(f"  first line: {rec['lines'][0]['text']!r}  (exact CATMuS label of {rec['lines'][0]['line_id'].split('/')[-1]})")
    return PAGES / f"{name}.json"


def audit() -> int:
    """Run the batch label audit on demo/out/pages against the bundled source rows; return its exit code."""
    CB.RAW = SAMPLE
    argv, sys.argv = sys.argv, ["check_batch_labels.py", str(PAGES)]
    try:
        CB.main()
    except SystemExit as e:
        return int(e.code or 0)
    finally:
        sys.argv = argv
    return 0


def results() -> bool:
    """Re-score the committed run2 outputs and print Table 2 (overall) and Table 3; True if all match.

    GOTCHA: --allow-hardware-mismatch is needed because part of Base's evaluation ran on an A100
    PCIe instead of SXM4 (paper, Evaluation Protocol); the committed report was scored the same way.
    """
    out = OUT / "results_check.json"
    ref = json.load(open(SCORE / "all.report.json"))
    # same bootstrap seed and B as the committed report, so the CIs reproduce exactly
    cmd = [sys.executable, "-m", "eval.cli", "compare", "--refs", str(SCORE / "all.refs.jsonl"), "--output", str(out),
           "--allow-hardware-mismatch", "--seed", str(ref["seed"]), "--bootstrap-b", str(ref["B"])] \
        + [x for a in ARMS for x in ("--preds", f"{a}={SCORE / f'all.{a}.preds.jsonl'}")] \
        + [x for p in PAIRS for x in ("--pair", p)]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    new = json.load(open(out))
    ok = True
    print(f"  {'model':18} {'letter CER':>10} {'diplomatic CER':>15}")
    for a, label in ARMS.items():
        m, r = new["per_model"][a], ref["per_model"][a]
        same = m["trim_letter_cer"] == r["trim_letter_cer"] and m["trim_diplomatic_raw_cer"] == r["trim_diplomatic_raw_cer"]
        ok &= same
        print(f"  {label:18} {100 * m['trim_letter_cer']:9.1f}% {100 * m['trim_diplomatic_raw_cer']:14.1f}%  {'matches report' if same else 'DIFFERS'}")
    c = next(x for x in new["comparisons"] if (x.get("A"), x["B"]) == ("synth", "real"))
    cr = next(x for x in ref["comparisons"] if (x.get("A"), x["B"]) == ("synth", "real"))
    ok &= c["ci95"] == cr["ci95"] and c["diff"] == cr["diff"]
    lo, hi = c["ci95"]
    print(f"  Real + Synthetic vs Real: {100 * c['diff']:+.2f} points, 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}], "
          f"better on {c['n_books_a_better']} of {c['n_books']} books")
    import error_breakdown  # noqa: E402  docs/report/error_breakdown.py (Table 3)
    print("  letter CER by error type (wrong / extra / missing / total, points):")
    error_breakdown.main()
    return ok


def main() -> None:
    """CLI entry: run the three steps in order and exit non-zero if any check fails."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", default="two_col", choices=["two_col", "one_col"])
    ap.add_argument("--seed", type=int, default=2)  # seed 2 draws a layout with margin notes
    ap.add_argument("--skip-page", action="store_true", help="only reproduce the results (about 30 s)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    code = 0
    if not a.skip_page:
        t = time.time()
        print(f"[1/3] Building a {a.kind} page from real ink of {MAIN_HAND} (notes: {NOTE_HAND}) ...")
        make_page(a.kind, a.seed)
        print(f"  done in {time.time() - t:.0f} s")
        print("[2/3] Auditing the page's labels against the source CATMuS rows ...")
        code |= audit()
    print("[3/3] Reproducing the paper's results from the committed model outputs ...")
    code |= 0 if results() else 1
    print("All checks passed." if code == 0 else "Some checks FAILED (see above).")
    sys.exit(code)


if __name__ == "__main__":
    main()
