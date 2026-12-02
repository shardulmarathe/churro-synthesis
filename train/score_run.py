"""Score one run's arms (train/runs/<tag>/<arm>.preds.jsonl) the way train/PLAN.md says, in one command.

Line test: each arm's predictions are split by id into the line sets below and scored with eval/cli.py
`compare` (micro trimmed letter CER, whole-book bootstrap B=10000, seed 20261201, Holm over the
planned pairs). Sets, each written as refs/preds files under train/runs/<tag>/score/:
- all:            TranscriboQuest lines + CATMuS test lines (run2's primary, 18 books)
- tq:             TranscriboQuest lines only (2 books; run1's only test)
- catmus_clean:   CATMuS test projects not in CHURRO-DS's source list (DEEDS, HTRogène)
- catmus_overlap: CATMuS test projects that overlap CHURRO-DS (HTRomance, CREMMA)
Page check (descriptive, run1's definitions): per real page, lines and MarginalNote elements emitted,
the most-repeated line's count, and whether generation hit the token limit. Summary counts pages
that hit the limit, pages with a line repeated 10+ times (a loop), and margin pages with any MarginalNote.
Run: ./.venv/bin/python -I train/score_run.py --tag run2 --arms base,real,synth,synthonly
     --pairs synth:real,synthonly:real,synthonly:base,real:base
GOTCHA: eval/cli.py refuses arms generated on different GPU SKUs; run2's base resumed its last 1,050 test items
on an A100 80GB PCIe (the rest SXM4), so run2 is scored with --allow-hardware-mismatch, which each report records.
GOTCHA: a set is skipped for an arm whose predictions do not cover it (run1 has no CATMuS predictions),
because eval/cli.py refuses mismatched id sets rather than shrink the denominator.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TQ = ROOT / "data" / "raw" / "tq2025_test" / "refs.jsonl"
CATMUS = ROOT / "data" / "raw" / "catmus_eval" / "test" / "refs.jsonl"
PAGES = ROOT / "data" / "raw" / "tq2025_test" / "pages_one_per_book.jsonl"
CLEAN, OVERLAP = {"DEEDS", "HTRogène"}, {"HTRomance", "CREMMA"}


def load(p):
    """Read a JSONL file into a list of dicts."""
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def line_sets():
    """Return {set name: reference rows} for the four line sets in the module docstring."""
    tq, cm = load(TQ), load(CATMUS)
    return {"all": tq + cm, "tq": tq,
            "catmus_clean": [r for r in cm if r["project"] in CLEAN],
            "catmus_overlap": [r for r in cm if r["project"] in OVERLAP]}


def page_stats(pred):
    """Count emitted <Line> and <MarginalNote> elements and the most-repeated line in one page output."""
    lines = re.findall(r"<Line>(.*?)</Line>", pred, flags=re.S)
    notes = len(re.findall(r"<MarginalNote\b", pred))
    rep = max(Counter(l.strip() for l in lines if l.strip()).values(), default=0)
    return {"lines": len(lines), "marginal_notes": notes, "max_repeat": rep}


def pages_report(tag, arms):
    """Per-page and summary layout counts for every arm, using run1's report_layout.json definitions."""
    pages = {f"page/{p['page']}": p for p in load(PAGES)}
    preds = {a: {r["id"]: r for r in load(ROOT / "train" / "runs" / tag / f"{a}.preds.jsonl") if r["id"].startswith("page/")}
             for a in arms}
    out, summ = {}, {}
    for pid, p in pages.items():
        margin = sum(z["n_lines"] for z in p["zones"] if z["type"].startswith("MarginTextZone"))  # GOTCHA: subtypes like MarginTextZone:outer count (VadSlg 312)
        row = {"book": p["book"], "gt_lines": sum(z["n_lines"] for z in p["zones"]), "gt_margin_lines": margin}
        for a in arms:
            if pid in preds[a]:
                row[a] = {**page_stats(preds[a][pid]["pred"]), "finish": preds[a][pid]["finish"]}
        out[pid] = row
    for a in arms:
        rows = [r for r in out.values() if a in r]
        summ[a] = {"pages": len(rows),
                   "pages_hit_length": sum(r[a]["finish"] == "length" for r in rows),
                   "pages_with_a_line_repeated_10plus": sum(r[a]["max_repeat"] >= 10 for r in rows),
                   "pages_with_margin": sum(r["gt_margin_lines"] > 0 for r in rows),
                   "pages_with_margin_and_any_MarginalNote": sum(r["gt_margin_lines"] > 0 and r[a]["marginal_notes"] > 0 for r in rows)}
    return {"pages": out, "summary": summ}


def main():
    """CLI: write score/<set>.report.json per line set and score/layout.json for one run tag."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--allow-hardware-mismatch", action="store_true",
                    help="pass through to eval/cli.py (stamped in each report); run2's base resumed on a PCIe A100")
    a = ap.parse_args()
    arms = a.arms.split(",")
    run = ROOT / "train" / "runs" / a.tag
    sd = run / "score"
    sd.mkdir(parents=True, exist_ok=True)
    preds = {x: {r["id"]: r for r in load(run / f"{x}.preds.jsonl")} for x in arms}
    for name, refs in line_sets().items():
        ok = [x for x in arms if all(r["id"] in preds[x] for r in refs)]
        if len(ok) < 2:
            print(f"{name}: skipped (arms with full coverage: {ok})")
            continue
        (sd / f"{name}.refs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8")
        cmd = [sys.executable, "-m", "eval.cli", "compare", "--refs", str(sd / f"{name}.refs.jsonl"),
               "--bootstrap-b", "10000", "--seed", "20261201", "--output", str(sd / f"{name}.report.json")]
        for x in ok:
            pf = sd / f"{name}.{x}.preds.jsonl"
            pf.write_text("".join(json.dumps(preds[x][r["id"]], ensure_ascii=False) + "\n" for r in refs), encoding="utf-8")
            cmd += ["--preds", f"{x}={pf}"]
        if a.allow_hardware_mismatch:
            cmd.append("--allow-hardware-mismatch")
        for p in a.pairs.split(","):
            if all(m in ok for m in p.split(":")):
                cmd += ["--pair", p]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(f"{name}: {len(refs)} lines, {len({x['book'] for x in refs})} books, exit {r.returncode} {r.stderr[-300:]}")
        if r.returncode == 0:
            rep = json.loads((sd / f"{name}.report.json").read_text())
            print("   " + "  ".join(f"{m}={v['trim_letter_cer']:.4f}" if isinstance(v.get("trim_letter_cer"), float) else f"{m}={v}"
                                    for m, v in rep["per_model"].items()))
    lay = pages_report(a.tag, arms)
    (sd / "layout.json").write_text(json.dumps(lay, indent=1, ensure_ascii=False))
    print("layout:", json.dumps(lay["summary"]))


if __name__ == "__main__":
    main()
