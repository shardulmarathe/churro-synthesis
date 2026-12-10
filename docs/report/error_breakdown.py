"""Split each model's letter CER into wrong, extra and missing letters (report Table 4).

The primary metric (eval/metrics.py) gives one edit distance per line; this script re-aligns the
same normalised strings so the report can say *where* the errors are. It reuses score_prediction()
for XML parsing, loop trimming and letter normalisation, so its totals equal the score reports'
trim_letter_d exactly (checked below). Reads train/runs/run2/score/all.{refs,<arm>.preds}.jsonl.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.metrics import letters, score_prediction  # noqa: E402

SCORE = ROOT / "train/runs/run2/score"


def ops(pred: str, ref: str) -> tuple[int, int, int]:
    """Count (substitutions, insertions, deletions) on one minimum-cost alignment of pred to ref.

    Insertions are letters the model wrote that the reference lacks ("extra"); deletions are
    reference letters it skipped ("missing"). GOTCHA: when several alignments tie, the split
    between categories depends on the tie-break order below, but the total always equals the
    Levenshtein distance the scorer reports.
    """
    n, m = len(pred), len(ref)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (pred[i - 1] != ref[j - 1]))
    s = ins = dele = 0
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (pred[i - 1] != ref[j - 1]):
            s += pred[i - 1] != ref[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ins += 1
            i -= 1
        else:
            dele += 1
            j -= 1
    return s, ins, dele


def main() -> None:
    """Print one row per arm (percentage points of letter CER) and assert totals match the report."""
    refs = {r["id"]: r["ref"] for r in map(json.loads, open(SCORE / "all.refs.jsonl"))}
    report = json.load(open(SCORE / "all.report.json"))["per_model"]
    for arm in ("base", "real", "synth", "synthonly"):
        tot = [0, 0, 0]
        n = 0
        for p in map(json.loads, open(SCORE / f"all.{arm}.preds.jsonl")):
            rec = score_prediction(p["pred"], refs[p["id"]], is_native_xml=True)
            for k, v in enumerate(ops(letters(rec["pred_trim"]), letters(rec["ref"]))):
                tot[k] += v
            n += rec["trim_letter_n"]
        assert sum(tot) == report[arm]["trim_letter_d"], (arm, sum(tot), report[arm]["trim_letter_d"])
        print(arm, " ".join(f"{100 * v / n:.2f}" for v in tot), f"total {100 * sum(tot) / n:.2f}")


if __name__ == "__main__":
    main()
