"""Compare a generated page against real lines of its own codex on the blind-test realism numbers.

The quick numeric check run after every generator change and before any blind round. It cuts
one-line strips from the page (synth/out/<page>.png + .json) at real-strip size, takes real strips
of the same codex that are not on the page (synth/blind_test.real_lines), sends both through the
same JPEG encode, and prints synth/realism.py's numbers side by side with the ratio.

GOTCHA: a ratio near 1.00 is evidence, not a pass. 20 strips per side is noisy, the pinhole
count especially, because it is a handful of events. Treat a ratio outside 0.85–1.15 as "look
at this cue", not as a gate.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_test as bt  # noqa: E402
import realism as R  # noqa: E402


def jpeg(img):
    """Round-trip through JPEG q92, the same encoding blind_test applies, so formats match."""
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], cv2.IMREAD_COLOR)


def main():
    """Print real vs page numbers for one page (--page = synth/out stem) over --n strip pairs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(__file__).resolve().parent / "out"
    rec = json.load(open(out / f"{a.page}.json"))
    page = cv2.imread(str(out / f"{a.page}.png"))
    rng = random.Random(a.seed)
    reals = bt.real_lines(rec["main_codex"], {l["text"] for l in rec["lines"]}, rng, a.n)
    syn = []
    for real, line in zip(reals, rng.sample(rec["lines"], min(len(reals), len(rec["lines"])))):
        s = bt.synth_strip(page, line["box"], real.shape[0])
        w = min(real.shape[1], s.shape[1], 1100)
        syn.append(jpeg(s[:, :w]))
    reals = [jpeg(r[:, :1100]) for r in reals]
    ra, sa = R.mean_stats(reals), R.mean_stats(syn)
    paper = lambda ims: float(np.mean([g[g > 120].mean() for g in (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in ims)]))
    ra["paper_level"], sa["paper_level"] = paper(reals), paper(syn)
    print(f"{a.page}: {len(syn)} strips per side, codex {rec['main_codex']}")
    print(f"{'':16s}{'real':>8s}{'page':>8s}{'page/real':>11s}")
    for k in ra:
        flag = "" if 0.85 <= sa[k] / ra[k] <= 1.15 else "  <- look"
        print(f"{k:16s}{ra[k]:8.2f}{sa[k]:8.2f}{sa[k] / ra[k]:11.2f}{flag}")


if __name__ == "__main__":
    main()
