# run1 results (2026-12-01): base vs real-only vs real + synthetic, churro-3B

The plan was fixed in `train/PLAN.md` (plus Amendments 1–2) before any score. All three arms ran on
NVIDIA A100-SXM4-40GB with seed 0. Raw predictions and reports are in `train/runs/run1/`.

## Line test: 368 real lines, 2 books (TranscriboQuest 2025; not in CATMuS or CHURRO-DS)
Primary metric: micro trimmed letter CER (`eval/`). Lower is better.

| Arm | Trimmed letter CER | Untrimmed | Trimmed diplomatic | BnF lat. 11560 (228) | VadSlg 312 (140) |
|---|---|---|---|---|---|
| base | 0.613 | 0.775 | 0.720 | 0.997 | 0.364 |
| real (1,159 real lines) | **0.246** | 0.246 | 0.312 | **0.287** | **0.219** |
| synth (+ 40 synthetic pages) | 0.268 | 0.268 | 0.337 | 0.337 | 0.224 |

- synth − real = +0.022 (synth is worse). It is worse on BnF lat. 11560 (+0.050) and about equal on VadSlg (+0.005).
- Both trained arms are far better than base (−0.37 / −0.34).
- **Bootstrap caveat:** with 2 books, the whole-book bootstrap has only 2 clusters. The reported CIs and
  p = 0.0 are artefacts of resampling 2 units, NOT evidence of significance.
- **Base's error is dominated by hallucination on short crops.** 5 lines carry 39% of its edits on lat. 11560;
  one 7-letter line ("minute e") became English meeting minutes, 434 edits. Without those 5, base is 0.618 on that book.

## Layout check: 8 real pages (descriptive; most pages are not transcribed, so no page CER)
| | base | real | synth |
|---|---|---|---|
| Pages with margin text where the output has ≥1 MarginalNote (of 7) | 4 | **0** | 3 |
| Pages with one line repeated ≥10× (loops) | **4** | 1 | 1 |
| Pages hitting the 5,000-token cap | 6 | 6 | 6 |
| Lines read on a 101-line page (VadSlg) | 69 | 33 | 103 |

- **real-only training (single lines) degraded whole-page reading.** It read 0, 9 and 12 lines on pages that hold
  262, 212 and 171, and never produced a MarginalNote.
- **Adding synthetic pages kept page-level behaviour.** Line counts are closer to the truth on most pages,
  margin notes appear on 3 of 7 pages, and there are far fewer loops than base.
- One seed, 8 pages, no page-level ground truth for reading order: descriptive only.

## What this supports
- Fine-tuning on real lines helps line reading a lot (vs base). Adding synthetic pages cost about 2 points of
  line CER here, and it preserved page-level layout behaviour that real-line-only training destroyed.
- It does NOT support claims about unseen handwriting in general (2 books), about significance, or about reading order.

## Known flaws in the run1 synthetic training pages (found after the run, by the fix branch `fixes-1`)
These were in the `synth` arm's 40 pages and may partly explain its line-CER deficit. They are not corrected
in run1, which stays as it was run.
- 5 of 40 pages have a running head or page number box intersecting a text block (`b7_10000_two_col`,
  `b7_19000_one_col`, `b7_20000_one_col`, `b7_23000_glossed`, `b7_6001_one_col`). The page-quality gate did
  not check region overlap.
- About 29 margin-note lines on 11 pages come from St. Gallen 18/863, whose crops can copy black CATMuS
  polygon fill as ink (9% / 2% of lines): small black specks. Labels are exact.
- Possible missing abbreviation marks: `extract()`'s neighbour-fragment rule can remove a mark that touches
  the crop edge (one tilde seen on St. Gallen 863). The rate on the run1 pages is not yet measured.
