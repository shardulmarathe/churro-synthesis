# First comparison: real-only vs real + synthetic (fixed 2026-12-01, before any result)

**Question:** starting from base `stanford-oval/churro-3B`, does adding real-ink synthetic pages to
real training lines improve reading of never-seen real medieval Latin manuscripts?

## Arms (one A100-40GB each, the same image and seed; `train/train_eval_modal.py`)
| Arm | Training data |
|---|---|
| `base` | none (base model, scored on the same GPU type as the trained arms) |
| `real` | `train/sets/real_lines.jsonl`: 1,279 real CATMuS MainZone lines, at most 20 per book, from the 67 books that are `train` in `split/split.json` AND `eligible_ink` (no dev/test book, no locked OCR-JIT test book) |
| `synth` | the same 1,279 real lines + `train/sets/synth_pages.jsonl` (the synthetic batch `synth/out/poster_batch`, seed 7) |

`synth` sees MORE examples than `real`. The question is whether *adding* synthetic pages helps, not
whether they beat an equal amount of real data.

**Recipe** (OVAL `train_lora.py`):
- LoRA r=32, alpha 64, dropout 0.05 on the language model's q/k/v/o/gate/up/down;
- AdamW lr 2e-4, cosine schedule, 5% warmup, grad accumulation 4, clip 1.0;
- loss on assistant tokens only, photometric/scale augmentation;
- ONE pass, seed 0.

Targets are churro HistoricalDocument XML (`train/format.py`).

## Test (real, never seen by our training data or by CHURRO-DS)
TranscriboQuest 2025 Medieval Latin (Zenodo 17062009, CC-BY-NC-SA 4.0), built by `data/build_tq_test.py`.
- **Line test:** 442 human-transcribed Latin lines from 3 books (Basel A VII 3: 22; VadSlg 312: 192; BnF lat. 11560: 228).
- **Layout check:** 9 real pages, one per allowed book, with SegmOnto zones.

Excluded: the Vatican books, Plut. 78.16 (already scored Nov 30), and Greek lines.

## Metrics
- **Primary:** micro trimmed letter CER on the 442 lines (`eval/`). Paired whole-book bootstrap,
  B = 10000, seed 20261201. With 3 books the confidence interval will be WIDE, and it is reported as is.
- **Secondary:**
  - untrimmed letter CER and trimmed diplomatic raw CER;
  - layout check per page: does the output contain `MarginalNote` where the real page has a
    MarginTextZone, and how many lines are read compared with the true count? This is descriptive,
    not a test statistic.
- Comparisons: `synth` vs `real` (primary), `real` vs `base`, `synth` vs `base`. Holm step-down over these three.

## What this can and cannot claim
- **Can:** whether, on these 3 books, adding the synthetic pages changed line CER relative to real-only.
- **Cannot:** anything general about "unseen handwriting" (3 books is far too few), or anything about
  reading order (the test has no reading-order ground truth).
- Some of these books were looked at in the earlier project (Basel trained, VadSlg 312 in old dev,
  BnF lat. 11560 in old eval). Nothing in this restart trained on them, but they are not "never looked at".
- One seed per arm, so no estimate of seed variance.

## Not allowed after results
Changing the arms, the data, the recipe, the test lines or the metric. The test is never redrawn after
scores are seen unless Shardul decides it.

## Amendment 1 (2026-12-01, ~18:55, BEFORE any score was computed)
Found by the GPU smoke test (4 eval items, predictions inspected, nothing scored):
- **Basel A VII 3 removed.** It is a Greek psalter with a Latin gloss written between the Greek lines.
  Every Latin line crop contains Greek text, which base churro read as Greek. The crops do not match
  their labels, and the book is outside the Latin-only scope.
- **Interlinear lines, `signe_de_renvoi` and `technical_sign` lines removed from all books.** Interlinear
  ALTO boxes overlap the main lines around them, and the signs are single glyphs, not text lines.
- **The line test is now 368 lines from 2 books:** VadSlg 312 = 140 (main + marginal gloss), BnF lat. 11560 = 228.
  The layout check is now 8 pages (one per remaining book).
- **Consequence:** a whole-book bootstrap over 2 books cannot give a meaningful CI. The comparison is
  reported as descriptive (per book, plus pooled micro CER). The bootstrap output is shown, labelled as
  having 2 clusters. Nothing else in the plan changed.
- Also changed (not a design change): eval generates line items 16 at a time, because one at a time
  took ~20 s per line.

## Amendment 2 (2026-12-01, ~19:10, BEFORE training)
- **Real training lines filtered with `page.extra_writing`,** the same rule synthetic pages use. 120 of
  1,279 sampled CATMuS lines had writing outside their label (neighbour-line fragments, interlinear
  words). The `real` set is now **1,159 lines from 67 books**, and both arms use exactly this set.
- **Synthetic set:** `synth/out/poster_batch` (seed 7): 40 pages from 11 hands (22 one-column,
  11 two-column, 7 glossed). The page-quality gate rejected and redrew 11 under-filled pages.
- **Real test crops were checked by eye (20 random):** each shows its labelled line, and many also show
  clipped fragments of neighbouring lines, as tight ALTO crops do. The test is NOT filtered. Editing
  real ground truth after looking at it is not allowed.

## run2 (2026-12-01, ~21:20, written BEFORE run2 results)
**Why:** run1's synthetic pages had known generator flaws, listed in `docs/results/run1_summary.md`:
region overlaps, polygon-fill specks, and dropped abbreviation marks. Those are fixed on `restart`
(merge 15cae61), plus interlinear lines are now kept out of text columns.
- **`synth2`:** the same 1,159 real lines + 40 NEW synthetic pages from the fixed generator
  (`synth/out/batch2`, seeds 21–24, 10 pages each, 8 main hands).
- **`real` rerun:** identical data, recipe, seed and GPU SKU to run1's `real`. Its difference from run1's `real`
  estimates run-to-run noise (GPU nondeterminism), which run1 could not measure.
- **`base`:** not rerun (no training, greedy decoding); run1's base stands.
- Same test (368 lines / 2 books + 8 layout pages), metric and reporting rules as run1, including the 2-book
  bootstrap caveat. The primary read is `synth2` vs both `real` runs, judged against the real-vs-real gap.
