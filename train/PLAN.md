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

## run2 (2026-12-01, ~23:45, written BEFORE any run2 result; replaces the 21:20 run2 draft, which never ran)
**Why:** run1 could not answer its question. The test had 2 books, each arm was trained once, the
synthetic pages had known flaws (fixed in merge 15cae61 + c922e52), and there was no synthetic-only arm.

**Arms** (all on A100-80GB, see the GPU GOTCHA in `train/train_eval_modal.py`; seed 0; same LoRA recipe):
| Arm | Training data |
|---|---|
| `base` | none; rerun on 80GB so every comparison has the same GPU SKU |
| `real` | the same 1,159 real lines as run1 (`train/sets/real_lines.jsonl`, unchanged) |
| `synthonly` | synthetic pages only: `train/sets/synth_pages_run2.jsonl` = `synth/out/batch2` (seeds 21-24, laptop) + `synth/out/batch3` (seeds 31-110, Modal CPU, same code and pinned libraries; one-page check matched the laptop: same labels and ids, mean pixel difference 4.5e-06) |
| `synth` | real lines + the same synthetic pages |

**Epochs (chosen on dev, never on test):** 3 epochs, cosine schedule over all 3. The adapter is scored after
each epoch on the CATMuS **dev** lines (10 dev books of `split/split.json`, 963 lines) with micro trimmed letter
CER. The lowest-dev-CER epoch (ties go to the earlier one) is the one evaluated on the test. Base is not trained.

**Test (all real, all arms):**
1. TranscriboQuest 2025 lines (368, 2 books) and its 8 layout pages, unchanged from run1.
2. NEW: the CATMuS test split, 16 books, 1,514 lines (`data/build_catmus_eval.py`: the frozen split's
   `eval_lines`, InterlinearLine removed by the same rule as Amendment 1; nothing else filtered). No model has
   been scored on these lines before this plan was written. None is a locked OCR-JIT book.

**Primary metric:** micro trimmed letter CER pooled over all 18 test books' lines (1,882), whole-book bootstrap
B = 10000, seed 20261201. Comparisons: `synth` vs `real`, `synthonly` vs `real`, `synthonly` vs `base`,
`real` vs `base`. Holm step-down over these four.

**Reported alongside (descriptive, not extra tests):**
- per test set: TranscriboQuest; CATMuS projects NOT in CHURRO-DS's source list (DEEDS, HTRogène: 618 lines);
  CATMuS projects that overlap CHURRO-DS (HTRomance, CREMMA: 896 lines), where base may have seen pages;
- per-epoch dev CER for every arm; run2 `real` vs run1 `real` on TranscriboQuest as a run-to-run noise
  estimate (different GPU SKU, so labelled as an upper bound on noise);
- 8 layout pages: outputs that hit the token limit, repeated-line loops, MarginalNote present on margin pages,
  lines read vs true count.

**What this can and cannot claim:**
- `synthonly` uses ink from 8 scribes and never sees a single-line crop; `real` uses 67 books' line crops. A
  `synthonly` loss on lines can come from too few scribes and the page/line format gap, not only from the pages
  being synthetic. Equal-size matching is not attempted: the arms differ in examples, text and updates, and each
  arm's counts are reported.
- One seed per arm.

### run2 Amendment A (2026-12-02, ~01:40, BEFORE any run2 test score was computed or looked at)
- Every arm's test generation crashed at item 840 of 1,890: the processor refuses images with a side under
  28 px, and one CATMuS test line is 101×22 px (BnF lat. 13388 #86, a page-number "8" crop; the only such
  image in any test or dev set). Fix: pad such images to 28 px with the crop's own median colour (paper only),
  identically for every arm. The item stays in the test.
- The finished part of each arm is kept. `--resume` reloads the arm's dev-chosen adapter from the Volume and
  generates only the missing test items. Batch boundaries are unchanged (840 = 368 + 8 + 29×16).
- Seen before this amendment: the dev CERs per epoch (that is their purpose) and the crash messages. No test
  prediction was scored.
