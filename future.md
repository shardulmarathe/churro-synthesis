# This week (from Dec 2, 2026)

Three pieces of work, in this order. Each one ends in something we can look at or measure. Results so far are in
`docs/results/run2_summary.md`; the poster and deck are in `docs/poster/` and `docs/slides/`.

## 1. Ring-gloss layout (commentary surrounding the main text)

**Why:** our "glossed" pages put commentary in two side columns. Many real glossed books wrap the commentary around
the main text block: above, below and both sides. None of our 360 pages has that shape yet.

**Plan:**
- Add a `ring_glossed` kind to `synth/make_layout.py`: a central main block, gloss bands above and below, and gloss
  columns on both sides.
- Solve the band-width problem without breaking the label rules (lines are placed whole, never joined). The top and
  bottom bands are about 2.4x a main-text line wide. Options, in order of preference:
  1. a gloss hand from a second codex whose natural lines are long and small enough to span a band in one line
     (one codex per role still holds);
  2. bands filled with 2-3 short lines side by side;
  3. geometry measured from a real ring-glossed CATMuS page (candidates: Cod. Sang. 18, Sang. 863).
- Set the reading order for the new regions (top band, left, right, bottom band) before any training uses them.
- Prototype 2-3 pages, review them by eye, then run `tests/check_batch_labels.py` on them.

**Done when:** 2-3 ring pages look right to us and pass the label audit with 0 failures.

## 2. Fix page-level loops

**Why:** line reading is strong, but on the 8 full real test pages the model often repeats a line 10+ times or hits
the 5,000-token limit. This is the main open weakness at page level.

**Plan:**
- Score the 8 pages two ways: as emitted, and with lines re-ordered to the reference order. That separates
  reading-order errors from misreads (the error-budget idea from the Jingbao team's video).
- Try reading region by region: detect blocks (main, gloss, notes), crop each one, and read the crops in our
  reading order. Compare against whole-page reading on the same 8 pages.
- Keep the current loop counters in `train/score_run.py` (token cap hit, line repeated 10+ times, MarginalNote present)
  as the before/after measure.

**Done when:** we have the order-vs-misread split for all arms, and a region-by-region number to compare against
whole-page reading.

## 3. More pages, realism fixes, and a second seed

**Why:** run2 used 360 pages from 8 main hands and one training seed, so we can't yet say how much of the gain is
run-to-run noise.

**Plan:**
- Fix the two visible realism flaws first: the grey bands behind synthetic lines, and the paper tone being cooler and
  greyer than the source.
- Generate more pages on Modal CPUs (`synth/make_pages_modal.py`, about $1 per 320 pages). Add hands where the
  eligibility rules allow, and add ring pages once item 1 passes review.
- Re-run every label audit before training.
- Write the run3 plan in `train/PLAN.md` before any result: same four arms, same test sets, dev-chosen epoch, plus a
  second seed (seed 1) for `real` and `synth`.
- Score with `train/score_run.py`, same metric and bootstrap as run2.

**Budget:** GPU runs need a yes for each job. Spent so far: about $6 on the FRESH1 key and $19.5 on FRESH2, with a
$25 cap per key (see `train/COSTS.md`). A run3 with two seeds will not fit on FRESH2 alone.

**Done when:** run3 is scored, and the seed-0 vs seed-1 gap is reported next to the synth-vs-real difference.

## Housekeeping

- `synth/page.py` lines 22-24 still say "no cut is ever made", but margin notes are cut at verified spaces
  (143 of 1,000 note lines in run2). Fix the comment.
- Old `main` and every former branch are kept as `archive/*` tags (`git tag -l 'archive/*'`).
