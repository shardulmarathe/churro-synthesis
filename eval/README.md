# CHURRO-Synthesis scorer (`eval/`)

Scores model transcriptions of medieval Latin lines and pages against human diplomatic labels, and
compares models with a paired whole-book bootstrap. The I/O is defined in `docs/CONTRACTS.md`
section 4; the metric is the one in PR #2 (`canonical_eval/`, commit 1936027), ported unchanged.

> **POLICY:** do NOT use this scorer to rescore the locked OCR-JIT Clm or CATMuS tests, or any
> number already reported, unless the lead approves a separately labelled side-by-side rescore.

CPU only. Stdlib plus numpy; `editdistance` is optional (pure-Python fallback, identical results).

## Inputs

- **Reference** (JSONL): `{"id", "ref", "book"}`. `ref` is the L2 diplomatic label; `book` is the
  shelfmark and the bootstrap cluster.
- **Prediction** (JSONL): `{"id", "pred", "native_xml"?, "gpu"?, "finish"?}`. `pred` is plain text,
  or CHURRO native XML when `native_xml` is true (the text is extracted before scoring). `gpu` is
  checked for single-SKU parity; `finish == "length"` is counted as a length cap.

Reference and prediction are joined by `id`. Any id present in one file and missing from the other
is an error (exit code 2), not a silent drop.

## Metric

- **Primary:** micro trimmed letter CER = sum of edit distances / sum of reference letters, over all
  items. Letters are `letters()`: `&`/`⁊` to `et`, declared gaps removed, NFD, combining marks
  dropped, medieval sign fold, lowercase, `v`→`u`, `j`→`i`, `[a-z]` only.
- **Trimming:** gentle loop trim on the prediction only (N=4 repeats, span 64 characters). A
  runaway loop is cut to one copy; a short legitimate repeat is left alone.
- **Secondary (reported per model):** untrimmed letter CER, trimmed and untrimmed diplomatic raw
  CER, trimmed and untrimmed skeleton CER.

## Comparison

Paired cluster bootstrap over `book`: resample whole books with replacement, B = 10000 by default,
seed recorded in the report (default `20261128`). Two-sided p = `min(1, 2*min(mean(d<=0), mean(d>=0)))`
(ties count on both sides). Holm step-down across the planned primary comparisons, which stops
computing CIs at the first non-rejection. Compared runs must share one GPU SKU; an override is
stamped into the report as `hardware_override`.

## Usage

Run from the repo root.

```bash
# Score one model: writes scored JSONL and prints a summary.
./.venv/bin/python -m eval.cli score \
  --refs eval/fixtures/refs.jsonl \
  --preds eval/fixtures/preds_b.jsonl \
  --output scratch/scored_b.jsonl

# Compare several models (all pairs by default; repeat --pair A:B to choose).
./.venv/bin/python -m eval.cli compare \
  --refs eval/fixtures/refs.jsonl \
  --preds a=eval/fixtures/preds_a.jsonl \
  --preds b=eval/fixtures/preds_b.jsonl \
  --bootstrap-b 10000 --seed 20261128 \
  --output scratch/report.json
```

Report keys: `metric`, `n_items`, `n_books`, `per_model`, `comparisons` (primary, Holm-adjusted),
`comparisons_secondary_trim_diplomatic_raw`, `B`, `seed`, `hardware_parity`, `hardware_override`,
`policy_notice`. Each comparison has `A`, `B`, `diff` (negative means A is better), `ci95`,
`p_two_sided`, `frac_tie`, `per_book`, and the Holm fields.

The fixtures (`eval/fixtures/`) are synthetic: three books (`BOOK-A/B/C`), nine items. `preds_b`
has one runaway loop (`B-002`, `finish: "length"`), which the trimmer cuts.

## Tests

```bash
./.venv/bin/python -I -m unittest discover -s eval/tests -v
```

`-I` removes the cwd from `sys.path`, so the test file inserts the repo root itself.

## Files

- `metrics.py`: letters, skeleton, diplomatic normalisation, gentle trimmer, per-item scoring.
- `xml_parser.py`: CHURRO native XML to plain text.
- `bootstrap.py`: book-cluster bootstrap, Holm, per-model summary, GPU parity.
- `cli.py`: `score` and `compare` subcommands; join by id.
- `tests/test_eval.py`: ported PR #2 tests plus known-answer, book-bootstrap, id-mismatch and trimmer tests.
- `fixtures/`: `refs.jsonl`, `preds_a.jsonl`, `preds_b.jsonl`.

## Sharp edges

- Few books means a coarse bootstrap; with 3 books the p-value takes only a handful of values.
  Report the book count with every p-value.
- Word boundaries are discarded by the letter metric, so spacing errors cost nothing on the primary metric.
  The secondary diplomatic raw CER does see spacing.
- Gap markers `[...n...]` are removed on both sides, not scored as characters.
- A prediction truncated inside `<Metadata>` in native XML scores as a full deletion, by design.
