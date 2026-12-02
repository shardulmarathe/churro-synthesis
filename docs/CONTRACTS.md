# Stage contracts (restart branch)

Each stage reads and writes files in the shapes below, and nothing else. A stage can be built and
tested on its own against these shapes. **Changing a shape is a lead decision**, recorded here in
the same commit as the code change.

```
data -> registry -> split -> synth (layout -> page -> QA gate -> pack) -> format -> train -> eval
```

## 1. Split: `split/split.json` (written by `split/make_split.py`)
- `role`: `{shelfmark: "train" | "dev" | "test" | "excluded" | "excluded_textdup"}`.
- `eval_lines`: `{shelfmark: [line_id, ...]}`, the sampled dev/test lines.
- `line_id` = `"<split folder>/<parquet file name>#<row index>"`, relative to `data/raw/catmus_medieval/`.
- The split is FROZEN once Shardul approves it. From then on, a freeze record holds its sha256, and the
  split is never redrawn after scores are seen.

## 2. Page record: `synth/out/.../<page>.json` (written by `synth/page.py`)
Top level: `page`, `seed`, `layout`, `main_codex`, `note_codex`, `size [W, H]`, `recto`, `regions`,
`region_order`, `links`, `lines`, `blemishes`, `ruling`, `variation`.
- `regions[id]` = `{role, box [x0,y0,x1,y1], n_lines}`. Roles: `main | gloss | note | running_head | page_number`.
- `region_order` = region ids in reading order (convention: running head, page number, main columns
  left to right, gloss left, gloss right, notes; see `glossed-layout-decisions` memory).
- `links[]` = `{type: "note_to_line", from: <note region id>, to_reading_index: int, to_region}`.
- `lines[]` = `{line_id, shelfmark, catmus_zone, text, char_span [c0,c1], label_rule, region, role,
  box, baseline_y, scale, crop_px [px0,px1], reading_index}`.
  - `text` == source CATMuS text `[c0:c1]`, byte for byte. It is the L2 diplomatic label; never edit it.
  - `reading_index` runs 0..n-1 in the order a reader reads the page.
- Also written next to each page: `<page>.png` (image), `<page>.xml` (PAGE 2019, from `synth/pagexml.py`,
  valid against `schema/pagecontent_2019-07-15.xsd`) and `<page>.layout.json` (the exact layout used).

## 3. Training example: `train/examples.jsonl` (written by `train/format.py`; not built yet)
One JSON object per line: `{id, image, target, source_pages, kind}`.
- `target` is CHURRO-3B's native output format for the page, with regions in `region_order`.
  The exact format is pending the researcher's report.
- Only pages that passed the QA gate. Ink only from `eligible_ink` train books.

## 4. Scoring (written by `eval/`)
**Reference file** (JSONL), one item per scored unit:
`{id, ref, book}`. `ref` is the L2 label; `book` is the shelfmark, which is the bootstrap cluster.

**Prediction file** (JSONL): `{id, pred, native_xml?: bool, gpu?, finish?}`.
- `pred` is plain text, or CHURRO native XML if `native_xml` is true. The scorer extracts the text.

**Metric (primary):** micro trimmed letter CER. Defined exactly as `canonical_eval/metrics.py` at
commit 1936027 (PR #2):
- `letters()`: `&` and `⁊` → `et`; declared gaps removed; NFD; combining marks dropped; the medieval
  sign fold (`ꝑ ꝓ ꝕ → p`, `ꝗ ꝙ → q`, `ſ → s` …); lowercase; `v → u`, `j → i`; `[a-z]` only.
- Gentle loop trim on the prediction only: N=4 repeats, span 64.
- Micro = Σ edits / Σ reference letters, over all items.

Secondary: untrimmed letter CER, trimmed and untrimmed diplomatic raw CER, skeleton CER.

**Comparison:** paired whole-book cluster bootstrap. `B = 10000`, seed recorded in the report.
- Two-sided p-value uses inclusive ties: `2 * min(mean(d <= 0), mean(d >= 0))`.
- Holm step-down across planned comparisons stops at the first non-rejection.
- Runs compared must share one GPU SKU, unless explicitly overridden (the override is stamped into the report).

**Report** (JSON): `{metric, n_items, n_books, per_model: {name: summary}, comparisons: [{A, B, diff, ci95,
p_two_sided, frac_tie, per_book, ...}], B, seed}`.

**Policy:** never used to rescore the locked OCR-JIT Clm or CATMuS tests, or any number already reported.
