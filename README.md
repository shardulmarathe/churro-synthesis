# CHURRO-Synthesis: real-ink synthetic pages for historical OCR

Shardul Marathe, Bruno de Moraes Dumont (CS 224V, Stanford).

**Question:** can synthetic manuscript pages, built entirely from **real scribal ink**, improve
[`stanford-oval/churro-3B`](https://huggingface.co/stanford-oval/churro-3B) on medieval Latin diplomatic (L2)
transcription?

**Answer (run2, 2026-12-02):** yes. On 1,882 real test lines from 18 manuscripts, LoRA fine-tuning on real lines plus
our 360 synthetic pages reaches **11.8%** letter CER, against 12.3% for real lines alone and 21.1% for base CHURRO
(-0.55 points, 95% CI [-0.90, -0.29], Holm p<0.001, better on 16 of 18 books). On real full pages, the model trained
with synthetic pages keeps its layout output (margin notes) and reads the two fully transcribed test pages in
near-perfect reading order (pairwise order accuracy 0.99+).

- **Paper:** submitted separately (CS 224V final report); every number in it comes from the score reports in this repo.
- **Data and image credits:** [`DATA_NOTICE.md`](DATA_NOTICE.md)
- **Results write-up:** [`docs/results/run2_summary.md`](docs/results/run2_summary.md) · **Next steps:** [`future.md`](future.md)

## Demo in 5 minutes (laptop CPU, no GPU, no big download)

```bash
git clone https://github.com/shardulmarathe/churro-synthesis.git && cd churro-synthesis
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python numpy==2.5.5 scipy==1.18.1 pyarrow==26.0.1 opencv-python-headless==5.1.0.95
./.venv/bin/python -I demo/run_demo.py
```

This runs the project end to end on a bundled sample of real scribal ink (`demo/sample/`, 240 CATMuS lines from
two training manuscripts, CC-BY 4.0) in about 30 seconds:

1. **Builds a synthetic page** from the real ink of BnF lat. 17226 (main text) and Cod. Sang. 863 (margin notes),
   with the same generator as the paper's 360 pages. It writes `demo/out/pages/demo_two_col_s2.png` (open this to
   see the page), its answer key `.json` (every line's exact label, box, role and reading index), PAGE XML `.xml`
   and the exact layout `.layout.json`.
2. **Audits the page's labels** against the source CATMuS rows (byte-identical labels, train-only ink, no line
   placed twice, no overlapping regions). Expected: `1 pages, 40 lines, 0 failures`.
3. **Reproduces the paper's main results** by re-scoring the committed model outputs in `train/runs/run2/score/`
   with the book-level bootstrap, and checks every number against the committed score report:

```
  model              letter CER  diplomatic CER
  Base CHURRO-3B          21.1%           29.6%  matches report
  Real                    12.3%           17.3%  matches report
  Real + Synthetic        11.8%           16.9%  matches report
  Synthetic Only          18.0%           23.0%  matches report
  Real + Synthetic vs Real: -0.55 points, 95% CI [-0.90, -0.29], better on 16 of 18 books
All checks passed.
```

Options: `--kind one_col` for a single-column page, `--seed N` for a different page, `--skip-page` for results only.
The demo page has no scan-dirt texture: the full pipeline borrows it from Saint-Omer library scans, which are not
redistributed here. Training and evaluating models (step 7 below) needs a GPU.

## How the pipeline works

```
CATMuS Medieval ──► registry ──► book-level split ──► hand bank ──► layout ──► ink transfer ──► audit ──► training sets ──► LoRA train + eval (Modal GPU) ──► scoring
 (real lines +       124 Latin     85 train /          8 main       1-col,      real ink on       label     real lines +       4 arms, epoch chosen           bootstrap CI,
  L2 labels)         codices       10 dev / 16 test    hands        2-col,      new parchment     check     synthetic pages    on dev, test on 18 books       Holm
                                                                    glossed
```

1. **Data.** CATMuS Medieval gives real line images with expert L2 transcriptions (abbreviations kept as written).
   TranscriboQuest 2025 (Zenodo 17062009) is a second, separate test collection.
2. **Registry and split.** `registry/build_registry.py` makes one row per codex (124 Latin codices) and decides which
   books may be train, dev, test or ink. `split/make_split.py` splits by book, never by line (frozen 2026-12-01,
   `split/FROZEN.json`), and checks dev/test lines for near-duplicates in train. Only train books ever supply ink.
3. **Hand bank.** `synth/hands.py` measures every train codex (x-height, line widths, paper colour, blank parchment)
   and keeps hands that are colour scans with at least 150 usable lines, legible size and consistent widths. Eight
   main hands pass.
4. **Layout.** `synth/make_layout.py` sizes one-column, two-column and glossed layouts from the hand's own lines.
   Pages can carry a running head, a page number and margin notes from a second, different codex.
5. **Page building.** `synth/page.py` draws lines at random from one codex's pool and places them whole (uniformly
   scaled, never squeezed, warped or joined); margin notes may be cut only at verified spaces. Ink moves onto new
   parchment as a ratio to its source paper, with the codex's measured ink shadow, its own grain, and faint ruling.
   Crops showing writing outside their label are rejected.
6. **Answer key.** Every page writes the image, a per-line JSON answer key (exact label, source line id, box, region,
   role, reading order), PAGE XML (`synth/pagexml.py`) and the layout used. `train/format.py` turns it into CHURRO's
   XML target.
7. **Audit.** `tests/check_batch_labels.py` re-checks every page against the source rows: labels byte-identical,
   train-only sources, no line twice on a page, no interlinear lines as text, no overlapping regions.
8. **Training and evaluation.** `train/train_eval_modal.py` trains LoRA arms on Modal A100-80GB GPUs (rank 32,
   alpha 64, AdamW 2e-4, cosine, up to 3 epochs), picks each arm's epoch on 10 dev books, and generates test
   predictions. Arms: `base`, `real` (1,159 real lines), `synth` (real + 360 pages), `synthonly` (360 pages).
9. **Scoring.** `train/score_run.py` runs `eval/` (micro trimmed letter CER, whole-book bootstrap B=10,000, Holm over
   the planned pairs) on every test set, plus page-level layout counts, and writes the score reports every reported number comes from.

## Repository layout

| Path | What it holds |
|---|---|
| `data/` | `fetch_catmus.py` (pinned CATMuS download), `build_tq_test.py`, `build_catmus_eval.py` (test/dev line sets) |
| `registry/` | codex registry builder, its input lists (locked tests, aliases, exclusions), `books.csv` |
| `split/` | split builder, `split.json`, `FROZEN.json` |
| `synth/` | page generator: `hands.py`, `make_layout.py`, `page.py`, `pagexml.py`, `make_pages.py` (laptop batch), `make_pages_modal.py` (Modal CPU batch), realism measurements, `legacy/` (old v6 reference, not run) |
| `train/` | `build_train_sets.py`, `format.py`, `train_eval_modal.py`, `score_run.py`, `modal_keys.py`, `PLAN.md` (pre-registered plans and amendments), `COSTS.md`, `sets/` (training manifests), `runs/` (predictions, logs, score reports) |
| `eval/` | the scorer (`cli.py score` / `compare`, `metrics.py`); see `eval/README.md` |
| `tests/` | `test_page_labels.py` (label contract on fresh pages), `check_batch_labels.py` (audit of generated batches) |
| `demo/` | `run_demo.py` (the 5-minute demo above), `sample/` (bundled CATMuS lines + `NOTICE.md`), `make_sample.py` (rebuilds the sample from the full download) |
| `docs/` | `report/` (`error_breakdown.py`, `reading_order.py`, `make_examples.py`: the analyses behind the paper's error breakdown, reading-order table and example figure), `results/` (write-ups), `CONTRACTS.md` (file formats) |

Not in git (see `.gitignore`): `data/raw/` (downloads and derived crops, about 7 GB), `synth/out/` (generated pages),
`.env` (Modal keys), model adapters.

## Running it yourself

**Requirements:** Python 3.13, about 10 GB of disk, and a [Modal](https://modal.com) account for step 7 (GPU).
Everything else runs on a laptop CPU.

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python numpy==2.5.5 scipy==1.18.1 pyarrow==26.0.1 opencv-python-headless==5.1.0.95 modal==1.7.0
```

Use `./.venv/bin/python -I` for every command, from the repo root.

**1. Data**
```bash
./.venv/bin/python -I data/fetch_catmus.py          # Latin part of CATMuS/medieval at a pinned revision, sha256-checked (~6.3 GB)
```
TranscriboQuest 2025: download `TQ2025.zip` from Zenodo record 17062009 into `data/raw/transcriboquest2025/` and
unzip it to `data/raw/transcriboquest2025/unz/` (the script reads `unz/TranscriboQuest2025_Medieval_Latin_Team/`).

**2. Registry, split and test sets**
```bash
./.venv/bin/python -I registry/build_registry.py     # -> registry/books.csv
./.venv/bin/python -I split/make_split.py            # -> split/split.json (already frozen; rerunning must reproduce it)
./.venv/bin/python -I data/build_tq_test.py          # -> data/raw/tq2025_test/ (368 lines, 8 layout pages)
./.venv/bin/python -I data/build_catmus_eval.py      # -> data/raw/catmus_eval/{test,dev}/ (1,514 test, 963 dev lines)
```

**3. Synthetic pages**
```bash
./.venv/bin/python -I tests/test_page_labels.py                                  # label contract on fresh pages, exit 0 = pass
./.venv/bin/python -I synth/make_pages.py --n 10 --seed 21 --out synth/out/batch2_parts/s21   # laptop: ~2.5 CPU-min per page
```
run2 used seeds 21-24 on a laptop (`--n 10`) and seeds 31-110 on Modal CPUs (`--n 4`):
```bash
./.venv/bin/python -I synth/make_pages_modal.py --upload                          # once: copies the hand-pool parquet files to a Modal Volume
./.venv/bin/python -I synth/make_pages_modal.py --seeds 31-110 --n 4 --tag batch3  # 80 containers, ~15 min, ~$1
```
Every page is rebuilt identically from its seed (labels never depend on library versions; pixels match when the pinned
versions above are used).

**4. Audit**
```bash
./.venv/bin/python -I tests/check_batch_labels.py synth/out/batch2_parts synth/out/batch3_parts
# run2: "360 pages, 29184 lines, 0 failures"
```

**5. Training sets**
```bash
mkdir -p synth/out/run2_pages && ln -f synth/out/batch2_parts/s*/b*_* synth/out/batch3_parts/s*/b*_* synth/out/run2_pages/   # page files only, not batch.json
./.venv/bin/python -I train/build_train_sets.py --synth-batch synth/out/run2_pages
mv train/sets/synth_pages.jsonl train/sets/synth_pages_run2.jsonl
```
`build_train_sets.py` also rewrites `train/sets/real_lines.jsonl`; it is deterministic, so `git diff` should show no change.
The committed `train/sets/*.jsonl` are the exact manifests run2 trained on.

**6. Modal keys**

Put a Modal token in `.env` as `MODAL_<NAME>_TOKEN_ID=...` and `MODAL_<NAME>_TOKEN_SECRET=...`, and add
`<NAME>: <your workspace>` to `ALLOWED` in `train/modal_keys.py`. Pass `--key <NAME>` to the Modal scripts. Keys are
read from `.env` only and never printed.

**7. Train and evaluate (GPU, costs money)**
```bash
COMMON="--tag run2 --epochs 3 --dev --eval tq_lines,tq_pages,catmus_test --synth-set train/sets/synth_pages_run2.jsonl --detach"
./.venv/bin/python -I train/train_eval_modal.py --arms base,real --key <NAME> $COMMON
./.venv/bin/python -I train/train_eval_modal.py --arms synth,synthonly --key <NAME> $COMMON
./.venv/bin/python -I train/train_eval_modal.py --tag run2 --fetch --arms base,real --key <NAME>   # per key: download into train/runs/run2/
```
- Try `--smoke` first: 8 training rows and 4 eval rows catch setup errors for a few cents.
- `--resume` finishes an arm's test from its saved adapter without retraining.
- run2 cost about $25 in total across two keys (`train/COSTS.md`).

**8. Score**
```bash
./.venv/bin/python -I train/score_run.py --tag run2 --arms base,real,synth,synthonly \
    --pairs synth:real,synthonly:real,synthonly:base,real:base --allow-hardware-mismatch
./.venv/bin/python -I docs/report/error_breakdown.py                       # error types (wrong / extra / missing)
./.venv/bin/python -I docs/report/reading_order.py                         # reading order on the transcribed test pages
```
Score reports land in `train/runs/run2/score/*.report.json`.

## Rules the code enforces

- A label is the exact CATMuS transcription, never a model reading and never edited.
- Ink comes only from train books; the 22 CATMuS books held out as test sets in our earlier OCR experiments ("OCR-JIT",
  `registry/inputs/locked_ocrjit_catmus_test.txt`) are never ink.
- Main-text and gloss lines are never squeezed, warped or joined; cuts happen only at verified spaces (margin notes).
- One codex per role on a page.
- Test sets are frozen before scoring; epochs are chosen on dev, never on test. Plans and amendments are written into
  `train/PLAN.md` before results exist.

## Known gaps

- One training seed per arm; seed variance is not measured yet (`future.md`, item 3).
- Full-page reading still loops on some real pages (`docs/results/run2_summary.md`, `future.md` item 2).
- The base arm finished its last 1,050 test items on an A100 PCIe instead of SXM4, so comparisons with base are
  scored with `--allow-hardware-mismatch` (recorded in each report).
- The Saint-Omer IIIF scans used for paper-colour and texture calibration are not redistributed. The library allows
  free non-commercial reuse with a source credit; to rebuild the full pipeline, fetch them from its IIIF manifest
  (listed in `synth/layouts/saintomer_two_col.json`).
