# CHURRO-Synthesis restart (branch `restart`)

The question: can quality-checked synthetic manuscript pages, built from **real scribal ink**,
improve `stanford-oval/churro-3B` on medieval Latin diplomatic transcription? This branch starts
over from scratch. The earlier work, kept on `backup`, leaked books across train and test.

## Scope (decided 2026-12-01)
- Handwritten **medieval Latin** only, written before c. 1500. No print, no Greek.
- Labels are exact diplomatic (L2) human transcriptions. No source that expands abbreviations,
  and never a model reading.
- Clm 3501 is excluded entirely: its only labels are Claude readings.

## Layout
| Path | What it does |
|---|---|
| `data/fetch_catmus.py` | Downloads the Latin part of CATMuS/medieval at one pinned revision, checking sha256 (writes `data/raw/`, not tracked) |
| `registry/build_registry.py` | One row per codex, with eligibility rules → `registry/books.csv` |
| `split/make_split.py` | Book-level train/dev/test split plus near-duplicate leak check → `split/split.json` (**DRAFT, not frozen**) |
| `synth/page.py` | Real-ink page generator; ink comes only from codices the split marks train (writes `synth/out/`, not tracked) |
| `synth/check_page.py`, `synth/page_realism.py`, `synth/realism.py` | Measure realism against real lines and real full-page scans |
| `synth/blind_test.py` | Real-vs-synthetic blind A/B pairs |
| `synth/legacy/` | Byte-for-byte reference copy of the v6 generator from `backup` (see `SHA256SUMS`). Not run. |
| `tests/test_page_labels.py` | Label contract: exact labels, train-only ink, no line reused, ink spots clear of writing |

## Setup and checks
```
uv venv .venv --python 3.13 && uv pip install --python .venv/bin/python pyarrow numpy scipy opencv-python-headless
./.venv/bin/python -I data/fetch_catmus.py           # ~6.3 GB
./.venv/bin/python -I registry/build_registry.py
./.venv/bin/python -I split/make_split.py
./.venv/bin/python -I synth/page.py --layout synth/layouts/saintomer_two_col.json --seed 3
./.venv/bin/python -I tests/test_page_labels.py      # exit 0 = label contract holds
```

## Known debt
- The split is a draft. Open question: whether to keep Archives nationales LL 108A in test.
- The licence of the Saint-Omer library IIIF scans (used for calibration and dirt texture) is not recorded.
- Cutting long lines at verified spaces is not wired in yet. Long lines are skipped, never cut.
- No training or scoring code exists yet. Nothing has been trained.
