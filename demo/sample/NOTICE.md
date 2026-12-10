# Demo sample: attribution and licence

`train/*.parquet` holds 240 line images and transcriptions from **CATMuS Medieval**
(Clérice et al., 2024, *CATMuS Medieval: A multilingual large-scale cross-century dataset in Latin
script for handwritten text recognition and beyond*, ICDAR 2024), licensed **CC-BY 4.0**:

| Book | Lines | CATMuS zone | Source project |
|---|---|---|---|
| Paris, BnF, lat. 17226 | 160 | MainZone | HTRogène |
| St. Gallen, Stiftsbibliothek, Cod. Sang. 863 | 80 | MarginTextZone | DivaHisDB x CATMuS |

Changes from the original rows: a random subset of each book (seed 20261209), and each line image
re-encoded as lossless WebP (pixel-identical). Transcriptions and all other columns are unchanged.
Both books are in this project's training split, so they are allowed as ink sources.

`hand_stats.json` holds our own measurements of these two books (from `synth/hands.py`).
Rebuild everything here with `./.venv/bin/python -I demo/make_sample.py`, which needs the full
CATMuS download.
