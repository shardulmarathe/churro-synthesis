# Modal GPU cost log

The $25-per-key cap is set in each workspace's Modal billing settings. Each job is approved by
Shardul first. "Est." = GPU wall seconds x list price; check the Modal dashboard for the actual bill.

| Date | Job | Key | GPU | Wall | Est. cost | Result |
|---|---|---|---|---|---|---|
| 2026-12-01 | format probe, attempt 1 | FRESH1 | L4 | 0 s | $0 | failed locally before launch (Modal scope error) |
| 2026-12-01 | format probe, 5 synthetic pages | FRESH1 | L4 | 929 s | ~$0.21 | OK: churro-3B emits HistoricalDocument XML |
| 2026-12-01 | baseline: base churro-3B on 9 real TQ2025 pages | FRESH1 | L4 | 1608 s | ~$0.36 | OK; 6/9 pages hit the 5000-token cap |
| 2026-12-01 | baseline: base churro-3B on 442 real TQ2025 lines | FRESH1 | L4 | ~2700 s | ~$0.60 | FAILED: hit 45-min timeout; outputs were only saved at the end, so all were lost |
| 2026-12-01 | smoke test: base + synth arms, 8 train / 4 eval | FRESH1 | 2x A100-40GB | ~375 s each | ~$0.45 | OK: pipeline works end to end |
| 2026-12-01 | run1: base + real + synth arms, train + eval (368 lines, 8 pages) | FRESH1 | 3x A100-40GB | 1695 / 2429 / 2489 s | ~$3.9 | OK |
| 2026-12-01 | batch3 page generation, 80 seeds x 4 pages (CPU, `synth/make_pages_modal.py`) | FRESH1 | CPU | 1076 s wall, 80 containers | ~$1 | OK: 320 pages, 0 label failures (`tests/check_batch_labels.py`) |
| 2026-12-01 | run2 smoke: real + synthonly, epoch/dev path | FRESH1 | A100-40GB + A100-80GB | ~100-170 s each | ~$0.3 | OK; synthonly landed on 80GB, so run2 pins A100-80GB |
| 2026-12-01 | run2: base + real, 3 epochs + dev, 1,890 test items (crashed at item 840) | FRESH1 | A100-80GB | 2217 / 4583 s | ~$4.8 | crash: one 22 px CATMuS crop (Amendment A) |
| 2026-12-02 | run2 resume: base + real, items 841-1890 | FRESH1 | A100-80GB (base on PCIe) | 748 / 917 s | ~$1.2 | OK, 1890/1890 each |
| 2026-12-01 | run2: synth + synthonly, 3 epochs + dev (crashed at item 840) | FRESH2 | A100-80GB | 9874 / 16257 s | ~$18 | same crash, after training and dev completed |
| 2026-12-02 | run2 resume: synth + synthonly, items 841-1890 | FRESH2 | A100-80GB | 875 / 954 s | ~$1.3 | OK, 1890/1890 each |

run2 estimates use local wall seconds (an upper bound: includes image build and queueing) at an assumed
A100-80GB list price of ~$2.50/h; the price was not re-checked tonight. Totals: FRESH1 run2 ~$6, FRESH2 ~$19.5.
