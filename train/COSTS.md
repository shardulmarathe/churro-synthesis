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
