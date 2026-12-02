# Modal GPU cost log

The $25-per-key cap is set in each workspace's Modal billing settings. Each job is approved by
Shardul first. "Est." = GPU wall seconds x list price; check the Modal dashboard for the actual bill.

| Date | Job | Key | GPU | Wall | Est. cost | Result |
|---|---|---|---|---|---|---|
| 2026-12-01 | format probe, attempt 1 | FRESH1 | L4 | 0 s | $0 | failed locally before launch (Modal scope error) |
| 2026-12-01 | format probe, 5 synthetic pages | FRESH1 | L4 | 929 s | ~$0.21 | OK: churro-3B emits HistoricalDocument XML |
