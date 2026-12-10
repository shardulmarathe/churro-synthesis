# run2 results (2026-12-02)

Plan: `train/PLAN.md` (run2 section + Amendment A), written before any run2 test prediction was scored.
Scored with `train/score_run.py --tag run2 --arms base,real,synth,synthonly --pairs synth:real,synthonly:real,synthonly:base,real:base --allow-hardware-mismatch`.
Reports: `train/runs/run2/score/{all,tq,catmus_clean,catmus_overlap}.report.json`, `layout.json`.
Metric: micro trimmed letter CER; whole-book bootstrap B=10000, seed 20261201; Holm over the 4 planned pairs.

## Arms (one recipe, seed 0, A100-80GB)

| arm | training data | dev CER ep1 / ep2 / ep3 | chosen |
|---|---|---|---|
| base | none (churro-3B as released) | - | - |
| real | 1,159 real CATMuS lines, 67 books | 0.1238 / 0.1250 / 0.1335 | 1 |
| synth | real + 360 synthetic pages (8 scribes) | 0.1214 / 0.1215 / 0.1286 | 1 |
| synthonly | 360 synthetic pages only | 0.1763 / 0.1827 / 0.1884 | 1 |

Every arm chose epoch 1; more epochs raised dev CER for all three trained arms.

## Line test (CER)

| set | lines / books | base | real | synth | synthonly |
|---|---|---|---|---|---|
| **all (primary)** | 1,882 / 18 | 0.2109 | 0.1232 | **0.1178** | 0.1801 |
| TranscriboQuest | 368 / 2 | 0.6126 | 0.2395 | **0.2186** | 0.3666 |
| CATMuS clean (DEEDS, HTRogène) | 618 / 7 | 0.1978 | 0.1362 | **0.1313** | 0.1722 |
| CATMuS overlap (HTRomance, CREMMA) | 896 / 9 | 0.1443 | 0.0910 | **0.0881** | 0.1506 |

## Planned comparisons, primary set (CER points, A minus B)

| pair | diff | 95% CI | Holm p | books A better / B better |
|---|---|---|---|---|
| synth - real | -0.55 | [-0.90, -0.29] | <0.001 | 16 / 2 |
| synthonly - real | +5.68 | [+3.25, +9.12] | <0.001 | 0 / 18 |
| synthonly - base | -3.08 | [-8.22, +0.75] | 0.128 (not rejected) | 16 / 2 |
| real - base | -8.77 | [-15.73, -4.93] | <0.001 | 18 / 0 |

synth beats real on every subset (TQ -2.09, clean -0.49, overlap -0.30; all Holm-rejected within their set).
synthonly vs base is significant on TQ (-24.6) and CATMuS clean (-2.56) but not on CATMuS overlap (+0.63, p 0.77),
where base churro already trained on those projects' pages.

Noise reference (descriptive, not planned): run2 real vs run1 real on TQ = -0.66 points, CI [-2.26, +0.38]
(different schedule: run2's cosine spans 3 epochs and stopped at epoch 1). synth - real on TQ (-2.09) is outside that.

## Page check (8 real TQ pages, run1 definitions)

| arm | hit 5000-token cap | a line repeated 10+ times | margin pages (of 7) with any MarginalNote |
|---|---|---|---|
| base | 6 | 4 | 4 |
| real | 3 | 1 | 0 |
| synth | 7 | 4 | 6 |
| synthonly | 6 | 5 | 6 |

Synthetic pages restore marginal-note output that real-only training removes, but the synth arms loop on whole
pages as often as base (4-5 of 8) while real loops on 1. Page CER was not scored (no page metric in the plan).

## Caveats

- **Hardware:** base resumed items 841-1890 on an A100 80GB PCIe (all other predictions SXM4-80GB), so the two
  pairs involving base were scored with `--allow-hardware-mismatch` (stamped in each report). The primary
  synth:real pair has full SKU parity.
- **Resume:** every arm crashed at test item 840 (a 22 px wide CATMuS crop) and was resumed from its chosen
  adapter (Amendment A); no prediction before item 840 was regenerated.
- **synthonly** sees 8 scribes and no line crops, so its line-test numbers mix a domain gap (page vs line input)
  with the ink effect.
- **Single seed.** No seed variance was measured; the run1-vs-run2 real comparison above is the only noise reference.
- **Realism flaws** visible in the real-vs-synthetic comparison (Saint-Omer BM 716, paper Fig. 4): grey bands behind synthetic lines and a cooler,
  greyer paper tone than the source. Not fixed for run2.
