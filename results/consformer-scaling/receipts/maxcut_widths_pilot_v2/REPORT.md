# ConsFormer on the eight largest GSET graphs

Verified 2026-12-12T22:17+00:00 · YUL201 · 60 models · 480 timed cuts · 1,440 fixed-iteration cuts

The lowest mean standard gap was **1.747 ± 0.080%** with Łukasiewicz at width 408. The lowest mean negative-log gap was 32.396 ± 0.081% with Łukasiewicz at width 128. Standard had a smaller mean gap in 15 of 15 comparisons. Two seeds give pilot estimates.

All gaps use the authors’ reference cuts. For each seed the group gap is 100 × (98,296 − sum of eight cuts) / 98,296. Lower is better. Each ± is the sample standard deviation over training seeds 1479 and 1480. Paired changes subtract the standard gap from the negative-log gap at the same width, method and seed.

For standard Łukasiewicz the mean gap changed by -0.093 percentage points from width 128 to 408. The changes for seeds 1479 and 1480 were -0.178 and -0.008 points. All three standard methods had higher gaps at width 232 than at 128. The pattern is nonmonotonic.

## Timed results

| Width | Parameters | Method | Standard gap (%) | NLL gap (%) | Paired change (pp) |
|---:|---:|---|---:|---:|---:|
| 40 | 92,407 | Gödel | 2.065 ± 0.407 | 32.590 ± 0.091 | 30.525 ± 0.499 |
| 40 | 92,407 | Łukasiewicz | 1.928 ± 0.278 | 32.648 ± 0.270 | 30.720 ± 0.008 |
| 40 | 92,407 | Product | 1.998 ± 0.258 | 32.608 ± 0.321 | 30.610 ± 0.063 |
| 72 | 295,351 | Gödel | 1.977 ± 0.081 | 32.855 ± 0.376 | 30.878 ± 0.457 |
| 72 | 295,351 | Łukasiewicz | 1.975 ± 0.123 | 32.856 ± 0.051 | 30.881 ± 0.072 |
| 72 | 295,351 | Product | 1.895 ± 0.112 | 32.666 ± 0.176 | 30.771 ± 0.288 |
| 128 | 926,471 | Gödel | 1.825 ± 0.169 | 32.532 ± 0.006 | 30.707 ± 0.163 |
| 128 | 926,471 | Łukasiewicz | 1.840 ± 0.040 | 32.396 ± 0.081 | 30.555 ± 0.041 |
| 128 | 926,471 | Product | 1.853 ± 0.047 | 32.404 ± 0.082 | 30.552 ± 0.035 |
| 232 | 3,030,391 | Gödel | 2.011 ± 0.055 | 32.610 ± 0.115 | 30.599 ± 0.060 |
| 232 | 3,030,391 | Łukasiewicz | 2.234 ± 0.013 | 32.456 ± 0.067 | 30.221 ± 0.054 |
| 232 | 3,030,391 | Product | 1.930 ± 0.146 | 32.411 ± 0.000 | 30.481 ± 0.146 |
| 408 | 9,350,551 | Gödel | 1.811 ± 0.120 | 32.684 ± 0.149 | 30.873 ± 0.029 |
| 408 | 9,350,551 | Łukasiewicz | 1.747 ± 0.080 | 32.570 ± 0.017 | 30.823 ± 0.097 |
| 408 | 9,350,551 | Product | 1.853 ± 0.008 | 32.504 ± 0.012 | 30.651 ± 0.004 |

## Solver iterations and throughput

The same graph seeds and 20 simultaneous starts were used at every width. A synthetic 10,000-vertex timing test on the smallest and largest widths set common iteration counts before scoring. These columns give mean group gaps for the standard reduction. The final column averages completed iterations per graph across eight graphs and both seeds within the 180-second budget.

| Width | Method | Gap at 1 (%) | Gap at 8 (%) | Gap at 32 (%) | Gap at 180 s (%) | Mean iterations |
|---:|---|---:|---:|---:|---:|---:|
| 40 | Gödel | 8.230 | 2.984 | 2.263 | 2.065 | 13,398.6 |
| 40 | Łukasiewicz | 8.462 | 2.824 | 2.132 | 1.928 | 13,379.5 |
| 40 | Product | 8.305 | 2.875 | 2.229 | 1.998 | 13,396.6 |
| 72 | Gödel | 7.830 | 2.883 | 2.216 | 1.977 | 6,859.9 |
| 72 | Łukasiewicz | 7.957 | 2.915 | 2.250 | 1.975 | 6,888.5 |
| 72 | Product | 7.883 | 2.802 | 2.118 | 1.895 | 6,866.5 |
| 128 | Gödel | 7.850 | 2.754 | 2.045 | 1.825 | 5,485.7 |
| 128 | Łukasiewicz | 8.036 | 2.760 | 2.003 | 1.840 | 5,488.4 |
| 128 | Product | 8.002 | 2.832 | 2.049 | 1.853 | 5,495.0 |
| 232 | Gödel | 7.963 | 2.797 | 2.188 | 2.011 | 2,863.5 |
| 232 | Łukasiewicz | 8.216 | 2.822 | 2.329 | 2.234 | 2,856.3 |
| 232 | Product | 8.089 | 2.701 | 2.045 | 1.930 | 2,861.0 |
| 408 | Gödel | 8.120 | 2.701 | 2.050 | 1.811 | 1,485.8 |
| 408 | Łukasiewicz | 8.439 | 2.701 | 1.966 | 1.747 | 1,482.7 |
| 408 | Product | 8.097 | 2.691 | 1.973 | 1.853 | 1,480.8 |

## Individual instances

On G70 the highest standard mean cut was 9,094.0 ± 110.3 of 9,591 with Product at width 408. The best individual cut was 9,172 with Product standard at width 408, seed 1479. The table shows Łukasiewicz at width 408, the best standard configuration across the eight graphs.

| Graph | Vertices | Best known | Standard cut | Standard gap (%) | NLL cut | NLL gap (%) |
|---|---:|---:|---:|---:|---:|---:|
| G48 | 3,000 | 6,000 | 6000.000 ± 0.000 | 0.000 ± 0.000 | 3157.000 ± 18.385 | 47.383 ± 0.306 |
| G49 | 3,000 | 6,000 | 6000.000 ± 0.000 | 0.000 ± 0.000 | 3166.000 ± 16.971 | 47.233 ± 0.283 |
| G50 | 3,000 | 5,880 | 5843.000 ± 4.243 | 0.629 ± 0.072 | 3156.000 ± 5.657 | 46.327 ± 0.096 |
| G55 | 5,000 | 10,299 | 10074.000 ± 29.698 | 2.185 ± 0.288 | 6457.000 ± 12.728 | 37.305 ± 0.124 |
| G58 | 5,000 | 19,293 | 19062.000 ± 46.669 | 1.197 ± 0.242 | 15159.500 ± 3.536 | 21.425 ± 0.018 |
| G60 | 7,000 | 14,188 | 13843.000 ± 29.698 | 2.432 ± 0.209 | 8843.500 ± 10.607 | 37.669 ± 0.075 |
| G63 | 7,000 | 27,045 | 26707.000 ± 32.527 | 1.250 ± 0.120 | 21139.500 ± 7.778 | 21.836 ± 0.029 |
| G70 | 10,000 | 9,591 | 9049.500 ± 55.861 | 5.646 ± 0.582 | 5202.500 ± 9.192 | 45.756 ± 0.096 |

## Protocol and verification

I used the recommended two-seed pilot for the three CPMpy methods and both reductions at four layers with three heads. The 48 new trainings used AdamW at 0.0001 and batch 512 for 5,000 epochs on 9,000 100-vertex graphs. Checkpoints were selected by the first minimum ten-step validation loss on 1,000 separate graphs every ten epochs. Each graph had 180 seconds on one H100. The 12 width-128 models retain the original timed cuts and step counts. Replays supplied only their fixed-iteration values. The five-seed extension is outside this pilot.

The first CPU startup stopped before training because the mounted shell file was absent. The second release used the pinned image’s system shell file. Both width extremes fit a batch of 512. The independent CPU audit loaded all checkpoints at their exact sizes, checked hashes and first-minimum selection, and recomputed all reported cuts from assignments and edges.

The width-232 Gödel NLL run with seed 1479 had a validation loss of 11,940.7 at epoch 3,260. Its selected checkpoint was from epoch 1,280 with validation loss 3,043.45 and achieved a 32.691% gap. The run is included.

## H100 startup benchmark

Peak allocated memory and step rates refer to the brief pre-training checks at batch 512. The solver test used a synthetic 10,000-vertex graph.

| Width | Training peak (GiB) | Updates/s | Solver peak (GiB) | Solver steps/s |
|---:|---:|---:|---:|---:|
| 40 | 1.45 | 63.91 | 0.85 | 23.13 |
| 408 | 7.43 | 8.79 | 7.25 | 2.56 |

[Per-graph means and SDs for all models](per_graph_summary.csv) · [Per-graph cuts and steps by seed](per_graph.csv) · [Per-seed group scores](per_seed.csv) · [All paired comparisons](summary.csv) · [H100 benchmark](benchmark_results.json) · [Audit](audit_verified.json) · [Job IDs](STATUS.md) · [Lights Out and parent results](../scaling_coverage_20261212/REPORT.md)
