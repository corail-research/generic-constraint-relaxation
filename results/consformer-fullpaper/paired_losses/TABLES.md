# Standard loss and NLL on the same five seeds

Each rate is the percentage solved, averaged over seeds 1479–1483. The ± values are sample standard deviations across seeds. The change is NLL minus standard in percentage points (pp), computed within each seed before rounding. W/T/L counts the seeds where NLL solved more, the same number, or fewer. The PDF column subtracts the two printed means and has no paired uncertainty.

The first three tables use the December 13–14 release. The [audit](README.md) explains checkpoint selection, overlap and the earlier Sudoku runs.

## Graph coloring on 1,200 graphs per split

| Evaluation | Method | Standard % | NLL % | Change ± SD (pp) | W/T/L | PDF change (pp) |
|---|---|---:|---:|---:|---:|---:|
| 5 colors, 50 vertices | Product | 77.18 ± 0.56 | 80.88 ± 0.27 | **+3.70 ± 0.63** | 5/0/0 | +2.70 |
| 5 colors, 50 vertices | Łukasiewicz | 77.38 ± 1.14 | 80.92 ± 0.61 | **+3.53 ± 0.69** | 5/0/0 | +46.42 |
| 5 colors, 50 vertices | Gödel | 77.17 ± 0.66 | 80.72 ± 0.32 | **+3.55 ± 0.61** | 5/0/0 | +34.73 |
| 5 colors, 100 vertices | Product | 41.25 ± 0.70 | 47.20 ± 0.48 | **+5.95 ± 1.12** | 5/0/0 | +4.15 |
| 5 colors, 100 vertices | Łukasiewicz | 41.93 ± 1.14 | 47.50 ± 1.24 | **+5.57 ± 0.71** | 5/0/0 | +48.05 |
| 5 colors, 100 vertices | Gödel | 41.32 ± 1.44 | 47.02 ± 1.13 | **+5.70 ± 1.32** | 5/0/0 | +44.63 |
| 10 colors, 100 vertices | Product | 53.70 ± 0.13 | 53.92 ± 0.00 | **+0.22 ± 0.13** | 5/0/0 | +2.25 |
| 10 colors, 100 vertices | Łukasiewicz | 53.58 ± 0.18 | 53.92 ± 0.00 | **+0.33 ± 0.18** | 5/0/0 | +53.92 |
| 10 colors, 100 vertices | Gödel | 53.73 ± 0.11 | 53.85 ± 0.07 | **+0.12 ± 0.10** | 4/1/0 | +53.88 |
| 10 colors, 200 vertices | Product | 14.67 ± 0.26 | 15.68 ± 0.25 | **+1.02 ± 0.39** | 5/0/0 | +4.52 |
| 10 colors, 200 vertices | Łukasiewicz | 14.63 ± 0.17 | 15.67 ± 0.28 | **+1.03 ± 0.15** | 5/0/0 | +15.72 |
| 10 colors, 200 vertices | Gödel | 14.80 ± 0.38 | 15.32 ± 0.30 | **+0.52 ± 0.40** | 5/0/0 | +15.50 |

The larger graphs have twice the training size. Each model supplies both graph sizes. The two rows for a given color count and method share the same five trained pairs.

## Sudoku with hard starts

| Evaluation | Method | Standard % | NLL % | Change ± SD (pp) | W/T/L | PDF change (pp) |
|---|---|---:|---:|---:|---:|---:|
| Sudoku, RRN | Product | 65.40 ± 1.04 | 64.81 ± 2.56 | **−0.59 ± 3.19** | 3/0/2 | +2.39 |
| Sudoku, RRN | Łukasiewicz | 65.83 ± 1.20 | 64.59 ± 2.21 | **−1.24 ± 2.27** | 1/0/4 | +2.24 |
| Sudoku, RRN | Gödel | 64.05 ± 3.19 | 26.42 ± 13.25 | **−37.63 ± 15.67** | 0/0/5 | +63.40 |
| Sudoku, SATNet selection | Product | 100.00 ± 0.00 | 100.00 ± 0.00 | **0.00 ± 0.00** | 0/5/0 | 0.00 |
| Sudoku, SATNet selection | Łukasiewicz | 100.00 ± 0.00 | 100.00 ± 0.00 | **0.00 ± 0.00** | 0/5/0 | 0.00 |
| Sudoku, SATNet selection | Gödel | 100.00 ± 0.00 | 100.00 ± 0.00 | **0.00 ± 0.00** | 0/5/0 | +100.00 |

RRN contains 18,000 separate test boards. SATNet ID contains the 1,000 boards used for checkpoint selection.

## Repeated trials on one fixed problem

| Evaluation | Method | Standard % | NLL % | Change ± SD (pp) | W/T/L | PDF change (pp) |
|---|---|---:|---:|---:|---:|---:|
| Social golfers, 3–3–3 | Product | 20.60 ± 44.39 | 42.44 ± 0.98 | **+21.84 ± 44.63** | 4/0/1 | −99.80 |
| Social golfers, 3–3–3 | Łukasiewicz | 0.48 ± 0.46 | 15.72 ± 4.32 | **+15.24 ± 4.64** | 5/0/0 | +8.00 |

Each seed has 500 attempts on the same Social golfers problem used in training. Product with standard loss solved 10, 1, 4, 0 and 500 attempts in seed order.

## Earlier Sudoku runs with soft starts

| Evaluation | Method | Standard % | NLL % | Change ± SD (pp) | W/T/L |
|---|---|---:|---:|---:|---:|
| Sudoku, RRN | Product | 66.54 ± 0.43 | 69.08 ± 0.65 | **+2.54 ± 0.73** | 5/0/0 |
| Sudoku, RRN | Łukasiewicz | 67.19 ± 1.57 | 69.09 ± 1.03 | **+1.91 ± 1.76** | 4/0/1 |
| Sudoku, RRN | Gödel | 0.00 ± 0.00 | 63.40 ± 3.05 | **+63.40 ± 3.05** | 5/0/0 |

Product compares two arms in one release. The other two methods compare the same seeds across two releases. The later Product NLL repeat has identical checkpoint hashes at all five seeds and contributes no extra observations.
