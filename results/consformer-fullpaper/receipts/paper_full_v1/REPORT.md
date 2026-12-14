# ConsFormer reproduction

Updated 2026-12-14T13:33:32+00:00 on YUL201. 12/12 GPU workers finished. 240/240 fresh models have complete test scores. 17/17 CP-SAT comparisons are final.

[Plan](neural/plan.json) · [All runs](runs.csv) · [Job IDs and storage](jobs.csv) · [Full comparison](comparison.csv) · [New scores](new_per_seed.csv) · [Prior scores](existing_per_seed.csv) · [CP-SAT](cp_sat.csv) · [Constraint checks](constraints.csv)

## Main findings

The two experiments finished with five seeds for each of 48 settings. Several manuscript results differed substantially. Standard Gödel solved 64.05% of hard Sudoku boards against the table’s 0%. Product NLL solved 20.16% of length-seven magic sequences against 100%. The graph NLL means were closer. Product NLL reached 47.20% on five-color OOD and 15.68% on ten-color OOD, compared with 48.22% and 15.97% in the table.

All 240 runs have distinct result digests and 230 distinct selected checkpoint digests. Dedicated and Product use equivalent collision objectives for standard graph coloring. They produced identical checkpoints in each of the ten matched seed and color pairs. Timed and fixed-cap graph scores agreed for every run.

**Scheduler availability.** The YUL201 job API returned HTTP 500. The scheduler column retains the lookup errors. We verified the final worker markers and the score summaries on persistent storage by job ID, exit code, target and run order. The last worker finished at 12:31 UTC on December 14, 2026.

## CPU baselines

Every graph stays in the denominator. The solver has six threads and 10 seconds per instance. Infeasible means CP-SAT proved that no solution exists. Unknown means the solver returned no decision within budget.

| Benchmark | Paper % | Solved | Fresh % | Infeasible | Unknown |
|---|---:|---:|---:|---:|---:|
| Sudoku ID | 100.00 | 1,000/1,000 | 100.00 | 0 | 0 |
| Sudoku OOD | 100.00 | 18,000/18,000 | 100.00 | 0 | 0 |
| 5-color ID | 83.08 | 997/1,200 | 83.08 | 203 | 0 |
| 5-color OOD | 57.17 | 686/1,200 | 57.17 | 513 | 1 |
| 10-color ID | 53.58 | 646/1,200 | 53.83 | 531 | 23 |
| 10-color OOD | 11.17 | 146/1,200 | 12.17 | 590 | 464 |

## Experiment 1

Values are percentages solved, with sample standard deviation across seeds where available. An ellipsis preserves a missing manuscript value. A dash means no completed measurement in that column. The paper’s active table takes precedence over its conflicting discussion of 44.79% Gödel and roughly 50% for the other Sudoku methods.

The 105 earlier run records cover 90 distinct checkpoint hashes. The five Product NLL Sudoku checkpoints occur in both studies. Dedicated and Product NLL graph checkpoints coincide at each seed and color count. We keep the earlier columns separate. The old five-color runs used three layers and 3,000 epochs. The new runs use four and 5,000.

The two historical columns correspond to the 30-run Sudoku study and 75-run NLL study. The prior CSV includes their extra baselines. Historical graph scores use fixed iteration budgets. The new graph score requires a solution within both 10 seconds and the iteration cap. Fixed-cap scores are also in the comparison CSV.

### Sudoku

| Method | Split | Paper | Prior Sudoku | Prior NLL | Fresh | Fresh fixed cap |
|---|---|---:|---:|---:|---:|---:|
| Original | ID | 100.00 | — | — | 100.00 ± 0.00 | — |
| Original | OOD | 62.76 ± 1.83 | 62.46 ± 1.71 | — | 62.03 ± 2.29 | — |
| Dedicated | ID | 100.00 | — | — | 100.00 ± 0.00 | — |
| Dedicated | OOD | 63.28 ± 3.40 | 63.88 ± 3.23 | — | 63.55 ± 1.83 | — |
| Product | ID | 100.00 | — | — | 100.00 ± 0.00 | — |
| Product | OOD | 66.56 ± 0.49 | 66.54 ± 0.43 | — | 65.40 ± 1.04 | — |
| Łukasiewicz | ID | 100.00 | — | — | 100.00 ± 0.00 | — |
| Łukasiewicz | OOD | 66.85 ± 1.60 | 67.19 ± 1.57 | — | 65.83 ± 1.20 | — |
| Gödel | ID | … | — | — | 100.00 ± 0.00 | — |
| Gödel | OOD | 0.00 ± 0.00 | 0.00 ± 0.00 | — | 64.05 ± 3.19 | — |
| Product NLL | ID | 100.00 | — | — | 100.00 ± 0.00 | — |
| Product NLL | OOD | 68.95 ± 0.66 | 69.08 ± 0.65 | 69.08 ± 0.65 | 64.81 ± 2.56 | — |
| Łukasiewicz NLL | ID | 100.00 | — | — | 100.00 ± 0.00 | — |
| Łukasiewicz NLL | OOD | 69.09 ± … | — | 69.09 ± 1.03 | 64.59 ± 2.21 | — |
| Gödel NLL | ID | … | — | — | 100.00 ± 0.00 | — |
| Gödel NLL | OOD | 63.40 ± … | — | 63.40 ± 3.05 | 26.42 ± 13.25 | — |

### 5-color

| Method | Split | Paper | Prior Sudoku | Prior NLL | Fresh | Fresh fixed cap |
|---|---|---:|---:|---:|---:|---:|
| Original | ID | 76.65 ± 1.28 | — | — | 77.68 ± 0.59 | 77.68 ± 0.59 |
| Original | OOD | 38.85 ± 2.34 | — | — | 41.47 ± 0.88 | 41.47 ± 0.88 |
| Dedicated | ID | 76.25 | — | — | 77.18 ± 0.56 | 77.18 ± 0.56 |
| Dedicated | OOD | 38.17 | — | — | 41.25 ± 0.70 | 41.25 ± 0.70 |
| Product | ID | 76.25 | — | — | 77.18 ± 0.56 | 77.18 ± 0.56 |
| Product | OOD | 38.17 | — | — | 41.25 ± 0.70 | 41.25 ± 0.70 |
| Łukasiewicz | ID | 33.50 | — | — | 77.38 ± 1.14 | 77.38 ± 1.14 |
| Łukasiewicz | OOD | 0.00 | — | — | 41.93 ± 1.14 | 41.93 ± 1.14 |
| Gödel | ID | 54.25 | — | — | 77.17 ± 0.66 | 77.17 ± 0.66 |
| Gödel | OOD | 3.58 | — | — | 41.32 ± 1.44 | 41.32 ± 1.44 |
| Product NLL | ID | 81.15 ± 0.61 | — | 81.15 ± 0.61 | 80.88 ± 0.27 | 80.88 ± 0.27 |
| Product NLL | OOD | 48.22 ± 1.17 | — | 48.22 ± 1.17 | 47.20 ± 0.48 | 47.20 ± 0.48 |
| Łukasiewicz NLL | ID | 80.60 ± 0.26 | — | 80.60 ± 0.26 | 80.92 ± 0.61 | 80.92 ± 0.61 |
| Łukasiewicz NLL | OOD | 48.05 ± 0.70 | — | 48.05 ± 0.70 | 47.50 ± 1.24 | 47.50 ± 1.24 |
| Gödel NLL | ID | 80.38 ± 0.59 | — | 80.38 ± 0.59 | 80.72 ± 0.32 | 80.72 ± 0.32 |
| Gödel NLL | OOD | 47.45 ± 0.53 | — | 47.45 ± 0.53 | 47.02 ± 1.13 | 47.02 ± 1.13 |

### 10-color

| Method | Split | Paper | Prior Sudoku | Prior NLL | Fresh | Fresh fixed cap |
|---|---|---:|---:|---:|---:|---:|
| Original | ID | 51.15 ± 0.88 | — | — | 53.68 ± 0.26 | 53.68 ± 0.26 |
| Original | OOD | 10.83 ± 0.97 | — | — | 14.60 ± 0.39 | 14.60 ± 0.39 |
| Dedicated | ID | 50.17 | — | — | 53.70 ± 0.13 | 53.70 ± 0.13 |
| Dedicated | OOD | 10.92 | — | — | 14.67 ± 0.26 | 14.67 ± 0.26 |
| Product | ID | 50.17 | — | — | 53.70 ± 0.13 | 53.70 ± 0.13 |
| Product | OOD | 10.92 | — | — | 14.67 ± 0.26 | 14.67 ± 0.26 |
| Łukasiewicz | ID | 0.00 | — | — | 53.58 ± 0.18 | 53.58 ± 0.18 |
| Łukasiewicz | OOD | 0.00 | — | — | 14.63 ± 0.17 | 14.63 ± 0.17 |
| Gödel | ID | 0.00 | — | — | 53.73 ± 0.11 | 53.73 ± 0.11 |
| Gödel | OOD | 0.00 | — | — | 14.80 ± 0.38 | 14.80 ± 0.38 |
| Product NLL | ID | 53.90 ± 0.04 | — | 53.90 ± 0.04 | 53.92 ± 0.00 | 53.92 ± 0.00 |
| Product NLL | OOD | 15.97 ± 0.28 | — | 15.97 ± 0.28 | 15.68 ± 0.25 | 15.68 ± 0.25 |
| Łukasiewicz NLL | ID | 53.92 ± 0.00 | — | 53.92 ± 0.00 | 53.92 ± 0.00 | 53.92 ± 0.00 |
| Łukasiewicz NLL | OOD | 15.72 ± 0.18 | — | 15.72 ± 0.18 | 15.67 ± 0.28 | 15.67 ± 0.28 |
| Gödel NLL | ID | 53.88 ± 0.07 | — | 53.88 ± 0.07 | 53.85 ± 0.07 | 53.85 ± 0.07 |
| Gödel NLL | OOD | 15.50 ± 0.23 | — | 15.50 ± 0.23 | 15.32 ± 0.30 | 15.32 ± 0.30 |

## Experiment 2

CP-SAT solved all 5,500 trials. For each of the first five problem sizes, all 500 trials use one fixed CSP. Social golfers uses the same CP solution baseline for both training objectives. The neural trials vary their initial assignment and stochastic trajectory. Grid draws may repeat.

| Task | Size | Loss | Paper Łukasiewicz | Fresh Łukasiewicz | Paper Product | Fresh Product | CP-SAT % |
|---|---:|---|---:|---:|---:|---:|---:|
| Social golfers | 3-3-3 | NLL | 9.20 | 15.72 ± 4.32 | 0.20 | 42.44 ± 0.98 | 100.00 |
| Social golfers | 3-3-3 | Standard | 1.20 | 0.48 ± 0.46 | 100.00 | 20.60 ± 44.39 | 100.00 |
| Magic sequence | 4 | NLL | 98.80 | 4.28 ± 7.34 | 100.00 | 95.24 ± 10.42 | 100.00 |
| Magic sequence | 7 | NLL | 0.00 | 0.04 ± 0.09 | 100.00 | 20.16 ± 13.97 | 100.00 |
| All-interval | 3 | NLL | 100.00 | 100.00 ± 0.00 | 100.00 | 100.00 ± 0.00 | 100.00 |
| All-interval | 4 | NLL | 3.40 | 100.00 ± 0.00 | 100.00 | 100.00 ± 0.00 | 100.00 |
| Nonogram | 3×3 | NLL | 83.80 | 86.96 ± 8.66 | 69.80 | 99.48 ± 0.83 | 100.00 |
| Nonogram | 4×4 | NLL | 19.40 | 23.00 ± 2.57 | 50.40 | 78.28 ± 3.51 | 100.00 |
| Nonogram | 5×5 | NLL | 1.40 | 1.88 ± 0.77 | 10.80 | 26.12 ± 2.59 | 100.00 |
| Minesweeper | 4×4 | NLL | 97.80 | 61.68 ± 50.39 | 94.60 | 96.48 ± 1.45 | 100.00 |
| Minesweeper | 5×5 | NLL | 55.80 | 45.72 ± 24.29 | 54.60 | 59.16 ± 1.87 | 100.00 |
| Minesweeper | 6×6 | NLL | 9.60 | 5.64 ± 3.84 | 9.20 | 6.76 ± 0.50 | 100.00 |

**Difficulty caveat.** All 500 small Nonogram test draws already appear in the 3×3 training set, and 42 of 500 recur for 4×4. Only 443 distinct 3×3 clue sets occur in 4,096 training draws. Use 5×5 Nonograms and the three Minesweeper sizes for comparisons on unseen grid inputs. This audit describes the regenerated draws, so the original paper may have different overlap.

The [input audit](inputs.csv) matched every remote test fingerprint to its CP-SAT reference and checked both losses on every full-size training and test batch.

| Grid | Unique training inputs / 4,096 | Unique test inputs / 500 | Test draws already present in training / 500 |
|---|---:|---:|---:|
| Nonogram 3×3 | 443 | 302 | 500 |
| Nonogram 4×4 | 3899 | 500 | 42 |
| Nonogram 5×5 | 4096 | 500 | 0 |
| Minesweeper 4×4 | 4096 | 500 | 0 |
| Minesweeper 5×5 | 4096 | 500 | 0 |
| Minesweeper 6×6 | 4096 | 500 | 0 |

## Constraint checks

The fork’s reference test passed all 20 named constraints and functions for Gödel, Łukasiewicz and Product. Solution density was below 1% for every test CSP. These checks measure correctness on hard assignments, independently of training accuracy.

The full audit also found zero loss on every one of 48,311 CP-SAT solution records and strictly positive loss on 5,120 sampled invalid assignments under each of the three relaxations. Negative sampling cannot establish correctness for all invalid assignments.

The [initial audit attempt](validation/validation_observation.json) stopped on an assertion because CPMpy returns the count and variable set together. The [corrected release](validation2/plan.json) unpacks both. This was a separate CPU audit. The training release was unchanged.

## Worker progress

| Worker | Scheduler | Stage | Epoch | Updates | Scored / 20 |
|---|---|---|---:|---:|---:|
| lane1 | OBSERVATION_ERROR | verified_lane1 | — | — | 20 |
| lane2 | OBSERVATION_ERROR | verified_lane2 | — | — | 20 |
| lane3 | OBSERVATION_ERROR | verified_lane3 | — | — | 20 |
| lane4 | OBSERVATION_ERROR | verified_lane4 | — | — | 20 |
| lane5 | OBSERVATION_ERROR | verified_lane5 | — | — | 20 |
| lane6 | OBSERVATION_ERROR | verified_lane6 | — | — | 20 |
| lane7 | OBSERVATION_ERROR | verified_lane7 | — | — | 20 |
| lane8 | OBSERVATION_ERROR | verified_lane8 | — | — | 20 |
| lane9 | OBSERVATION_ERROR | verified_lane9 | — | — | 20 |
| lane10 | OBSERVATION_ERROR | verified_lane10 | — | — | 20 |
| lane11 | OBSERVATION_ERROR | verified_lane11 | — | — | 20 |
| lane12 | OBSERVATION_ERROR | verified_lane12 | — | — | 20 |

The [snapshot](observation.json) separates the scheduler state, worker markers, heartbeats and target counts. Workers execute their lists sequentially. Partial results reflect the available seeds and are provisional. A failed read leaves the worker state unknown. Already verified scores retain their original job IDs.

## Protocol and interpretation

- The active experiment tables define the scope. The 16×16 Sudoku draft question and material after the end of the TeX document supply no additional active result rows. Earlier attention, GNN, MaxCut, and data scaling experiments are separate comparisons.
- Five fresh seeds (1479–1483) per configuration. The paper specifies five for experiment 1. We also use five for experiment 2. No previous weights are loaded. Each job is preemptible with a 48-hour cap. Every run uses one GPU, AdamW at 0.0001, batch size 512, width 128, three heads, and 10% dropout.
- H100 80 GB replaces A100 40 GB. CP-SAT 9.14.6206 runs on six YUL201 CPU cores for experiment 1 and on the Mac with six solver threads for experiment 2. The paper used an i7-10750H. Hardware and batching affect wall-clock comparisons. A graph batch of up to 64 instances shares its 10-second clock. We stop counting timed successes at that point and keep recording fixed-step successes through 2,300 or 1,450 iterations.
- Experiment 1 uses 5,000 epochs. Selection takes the earliest minimum of a ten-step validation loss checked every ten epochs. SATNet uses 9,000 training boards and 1,000 ID boards for selection. ID accuracy is validation performance. The 18,000 RRN puzzles remain held out until the selected weights are locked. Coloring uses a fixed permutation for 8,500 training and 500 selection graphs, then separate ID and OOD tests of 1,200 each.
- Training starts with uniform admissible one-hot assignments. Original Sudoku uses the upstream squared loss. Dedicated uses the manuscript’s absolute count deviation. Generic Sudoku uses the 810 distinct peer inequalities. NLL applies the fork’s clipped negative log to primitive satisfaction and retains the native global terms.
- Experiment 2 uses the epoch caps because the manuscript gives no numerical convergence rule. The six grid settings use 4,096 generated training puzzles for 1,000 epochs. The five fixed settings draw 512 assignments per epoch for 2,000 epochs. The upstream generator requires at least one free variable. We preserve repeat draws, the upstream symmetry breakers and the equivalent one-based all-interval encoding. Scoring checks proposed solutions against the original constraints, up to 2,000 steps.

Source SHA-256 for the attached manuscript is `a3a9edd7e6c40d3e687f748e9e518968c1067eaa6f8f5c81421871d699c30082`. [Table extraction](paper_targets.json) · [Training source](../../paper_full/neural.py) · [CPU solver](../../paper_full/baseline.py) · [Full validation](../../paper_full/confirm.py).

Checkpoints and raw logs stay on `snow.home.leo_boisvert`. The report uses the final worker summaries and the recorded job IDs.
