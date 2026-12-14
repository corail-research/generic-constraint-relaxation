# ConsFormer manuscript reproduction

> **Withdrawn for paper comparisons.** This study used hard initial assignments. Use the [verified soft-start evidence](soft_start/README.md) for the manuscript. The original results remain here for provenance.

All 240 models completed testing on December 14, 2026. The [results report](receipts/paper_full_v1/REPORT.md) compares the manuscript, earlier studies and five new seeds per setting. The [launch audit](receipts/paper_full_v1/launch_audit.json) covers the initial 12 H100 workers.

The YUL201 scheduler returned HTTP 500 during the final check. All 12 workers independently recorded exit code zero, 20 scored models per worker and matching job IDs. The [observation file](receipts/paper_full_v1/observation.json) preserves the scheduler errors alongside the verified worker records.

## Results

| Benchmark | Method | Manuscript | Reproduction, mean ± sample SD |
|---|---|---:|---:|
| Hard Sudoku | Gödel | 0.00% | 64.05 ± 3.19% |
| Hard Sudoku | Łukasiewicz NLL | 69.09% | 64.59 ± 2.21% |
| Five-color OOD | Product NLL | 48.22% | 47.20 ± 0.48% |
| Ten-color OOD | Product NLL | 15.97% | 15.68 ± 0.25% |
| Magic sequence, length 7 | Product NLL | 100.00% | 20.16 ± 13.97% |

These are selected comparisons. The full tables include 72 neural outcomes and 17 CP-SAT benchmarks. The hardware, assignment initialization and checkpoint rules are documented in the report. For 3×3 Nonograms, all 500 test draws also occurred in training. Treat performance on those draws as a measure of solving familiar inputs.

- [360 fresh split scores](receipts/paper_full_v1/new_per_seed.csv)
- [Schedule for 240 training runs](receipts/paper_full_v1/runs.csv) and [job IDs, release digests and remote paths](receipts/paper_full_v1/jobs.csv)
- [Comparison by task and split](receipts/paper_full_v1/comparison.csv) and [155 split scores from 105 previous runs](receipts/paper_full_v1/existing_per_seed.csv)
- [CP-SAT outcomes](receipts/paper_full_v1/cp_sat.csv), [input overlap](receipts/paper_full_v1/inputs.csv) and [constraint checks](receipts/paper_full_v1/constraints.csv)

## Verification

Run `python3 -B verify_snapshot.py` in this directory with Python 3.11 or later. This offline check validates coverage, hashes, job identity, score denominators, fresh and historical aggregates, worker outputs and repeated checkpoints. It requires no GPU or dataset access.

## Provenance

The remote releases contain the original ConsFormer and CPMpy fork revisions recorded in the [training plan](receipts/paper_full_v1/neural/plan.json). Each release archive is named `release.tar.gz` at its plan's remote base. The launch helper verifies its digest before extracting it. This snapshot includes the actual model, loss, data, evaluation and CPU audit drivers. The publisher references the local experiment workspace, EAI registry, earlier releases and their receipts. The attachment path is parameterized via `PAPER_TEX` in this copy. The local refresh stopped after verifying every worker’s final scores.

The original datasets, weights, raw outcomes, credentials and remote release bundles are excluded. The CPU audit that replaced the first failed check is recorded separately. Historical results never initialize a new model.
