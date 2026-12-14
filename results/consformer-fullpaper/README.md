# ConsFormer manuscript reproduction

This is the launch snapshot for the December 13, 2026 campaign. The [comparison report](receipts/paper_full_v1/REPORT.md) separates paper targets, earlier studies and new observations. The [launch audit](receipts/paper_full_v1/launch_audit.json) confirms real training steps on 12 H100 workers. The snapshot precedes any fresh neural model finishing evaluation.

- [Schedule for 240 training runs](receipts/paper_full_v1/runs.csv) and [job IDs, release digests and remote paths](receipts/paper_full_v1/jobs.csv)
- [Comparison by task and split](receipts/paper_full_v1/comparison.csv) and [155 split scores from 105 previous runs](receipts/paper_full_v1/existing_per_seed.csv)
- [CP-SAT outcomes](receipts/paper_full_v1/cp_sat.csv), [input overlap](receipts/paper_full_v1/inputs.csv) and [constraint checks](receipts/paper_full_v1/constraints.csv)

## Verification

Run `python3 -B verify_snapshot.py` in this directory with Python 3.11 or later. This offline check validates coverage, hashes, job identity, score denominators, historical aggregates and repeated checkpoints. It requires no GPU or dataset access.

## Provenance

The remote releases contain the original ConsFormer and CPMpy fork revisions recorded in the [training plan](receipts/paper_full_v1/neural/plan.json). Each release archive is named `release.tar.gz` at its plan's remote base. The launch helper verifies its digest before extracting it. This snapshot includes the actual model, loss, data, evaluation and CPU audit drivers. The publisher references the local experiment workspace, EAI registry, earlier releases and their receipts. The attachment path is parameterized via `PAPER_TEX` in this copy. The Mac scheduler refreshes the live workspace report. This Git snapshot stays fixed at the recorded time.

The original datasets, weights, raw outcomes, credentials and remote release bundles are excluded. The CPU audit that replaced the first failed check is recorded separately. Historical results never initialize a new model.
