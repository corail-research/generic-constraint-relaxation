# Evidence for the paper under soft initialization

**Use soft initial assignments for free variables during training, checkpoint selection and final evaluation.** The decision applies to all neural methods. For the CPMpy fork, set `hard_random_init=False`. The [assignment function](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/solvers.py#L7-L17) returns `softmax(rand_like(x) + domain_mask)`. Fixed clues keep their assigned values. The solver still checks discrete solutions.

[All 102 PDF positions](cells.csv) · [Archived configurations and scores](records.csv) · [Paired RRN differences](paired.csv)

## Table 3, Sudoku

We found comparable soft-start scores for nine of the 72 neural means in the December 14 PDF. These records establish what the archived code achieved. The PDF gives no run IDs to establish which runs the authors used.

| Method | RRN in PDF, % | Archived RRN, mean ± sample SD, % | December 11 export line |
|---|---:|---:|---:|
| Original | 62.76 | 62.46 ± 1.71 | 5 |
| Dedicated | 63.28 | 63.88 ± 3.23 | 2 |
| Product | 66.56 | 66.54 ± 0.43 | 14 |
| Łukasiewicz | 66.85 | 67.19 ± 1.57 | 11 |
| Gödel | 0.00 | 0.00 ± 0.00 | 8 |
| Product NLL | 68.95 | 69.08 ± 0.65 | 17, repeated on 15 |
| Łukasiewicz NLL | 69.09 | 69.09 ± 1.03 | 12 |
| Gödel NLL | 63.40 | 63.40 ± 3.05 | 9 |

The ninth score is [Original on SATNet](../provenance/dec14/original_id.csv), 100.00 ± 0.00%. SATNet also served for checkpoint selection. This and standard Gödel on RRN match the PDF on mean and SD. Two NLL means match where the PDF leaves the SD blank. Five RRN results differ.

| RRN comparison | NLL minus standard, mean ± paired SD in points | Seeds favoring NLL | Evidence |
|---|---:|---:|---|
| Product | +2.54 ± 0.73 | 5/5 | Both arms from December 9 |
| Łukasiewicz | +1.91 ± 1.76 | 4/5 | December 9 standard and December 10 NLL |
| Gödel | +63.40 ± 3.05 | 5/5 | December 9 standard and December 10 NLL |

The two releases use the same Sudoku settings, data manifest, trainer and solver. The December 10 worker enables log loss. The changed dedicated AllDifferent loss is outside the decomposed inequality path used by these three methods. The Product NLL repeat has the same checkpoint hash, selected epoch and solved count at each seed, so each seed contributes once. Only Product directly compares both losses in a single release.

### Protocol and sources

- The [fork's five Sudoku settings](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/main.py#L43-L80) explicitly disable hard initialization. The [trainer](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/trainer.py#L179-L190) and [solver](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/solvers/consformer.py#L542-L551) both apply the setting to free variables. The [upstream trainer and evaluator](https://github.com/khalil-research/ConsFormer/blob/1479d0e1c01666d5ed395e0071a367aca536788c/consformer/trainer.py#L56-L192) initialize free values using softmax over random numbers.
- Both releases train for 5,000 epochs on 9,000 SATNet boards. Each selects the earliest minimum of its own validation loss on 1,000 SATNet boards, checked every ten epochs using ten refinements. Each selected checkpoint gets one trajectory per board on 18,000 RRN puzzles, capped at 2,000 refinements. Seeds are 1479–1483. The archived worker stages RRN only after selection. The unmodified branch entry point would pass the OOD split to validation when run with its default problem pair.
- The [December 9 results](https://github.com/corail-research/generic-consformer/blob/c13b2b0e20ff2f902432d01b15e9cba2c765c11e/results/sudoku-rrn/results.json) contain 30 runs. The December 10 release contributes ten additional checkpoints and five Product repeats. The line numbers above reference `outputs/consformer-loss-uncertainty-20261211/seed_uncertainty.csv` on the experiment laptop. All CSV line numbers count the header as line 1.

## Remaining 63 neural cells

| PDF location | Missing soft estimates | What would resolve the gap |
|---|---:|---|
| Table 3, Sudoku ID | 7 | Recover ID solve rates or score the existing 35 selected checkpoints on SATNet. Validation losses alone cannot recover solve rates. |
| Table 3, graph coloring | 32 | Identify soft training and evaluation records for all methods. The archived December 10 graph runner forced one-hot starts for the fork in both phases. Its 12 matching NLL scores are excluded. The upstream graph arm in that release used a different loss than the printed Original row. |
| Table 4 | 24 | Locate matching configuration and score records for the additional CSPs. Only Social golfers has both losses in this table. |

These counts cover neural estimates only. The 17 CP-SAT references are unaffected by neural initialization. The PDF also prints 13 dashes. The [historical map](../provenance/dec14/results.csv) keeps candidate sources, including ineligible ones, for provenance.

## Verification

Run `python3 -B audit.py --pdf /path/to/Generic_CSP_Transformer_Majeed_CPAIOR27.pdf` here with Poppler installed. It extracts Tables 3 and 4 from the hash-checked PDF, verifies both historical record files and rebuilds the comparisons from integer counts. Add `--write` to regenerate the two tables. The only score inputs are the December 9–10 records and the five corresponding Original ID rows.

With the experiment workspace and EAI access, `python3 -B collect.py ../../../..` rechecks the release hashes, saved configurations, scores, job IDs, Git result file and dated export. It checks remote sizes before reading 90 small JSON files and removes temporary copies. No model weights or datasets are required.
