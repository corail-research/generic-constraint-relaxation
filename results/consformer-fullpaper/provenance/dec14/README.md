# Protocol map for the December 14 PDF

> **Protocol update.** Use the [soft-start evidence](../../soft_start/README.md) for paper comparisons. The historical matches below include 12 graph NLL means obtained with hard initialization. The December 13–14 study is excluded.

[Read the five-page map](protocol-map.pdf) or filter the [cell-by-cell evidence](results.csv). This edition uses `Generic_CSP_Transformer_Majeed_CPAIOR27.pdf` from Downloads, created December 14 at 08:34:36 EST. Its SHA-256 is `4431ec2a80e41ad0f8e8e60ddba0a9f779f32142fb75c00ff0576064c4188937`. The [earlier audit](../README.md) covers a different manuscript.

**A single protocol cannot be confirmed for this PDF.** The 72 neural means include 14 matches on mean and SD, 2 matches on mean where the PDF omits the SD, 5 disagreements and 51 cells without a comparable earlier five-seed record. Of the 17 CP-SAT means, four appear in a prior draft. None has an identified original solver log. The manuscript names no jobs or seeds. Numerical agreement identifies candidate experiments, including some common zeros and hundreds.

## Locating an individual result

The map follows the PDF order. Row and column numbers count data rows and columns from 1, excluding headers. All source CSV line numbers count the header as 1. The 102 positions include 89 percentages and 13 printed dashes. Blank fields indicate unavailable evidence.

| PDF location | CSV lines | Source of stated settings | Best evidence for the actual run |
|---|---|---|---|
| Table 3, Sudoku ID | 2, 8, 14, 20, 26, 32, 38, 44, 50 | Pages 12–14 and 21 | [Original ID scores](original_id.csv) from the two-split evaluation files. Validation losses do not establish ID solve rates for the other methods. |
| Table 3, Sudoku OOD | 3, 9, 15, 21, 27, 33, 39, 45, 51 | Pages 12–14 and 21 | [Earlier Sudoku table](https://github.com/corail-research/generic-consformer/blob/c13b2b0e20ff2f902432d01b15e9cba2c765c11e/results/sudoku-rrn/README.md) and [archived seed records](../../receipts/paper_full_v1/existing_per_seed.csv). Five methods differ. |
| Table 3, coloring | Columns 3–6 of each six-cell row | Pages 12–14 and 21 | NLL cells are on lines 40–43, 46–49 and 52–55. All match the December 11 export. The standard neural rows remain untraced. |
| Table 4, CP-SAT and Original | 56–79 | Pages 13–15 and 21–22 | Eleven solver means and thirteen dashes. No separate solver score for the second Social golfers column. |
| Table 4, Łukasiewicz and Product | 80–103 | Pages 13–15 and 21–22 | No identifiable original run table. The second column of both rows uses standard loss. |
| Supported constraints, page 15 | [controls.csv](controls.csv) | Section 5.2 | The December 8 test job and the [later 60 checks](../../receipts/paper_full_v1/constraints.csv) cover the same 20 names. |

The `pdf_` columns describe the printed cells and the manuscript’s protocol. The `earlier_` columns describe the archived comparison, even where it differs. The `separate_replay_` columns refer only to the independent December 13–14 experiment. Its data do not identify the original experiments. The candidate means and sample SDs use five unrounded percentages, displayed to two decimals.

## Which conclusions depend on the missing protocols?

- **Sudoku.** On RRN the paper gives NLL gains of 2.39 points for Product, 2.24 for Łukasiewicz and 63.40 for Gödel. Five of the eight earlier OOD means differ from those in the PDF. The archived Original ID and OOD counts come from the same files. Matching the ID ceiling does not identify the reported OOD result.
- **Graph coloring.** All 12 NLL values improve on the corresponding standard values in Table 3. Their source protocols cannot be paired. In particular, the matching five-color NLL jobs used three layers, 3,000 epochs and fixed iteration limits. Appendix A specifies four layers, 5,000 epochs and a time budget. Dedicated and Product share identical standard scores by the caption’s account.
- **Additional CSPs.** Across the 11 NLL columns, Product has five higher means, Łukasiewicz has five and one is tied. On Social golfers, switching to NLL changes Product from 100% to 0.2% and Łukasiewicz from 1.2% to 9.2%. The PDF gives no corresponding seed variation or stopping epochs. These are arithmetic comparisons of the printed table.
- **Solver and support claims.** The four graph solver percentages appear in the November 29 Overleaf source, lines 880–885, and the December 8 PDF, Table 3b. Those drafts do not establish repeated zero SDs. The support tests check discrete feasibility on individual constraint examples, independently of training.

## Protocol evidence on the experiment laptop

Paths below are relative to the experiment workspace. The release archives were checked against the digests recorded in the [training plan](../../receipts/paper_full_v1/neural/plan.json). The `sudoku_run_lines` and `nll_run_lines` columns index the indicated `earlier_records` file in ascending seed order. For Original ID they index the recovered local CSV. Product NLL Sudoku has identical checkpoints across both earlier releases and contributes five seeds.

| Source | Relevant file or lines |
|---|---|
| December 9 Sudoku | `receipts/sudoku_satnet_select_5x6/source/worker.py` lines 64–132 and 136–200, plus `settings.json`. Each Original evaluation has two rows. The summary kept only RRN. Five checksummed SATNet rows were recovered for this audit. |
| December 10 NLL Sudoku | `receipts/neglog_sudoku_gc_v1/source/worker.py` lines 136–200. The runner turns on log loss and stages RRN after locking the checkpoint. |
| December 10 NLL graph | `receipts/neglog_sudoku_gc_v1/source/color.py` lines 45–61, 96–124 and 128–226. The fork uses hard assignment, masked attention, fixed-step evaluation and earliest minimum validation loss. |
| December 11 export | `outputs/consformer-loss-uncertainty-20261211/seed_uncertainty.csv`. The `export_lines` column maps to these rows. |
| December 8 checks | `receipts/retry1/controls/controls_results.json`, job `d8bff43e-824e-40bb-bfc0-204f05c885d9`. |
| Separate reproduction | [Frozen plan](../../receipts/paper_full_v1/neural/plan.json), [per-seed scores](../../receipts/paper_full_v1/new_per_seed.csv), [CP-SAT](../../receipts/paper_full_v1/cp_sat.csv) and [input overlap](../../receipts/paper_full_v1/inputs.csv). |

Run `python3 -B map_pdf.py --workspace ../../../../..` here to check the PDF and local releases. Omit the workspace option for a checkout with only the published records. The script uses Poppler’s `pdftotext` and accepts `--pdf PATH`. Add `--write` to regenerate the two CSVs. Run `python3 -B report.py` with ReportLab to typeset the map. The optional `check_original.py ../../../../..` checks the five remote score files with EAI access. It checks sizes, hashes and paired RRN counts and retains a small summary.
