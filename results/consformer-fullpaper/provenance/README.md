# Which results can be traced to one experimental protocol?

> **Protocol update.** The [soft-start evidence](../soft_start/README.md) supersedes the December 13–14 study for the paper.

> For the December 14 PDF from Downloads, see the [PDF protocol map](dec14/README.md). The audit below covers the earlier pasted TeX and its original evidence set.

**The pasted manuscript cannot be certified as one experiment.** Earlier run records cover 20 of the 70 reported neural means. Fifteen match the printed means and five differ. The remaining 50 have no comparable five-seed record in the earlier evidence reviewed. A matching aggregate establishes numerical agreement. Only a link from the manuscript to the exact runs would establish authorship of that cell.

The [cell map](paper_map.csv) traces every result in Tables 3 and 4. The [single-study tables](TABLES.md) use only the December 13–14 run series and its paired CP-SAT references. Historical scores never fill a missing cell in those tables. The original draft and recorded scores are unchanged.

## Evidence for the manuscript

The attachment contains 89 distinct cells, comprising 72 neural cells and 17 CP-SAT references. The second Social golfers column reuses the same solver reference. Of 70 printed neural means, 22 include a numeric SD. The two missing means are Sudoku ID Gödel with and without NLL.

| Evidence before the full rerun | Cells | What the evidence covers |
|---|---:|---|
| Mean and SD match at two decimals | 13 | All 12 graph NLL cells and standard Gödel on RRN. Zero on RRN has limited identifying power. |
| Mean matches, SD missing in the draft | 2 | RRN Łukasiewicz NLL and Gödel NLL |
| Earlier runs give different values | 5 | The other five RRN entries below |
| Earlier draft only | 20 | Four Sudoku ID values of 100, twelve standard graph values and four graph OR-Tools references |
| No comparable earlier record found | 47 | Two Sudoku ID neural cells, two Sudoku CP-SAT cells, eight graph baseline cells and all 35 cells of Table 4 |
| Missing paper mean | 2 | Both Gödel Sudoku ID cells |

### Hard Sudoku

All eight methods have a five-seed comparison. The [December 9 table](https://github.com/corail-research/generic-consformer/blob/c13b2b0e20ff2f902432d01b15e9cba2c765c11e/results/sudoku-rrn/README.md#L5-L12) reports the five standard methods and Product NLL. The December 11 export also covers the other two NLL methods. See [the archived counts](https://github.com/corail-research/generic-consformer/blob/07731c2e42aca0fd0b6edfabcf163438d14fe06a/results/consformer-fullpaper/receipts/paper_full_v1/existing_per_seed.csv) for the seeds, paths, selected epochs, job IDs and hashes.

| Method | Paper % | Earlier run mean ± sample SD | December 11 CSV line | Finding |
|---|---:|---:|---:|---|
| Original | 62.76 ± 1.83 | 62.46 ± 1.71 | 5 | Differs |
| Dedicated | 63.28 ± 3.40 | 63.88 ± 3.23 | 2 | Differs |
| Product | 66.56 ± 0.49 | 66.54 ± 0.43 | 14 | Differs |
| Łukasiewicz | 66.85 ± 1.60 | 67.19 ± 1.57 | 11 | Differs |
| Gödel | 0.00 ± 0.00 | 0.00 ± 0.00 | 8 | Matches |
| Product NLL | 68.95 ± 0.66 | 69.08 ± 0.65 | 15, 17 | Differs. The two sets of run records have the same five checkpoint hashes. |
| Łukasiewicz NLL | 69.09 ± … | 69.09 ± 1.03 | 12 | Mean matches |
| Gödel NLL | 63.40 ± … | 63.40 ± 3.05 | 9 | Mean matches |

The earlier campaigns used soft Sudoku initialization, 9,000 SATNet training boards, 1,000 SATNet selection boards and 18,000 RRN boards for final scoring. The native [December 9 entry point](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/main.py#L43-L131) instead passes the RRN test set to validation. The incomplete run series using that selection rule cannot supply five seeds per method. No specific setting can be inferred from a numerical gap alone.

The current discussion at lines 984–986 still reports 49.41–50.23% and 44.79%. Those values trace to December 8, page 15, Table 3a. The current Table 3 gives different values for every one of those five OOD methods.

### Graph coloring

| Source | 5 colors ID | 5 colors OOD | 10 colors ID | 10 colors OOD |
|---|---:|---:|---:|---:|
| Product, older draft | 76.25 | 38.17 | 50.17 | 10.92 |
| Łukasiewicz, older draft | 33.50 | 0 | 0 | 0 |
| Gödel, older draft | 54.25 | 3.58 | 0 | 0 |
| OR-Tools, older draft | 83.08 | 57.17 | 53.58 | 11.17 |
| Product NLL, December 11 | 81.15 ± 0.61 | 48.22 ± 1.17 | 53.90 ± 0.04 | 15.97 ± 0.28 |
| Łukasiewicz NLL, December 11 | 80.60 ± 0.26 | 48.05 ± 0.70 | 53.92 ± 0.00 | 15.72 ± 0.18 |
| Gödel NLL, December 11 | 80.38 ± 0.59 | 47.45 ± 0.53 | 53.88 ± 0.07 | 15.50 ± 0.23 |

These numbers all appear in the current draft. The November 29 and December 8 tables have no separate Dedicated row. The new Dedicated row repeats Product. The older Original row is absent or blank. The December 11 Original and Dedicated graph runs used NLL, so they cannot establish either standard baseline. The December 8 draft describes three layers and 3,000 epochs for five colors. The earlier NLL records confirm that setting and a fixed iteration cap. The current draft specifies four layers and 5,000 epochs. Both historical sources could have used the same depth. Their common training and selection protocol remains unverified.

### Additional CSPs and correctness

The December 8 Table 4 is a preliminary, 100-trial best-model table without method-specific provenance. Its numbers cannot substantiate the new 500-trial per-method results. The [later per-seed records](../receipts/paper_full_v1/new_per_seed.csv) supply all 24 neural cells, and the [solver records](../receipts/paper_full_v1/phase2_cpsat.json) supply the 11 references. For example, Product NLL on length-seven Magic sequence changes from 100% in the manuscript to 20.16 ± 13.97% in this study.

The separate claim about 20 supported global constraints and functions maps to [60 checks](../receipts/paper_full_v1/constraints.csv), one per constraint and relaxation. The checks use hard assignments and sampled invalid assignments. They measure constraint correctness separately from neural solve rates.

## What the single-study tables establish

The frozen [plan](../receipts/paper_full_v1/neural/plan.json) and [job records](../receipts/paper_full_v1/jobs.csv) cover 48 settings × 5 seeds. The audit matched all 240 remote result digests, actual case configurations, job identifiers, scores and selected epochs with the archived records. Training fingerprints match within all 14 task and size combinations. Test fingerprints match the CP-SAT references. The [runtime checks](runtime_checks.csv) retain only the metadata needed to verify these comparisons.

- **Common settings.** One training release, H100 GPUs, PyTorch 2.5.1+cu124, seeds 1479–1483, width 128, three heads, batch size 512, AdamW at 0.0001, dropout 0.1 and hard one-hot initialization. The [runner](../paper_full/neural.py) uses both existing model classes. The original implementation is a separate comparator. The fork has one additional [domain weight](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/embeddings.py#L111-L140) that is inactive in phase one.
- **Phase one.** All 120 traces select the earliest minimum of 500 validation losses measured every ten epochs with ten refinements. The 1,000 Sudoku ID puzzles have exactly the same fingerprint as the checkpoint selection set. Graph runs use a fixed 8,500/500 training and validation split, with separate ID and OOD tests. Sudoku uses seven layers, 5,000 epochs and a 2,000-step cap. Coloring uses four or seven layers, 5,000 epochs and 2,300 or 1,450 steps. The [phase-one objective](../paper_full/phase1.py#L80-L96) uses absolute count errors for Dedicated Sudoku. The [native code](https://github.com/corail-research/generic-consformer/blob/f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/model/criterion.py#L92-L95) uses squared errors. Standard graph Dedicated and Product have identical selected checkpoint hashes in all ten matched pairs.
- **Phase two.** All 120 runs use the final checkpoint. Grids train for 1,000 epochs and fixed CSPs for 2,000. All use a 2,000-step evaluation cap. [Phase-two scoring](../paper_full/phase2.py#L95-L125) checks accepted assignments against CPMpy. The NLL setting applies to primitive violations. Dedicated global terms retain their original form.
- **CP-SAT.** All 17 references used OR-Tools 9.14.6206 with six workers and ten seconds per instance. Phase one ran remotely and phase two on macOS. Hardware differs across phases. Infeasible and unknown outcomes remain in the denominator. Use these as difficulty references.
- **Limits on interpretation.** Of 72 neural cells, 48 cover separate test splits or grids with no detected input overlap. Eight use Sudoku selection data. Twelve measure repeated trials on fixed CSPs. Four involve overlapping Nonogram inputs. The [input audit](../receipts/paper_full_v1/inputs.csv) records the counts. Only the first 48 belong in the main comparison of test performance on separate data.

The later series demonstrates consistent settings within each task and size, with explicit phase-specific rules. It does not establish that the historical paper used those settings or that running the native entry point reproduces this series. The audit verified metadata and results without retraining or downloading weights.

## Source register and verification

- The November 29 `CPAIOR_2027_LNCS_Overleaf/main.tex` and the TeX file in both local Overleaf archives have SHA-256 `d9bf0ddfd8dbcaef1f790a0602402125946b427216bd7866f99b0f709a843c0a`. See lines 869–885.
- The December 8 `Generic_CSP_Transformer_Majeed_CPAIOR27 (1).pdf` has SHA-256 `70d2d2abce133354ecfe1073070a10607686b05b613d607ff513ee3de487d5da`. Table 3 is on page 15. The two earlier drafts are transcribed in the map for comparison.
- The December 11 `outputs/consformer-loss-uncertainty-20261211/seed_uncertainty.csv` has SHA-256 `05add4b38803873a8eaf755bbf39aeaad40671b24bf3f584937882e5bbacce86`. Its 21 relevant rows include one repeated cohort. Their 105 split scores were checked against [the historical records](../receipts/paper_full_v1/existing_per_seed.csv). The latter also include 50 split scores for baselines with different objectives.
- The [paper targets](../receipts/paper_full_v1/paper_targets.json) and [comparison CSV](../receipts/paper_full_v1/comparison.csv) contain a transcription of the supplied paper. These paper columns cannot independently validate a score. Commits `07731c2` and `a339aef` share identical paper targets, prior results and training plan.
- The search covered the 14 repository branches visible on December 14, 272 reachable commits, local manuscript versions, run summaries and result exports. Missing records may exist outside these sources.

CSV line numbers count the header as line 1. The two earlier study line columns index `existing_per_seed.csv`. The current line column indexes `new_per_seed.csv` or `cp_sat.csv`. Each line list and solved-count list follows ascending seed order. A blank denotes missing evidence. A numeric zero denotes a measurement.

Run `python3 -B provenance/build.py` from the full-paper directory for offline verification. Add `--tex PATH --archive PATH` to check the original attachment and December 11 CSV. Use `--write` to regenerate the map and tables. With authorized EAI access, `python3 -B provenance/check_remote.py` rechecks the small result and selection records and regenerates the runtime checks. It never requests weights or datasets.
