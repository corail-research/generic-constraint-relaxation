# ConsFormer scaling and large MaxCut results

Verified on December 12, 2026 at 22:17 UTC on YUL201, account `snow.research.er`.

**Both five-size sweeps finished.** The 9M Lights Out model achieved the best observed solve rates on 5×5 and 7×7 boards. On MaxCut the 9.35M model with standard Łukasiewicz had the smallest mean gap to the best-known cuts on eight graphs with 3,000 to 10,000 vertices. Increasing model size did not consistently improve either task.

## MaxCut scaling across five model sizes

The two-seed pilot covered all 60 combinations of five widths, three methods, two loss reductions and seeds 1479 and 1480. Each model used four layers and three heads. The 24 single-H100 jobs finished 48 new trainings and replayed the 12 width-128 checkpoints for fixed-iteration scores. All 24 jobs succeeded and released their GPUs. An independent CPU job checked checkpoint selection, reloaded all 60 checkpoints and recomputed 480 timed cuts and 1,440 cuts at 1, 8 and 32 iterations.

The table reports the standard loss. For each seed, the percentage gap is 100 × (98,296 − sum of eight achieved cuts) / 98,296. Lower is better. Values are means ± sample standard deviations across the two seeds.

| Width | Trainable parameters | Gödel gap (%) | Łukasiewicz gap (%) | Product gap (%) |
|---:|---:|---:|---:|---:|
| 40 | 92,407 | 2.065 ± 0.407 | 1.928 ± 0.278 | 1.998 ± 0.258 |
| 72 | 295,351 | 1.977 ± 0.081 | 1.975 ± 0.123 | 1.895 ± 0.112 |
| 128 | 926,471 | 1.825 ± 0.169 | 1.840 ± 0.040 | 1.853 ± 0.047 |
| 232 | 3,030,391 | 2.011 ± 0.055 | 2.234 ± 0.013 | 1.930 ± 0.146 |
| 408 | 9,350,551 | 1.811 ± 0.120 | 1.747 ± 0.080 | 1.853 ± 0.008 |

The best two-seed result was **1.747 ± 0.080%**. For Łukasiewicz, increasing the width from 128 to 408 reduced the mean gap by 0.093 percentage points. The intermediate width of 232 had higher gaps than 128 for all three methods. Two seeds provide limited evidence for the size effect. Standard loss beat negative-log loss in all 15 paired comparisons of mean gaps. Negative-log gaps ranged from 32.396% to 32.856%.

On **G70** (10,000 vertices), Product at width 408 had the best mean cut of 9,094 ± 110.3 against 9,591, a 5.182% gap. Its two cuts were 9,172 and 9,016.

[Full pilot including NLL and fixed-iteration comparisons](../maxcut_widths_pilot_v2/REPORT.md) · [Individual graph data](../maxcut_widths_pilot_v2/per_graph.csv) · [Per-seed data](../maxcut_widths_pilot_v2/per_seed.csv) · [Audit receipt](../maxcut_widths_pilot_v2/audit_verified.json)

## Earlier five-seed MaxCut study at width 128

Only width 128 has five training seeds. The pilot above uses the first two of these seeds for its timed midpoint. The following table includes the additional three seeds. The numbers here overlap the pilot and should be kept separate when comparing widths.

Each of 30 width-128 models trained for 5,000 epochs on 9,000 graphs of 100 vertices. The earliest minimum validation loss on 1,000 separate graphs determined the checkpoint. Evaluation used 20 simultaneous starts and 180 seconds per graph on one H100. All 1,050 cuts on 35 graphs were independently checked against the saved partitions, including the 240 cuts below.

For each seed, the group gap is 100 × (98,296 − sum of eight achieved cuts) / 98,296. A lower gap is better. The table shows the mean and sample standard deviation over seeds 1479–1483. The last column uses the paired difference within each seed.

| Method | Standard gap (%) | Negative log gap (%) | Negative log − standard (pp) |
|---|---:|---:|---:|
| Gödel | **1.756 ± 0.135** | 32.531 ± 0.069 | +30.774 ± 0.104 |
| Łukasiewicz | 1.772 ± 0.069 | 32.368 ± 0.067 | +30.596 ± 0.067 |
| Product | 1.826 ± 0.070 | 32.348 ± 0.070 | +30.522 ± 0.064 |

The standard reduction gave lower mean gaps on all eight graphs for all three methods. The small differences among standard methods do not establish a clear winner. G70 had the largest standard gap. On that graph, Gödel had the highest mean cut, while Product with seed 1483 had the best individual cut at width 128 of 9,130 (4.807% gap).

### Standard reduction by graph

Each cell shows the mean cut and its percentage gap to the authors’ best-known reference. The [per-graph CSV](maxcut_by_graph.csv) includes the second reduction, both standard deviations and paired changes. [All seed-level cuts](../maxcut_standard_nll_v1/gset_per_graph.csv)

| Graph | Vertices | Best known | Gödel | Łukasiewicz | Product |
|---|---:|---:|---:|---:|---:|
| G48 | 3,000 | 6,000 | 6,000.0 (0.000%) | 6,000.0 (0.000%) | 6,000.0 (0.000%) |
| G49 | 3,000 | 6,000 | 6,000.0 (0.000%) | 6,000.0 (0.000%) | 6,000.0 (0.000%) |
| G50 | 3,000 | 5,880 | 5,840.0 (0.680%) | 5,843.2 (0.626%) | 5,836.4 (0.741%) |
| G55 | 5,000 | 10,299 | 10,058.2 (2.338%) | 10,057.0 (2.350%) | 10,042.8 (2.488%) |
| G58 | 5,000 | 19,293 | 19,046.0 (1.280%) | 19,054.2 (1.238%) | 19,047.0 (1.275%) |
| G60 | 7,000 | 14,188 | 13,838.2 (2.465%) | 13,837.4 (2.471%) | 13,819.4 (2.598%) |
| G63 | 7,000 | 27,045 | 26,706.8 (1.251%) | 26,702.6 (1.266%) | 26,684.8 (1.332%) |
| G70 | 10,000 | 9,591 | 9,080.6 (5.322%) | 9,059.6 (5.541%) | 9,070.8 (5.424%) |
| Sum | | 98,296 | 96,569.8 (1.756%) | 96,554.0 (1.772%) | 96,501.2 (1.826%) |

## Lights Out scaling

All 128 models completed 4,096 updates and both panels. Each configuration covers four methods, two reductions and two seeds. The first five rows give the size sweep. The last three vary depth or training-set size near 90M parameters. Each model trained on 5×5 boards and had 2,048 refinements per test board. Each panel has 2,048 boards.

To show the strongest observed result at each size, the table uses the method and loss with the highest two-seed mean 5×5 solve rate, then reports that same combination on 7×7. These are descriptive comparisons selected after scoring. For comparisons holding the loss fixed, see [all 64 combinations](lights_by_size.csv) and [individual seeds](../lights_scaling_900m_v3/per_seed.csv). The ± values are sample standard deviations across seeds 1479 and 1480.

| Trainable parameters | Width × layers | Method and reduction | 5×5 solved (%) | 7×7 solved (%) |
|---:|---:|---|---:|---:|
| 8,984,743 | 432 × 4 | Gödel standard | **1.563 ± 0.483** | **1.270 ± 0.138** |
| 28,091,239 | 624 × 6 | Łukasiewicz standard | 0.342 ± 0.483 | 0.098 ± 0.138 |
| 90,068,535 | 968 × 8 | Gödel standard | 0.635 ± 0.621 | 0.146 ± 0.207 |
| 285,719,815 | 1,408 × 12 | Dedicated NLL | 0.171 ± 0.242 | 0.000 ± 0.000 |
| 899,431,927 | 2,040 × 18 | Product NLL | 0.391 ± 0.483 | 0.049 ± 0.069 |
| 89,913,175 | 1,368 × 4 | Gödel NLL | 0.269 ± 0.311 | 0.000 ± 0.000 |
| 89,985,679 | 684 × 16 | Product standard* | 0.610 ± 0.863 | 0.220 ± 0.311 |
| 90,068,535, original data | 968 × 8 | Gödel standard | 0.610 ± 0.863 | 0.195 ± 0.276 |

*Gödel standard tied Product standard at 16 layers on 5×5 and scored 0.122 ± 0.173% on 7×7. The original dataset contained 32,768 boards. All other configurations used 131,072 distinct boards at the same training exposure.

**Optimization limits the interpretation.** The 9M Gödel standard models solved 25 and 39 native boards and 24 and 28 transfer boards. All 16 models at 899M selected update 64, the earliest eligible checkpoint. Between 96.4% and 99.9% of their updates had exactly zero gradient norm, and only one improved on its initial validation loss. These runs provide little evidence about how a well-optimized 899M model would perform.

## Verification of the earlier runs

The [CPU audit](../lights_v3_maxcut_v1_audit/REPORT.md) hashed every selected checkpoint, verified checkpoint selection, replayed 524,288 board assignments and recomputed 1,050 cuts from saved partitions. I matched the current scheduler records to those exact releases, compared the audited result digests with the saved summaries, recomputed the tables and checked the remote files still existed with modification times predating the audit. The 158 checkpoints in the earlier two studies total 110.54 GB and stayed on `snow.home.leo_boisvert`.

[Job IDs and releases](jobs.csv) · [Remote checkpoint inventory](remote_inventory.csv) · [Model parameter counts](constructor_counts.csv) · [Verification receipt](verified.json) · [Coverage checks](../../checks/scaling_coverage.py) · [Shape checks using PyTorch metadata only](../../checks/scaling_shapes.py)
