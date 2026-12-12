# Lights Out scaling study

Complete.

Updated 2026-12-12T00:15:47+00:00. 128/128 models have both test scores.

The scaling study runs independently of MaxCut. CPU checks and one H100 benchmark at the smallest and largest sizes precede 32 single-H100 jobs. Each job trains and scores four models. Submitted jobs run independently on EAI. The Mac refreshes this table while awake, logged in and connected.

[Study design](../../lights_scaling/PROTOCOL.md) · [Full configuration](source/config.json) · [Per-seed scores](per_seed.csv) · [Means, sample SD and paired changes](summary.csv) · [Job receipts](observation.json)

## Training diagnostics

The table counts updates with an exactly zero gradient norm before clipping. Each entry averages the per-model percentages for the completed runs of that size and loss. The per-seed file records validation loss at initialization and for the selected checkpoint.

| Configuration | Loss | Runs | Zero-gradient updates (%) |
|---|---|---:|---:|
| small | standard | 8 | 59.69 ± 34.39 |
| small | nll | 8 | 0.00 ± 0.00 |
| medium | standard | 8 | 93.48 ± 5.26 |
| medium | nll | 8 | 0.00 ± 0.00 |
| midpoint | standard | 8 | 96.34 ± 2.59 |
| midpoint | nll | 8 | 48.10 ± 51.43 |
| large | standard | 8 | 99.09 ± 0.78 |
| large | nll | 8 | 60.58 ± 50.20 |
| largest | standard | 8 | 99.82 ± 0.07 |
| largest | nll | 8 | 98.79 ± 1.13 |
| shallow | standard | 8 | 98.13 ± 0.94 |
| shallow | nll | 8 | 35.95 ± 49.65 |
| deep | standard | 8 | 95.49 ± 9.06 |
| deep | nll | 8 | 48.70 ± 52.08 |
| original_data | standard | 8 | 96.06 ± 3.68 |
| original_data | nll | 8 | 36.19 ± 49.95 |

Spread is the sample standard deviation across methods and seeds in that row.

## Workers

0 running · 0 queued · 32 finished · 0 other states. [H100 benchmark](benchmark_results.json) · [Run manifest](plan.json)

0 distinct H100s have passed the gradient check in currently running jobs. 0 workers report training updates and 0 report scoring progress. Zero-gradient counts cover the current model through its last reported update.

[Gradient counts for the first 64 updates on each worker](STARTUP.md)

| Worker | Scheduler | Latest stage | Update or boards | Zero-gradient steps | Job ID |
|---|---|---|---:|---:|---|
| lane1 | SUCCEEDED | scored_shallow_dedicated_standard_1479 | — | — | eecc5558-101b-42d3-94a7-ecb85bf2b923 |
| lane2 | SUCCEEDED | scored_shallow_dedicated_nll_1479 | — | — | 8a9ed246-5d4a-4434-a129-f4700d40d3d8 |
| lane3 | SUCCEEDED | scored_shallow_godel_standard_1479 | — | — | 7a9fc04a-7b0d-41c7-a03c-ff6fb5ac65e5 |
| lane4 | SUCCEEDED | scored_shallow_godel_nll_1479 | — | — | 4d2ef426-3ab0-40f3-b97c-5d698e1cea6c |
| lane5 | SUCCEEDED | scored_shallow_lukasiewicz_standard_1479 | — | — | f0c51b45-5b17-4e45-8404-d7508f20af4e |
| lane6 | SUCCEEDED | scored_shallow_lukasiewicz_nll_1479 | — | — | 6bc8f497-4cc6-4f08-871a-a0c66d0d1388 |
| lane7 | SUCCEEDED | scored_shallow_product_standard_1479 | — | — | 91b766cf-50b0-462d-8a33-752730fbad45 |
| lane8 | SUCCEEDED | scored_shallow_product_nll_1479 | — | — | 14e103d2-12fc-428a-9654-39a2d35f8bae |
| lane9 | SUCCEEDED | scored_shallow_dedicated_standard_1480 | — | — | 8a377c5c-c521-42d0-99df-3906cb748eb5 |
| lane10 | SUCCEEDED | scored_shallow_dedicated_nll_1480 | — | — | f7844d3d-9896-40b1-a7ea-c86a2eb31e23 |
| lane11 | SUCCEEDED | scored_shallow_godel_standard_1480 | — | — | b875edbd-4455-4213-9b2a-f9fce55b676a |
| lane12 | SUCCEEDED | scored_shallow_godel_nll_1480 | — | — | b29f2b0f-1675-440f-826b-0fee8859995e |
| lane13 | SUCCEEDED | scored_shallow_lukasiewicz_standard_1480 | — | — | b7ce08c7-eded-4b33-adc7-e48bd359bb5b |
| lane14 | SUCCEEDED | scored_shallow_lukasiewicz_nll_1480 | — | — | 8b987479-71d4-4ffe-beb2-208b1f49c60e |
| lane15 | SUCCEEDED | scored_shallow_product_standard_1480 | — | — | ebb180b2-a132-4b67-99db-43532cea4aba |
| lane16 | SUCCEEDED | scored_shallow_product_nll_1480 | — | — | 6b32576f-e13a-4a40-85ec-89c1418a3317 |
| lane17 | SUCCEEDED | scored_original_data_dedicated_standard_1479 | — | — | d366e503-80c8-4d15-b9ea-8582045c18fe |
| lane18 | SUCCEEDED | scored_original_data_dedicated_nll_1479 | — | — | aadbab2e-705b-49b5-a9ed-8f81c34f112f |
| lane19 | SUCCEEDED | scored_original_data_godel_standard_1479 | — | — | d8239f66-300d-45b1-8c3d-57ce5ced8bd6 |
| lane20 | SUCCEEDED | scored_original_data_godel_nll_1479 | — | — | c1792764-f821-49d7-b8d0-958698c1f6ef |
| lane21 | SUCCEEDED | scored_original_data_lukasiewicz_standard_1479 | — | — | 5d66c6ee-02cd-434a-a6b5-746829638f6c |
| lane22 | SUCCEEDED | scored_original_data_lukasiewicz_nll_1479 | — | — | 29eff4be-1dc6-4b3b-bbe7-677b612cf138 |
| lane23 | SUCCEEDED | scored_original_data_product_standard_1479 | — | — | 30eb8d78-3074-4577-8888-e77243c672c8 |
| lane24 | SUCCEEDED | scored_original_data_product_nll_1479 | — | — | 5a55effc-411c-46cf-92ef-482a9404d0c4 |
| lane25 | SUCCEEDED | scored_original_data_dedicated_standard_1480 | — | — | 1c974e46-e0ab-44a0-bc71-5e1b9e0119f8 |
| lane26 | SUCCEEDED | scored_original_data_dedicated_nll_1480 | — | — | 391ebac7-ce0b-4ae0-b9a1-7566bc034735 |
| lane27 | SUCCEEDED | scored_original_data_godel_standard_1480 | — | — | 19afe214-4e09-426f-8d01-f3b23cecf6ca |
| lane28 | SUCCEEDED | scored_original_data_godel_nll_1480 | — | — | 855f2c51-74b7-4e0f-aec1-383edeb86171 |
| lane29 | SUCCEEDED | scored_original_data_lukasiewicz_standard_1480 | — | — | e60b3c9e-35fb-4360-9613-76f4dcc86aa1 |
| lane30 | SUCCEEDED | scored_original_data_lukasiewicz_nll_1480 | — | — | 717b1016-0e46-4bd4-abad-c7c1956ce611 |
| lane31 | SUCCEEDED | scored_original_data_product_standard_1480 | — | — | aed40d79-dbd8-404c-91fa-bed1ef839bfb |
| lane32 | SUCCEEDED | scored_original_data_product_nll_1480 | — | — | 3c1c6a02-ba1f-4cf6-895b-e69bf47f205b |

## 5×5 held-out puzzles

Each row reports the mean and sample SD across completed seeds. A single seed has no SD estimate. Fewer remaining errors is better.

| Configuration | Method | Loss | Seeds | Solved (%) | Best remaining lamp errors |
|---|---|---|---:|---:|---:|
| small | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 10.322 ± 0.188 |
| small | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 4.207 ± 0.012 |
| largest | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| largest | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 10.401 ± 0.120 |
| medium | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 9.952 ± 0.755 |
| medium | Dedicated parity | nll | 2 | 0.024 ± 0.035 | 4.231 ± 0.033 |
| shallow | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| shallow | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 4.234 ± 0.005 |
| small | Gödel | standard | 2 | 1.562 ± 0.483 | 5.418 ± 0.539 |
| small | Gödel | nll | 2 | 0.000 ± 0.000 | 4.239 ± 0.021 |
| largest | Gödel | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| largest | Gödel | nll | 2 | 0.000 ± 0.000 | 10.401 ± 0.120 |
| medium | Gödel | standard | 2 | 0.000 ± 0.000 | 10.392 ± 0.046 |
| medium | Gödel | nll | 2 | 0.024 ± 0.035 | 4.233 ± 0.007 |
| shallow | Gödel | standard | 2 | 0.000 ± 0.000 | 10.371 ± 0.061 |
| shallow | Gödel | nll | 2 | 0.269 ± 0.311 | 5.413 ± 1.709 |
| small | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 7.219 ± 4.183 |
| small | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 4.237 ± 0.010 |
| largest | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| largest | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 10.401 ± 0.120 |
| medium | Łukasiewicz | standard | 2 | 0.342 ± 0.483 | 9.146 ± 3.500 |
| medium | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 4.243 ± 0.005 |
| shallow | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 10.454 ± 0.045 |
| shallow | Łukasiewicz | nll | 2 | 0.049 ± 0.069 | 5.494 ± 1.743 |
| small | Product | standard | 2 | 0.024 ± 0.035 | 7.300 ± 4.330 |
| small | Product | nll | 2 | 0.000 ± 0.000 | 4.183 ± 0.037 |
| largest | Product | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| largest | Product | nll | 2 | 0.391 ± 0.483 | 4.647 ± 0.608 |
| medium | Product | standard | 2 | 0.000 ± 0.000 | 10.453 ± 0.043 |
| medium | Product | nll | 2 | 0.000 ± 0.000 | 4.211 ± 0.028 |
| shallow | Product | standard | 2 | 0.000 ± 0.000 | 10.393 ± 0.045 |
| shallow | Product | nll | 2 | 0.000 ± 0.000 | 4.231 ± 0.017 |
| midpoint | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 10.393 ± 0.045 |
| midpoint | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 4.227 ± 0.003 |
| large | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 7.332 ± 4.374 |
| large | Dedicated parity | nll | 2 | 0.171 ± 0.242 | 4.124 ± 0.167 |
| deep | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| deep | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 4.204 ± 0.004 |
| original_data | Dedicated parity | standard | 2 | 0.317 ± 0.449 | 8.430 ± 2.667 |
| original_data | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 4.229 ± 0.010 |
| midpoint | Gödel | standard | 2 | 0.635 ± 0.621 | 6.689 ± 1.146 |
| midpoint | Gödel | nll | 2 | 0.171 ± 0.242 | 4.736 ± 0.680 |
| large | Gödel | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| large | Gödel | nll | 2 | 0.146 ± 0.207 | 7.316 ± 4.396 |
| deep | Gödel | standard | 2 | 0.610 ± 0.863 | 7.706 ± 3.845 |
| deep | Gödel | nll | 2 | 0.000 ± 0.000 | 10.401 ± 0.120 |
| original_data | Gödel | standard | 2 | 0.610 ± 0.863 | 7.905 ± 3.650 |
| original_data | Gödel | nll | 2 | 0.073 ± 0.035 | 5.881 ± 2.340 |
| midpoint | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 10.393 ± 0.045 |
| midpoint | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 4.798 ± 0.307 |
| large | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 10.401 ± 0.120 |
| large | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 7.334 ± 4.370 |
| deep | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 7.358 ± 4.424 |
| deep | Łukasiewicz | nll | 2 | 0.073 ± 0.104 | 4.696 ± 0.265 |
| original_data | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 10.455 ± 0.044 |
| original_data | Łukasiewicz | nll | 2 | 0.024 ± 0.035 | 5.725 ± 0.678 |
| midpoint | Product | standard | 2 | 0.000 ± 0.000 | 10.393 ± 0.045 |
| midpoint | Product | nll | 2 | 0.000 ± 0.000 | 4.231 ± 0.019 |
| large | Product | standard | 2 | 0.000 ± 0.000 | 7.314 ± 4.309 |
| large | Product | nll | 2 | 0.000 ± 0.000 | 4.228 ± 0.007 |
| deep | Product | standard | 2 | 0.610 ± 0.863 | 7.948 ± 3.589 |
| deep | Product | nll | 2 | 0.000 ± 0.000 | 4.238 ± 0.016 |
| original_data | Product | standard | 2 | 0.024 ± 0.035 | 10.149 ± 3.127 |
| original_data | Product | nll | 2 | 0.000 ± 0.000 | 4.242 ± 0.006 |

## 7×7 transfer

Each row reports the mean and sample SD across completed seeds. A single seed has no SD estimate. Fewer remaining errors is better.

| Configuration | Method | Loss | Seeds | Solved (%) | Best remaining lamp errors |
|---|---|---|---:|---:|---:|
| small | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 21.286 ± 0.130 |
| small | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.651 ± 0.003 |
| largest | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| largest | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 21.116 ± 0.472 |
| medium | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 20.749 ± 0.991 |
| medium | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.697 ± 0.025 |
| shallow | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| shallow | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.669 ± 0.001 |
| small | Gödel | standard | 2 | 1.270 ± 0.138 | 9.107 ± 0.420 |
| small | Gödel | nll | 2 | 0.000 ± 0.000 | 12.696 ± 0.031 |
| largest | Gödel | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| largest | Gödel | nll | 2 | 0.000 ± 0.000 | 21.116 ± 0.472 |
| medium | Gödel | standard | 2 | 0.000 ± 0.000 | 21.126 ± 0.457 |
| medium | Gödel | nll | 2 | 0.000 ± 0.000 | 12.703 ± 0.006 |
| shallow | Gödel | standard | 2 | 0.000 ± 0.000 | 21.066 ± 0.443 |
| shallow | Gödel | nll | 2 | 0.000 ± 0.000 | 14.130 ± 2.601 |
| small | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 16.935 ± 6.007 |
| small | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 12.673 ± 0.013 |
| largest | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| largest | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 21.116 ± 0.472 |
| medium | Łukasiewicz | standard | 2 | 0.098 ± 0.138 | 18.194 ± 6.875 |
| medium | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 12.695 ± 0.009 |
| shallow | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 21.443 ± 0.009 |
| shallow | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 14.795 ± 2.984 |
| small | Product | standard | 2 | 0.000 ± 0.000 | 16.748 ± 5.736 |
| small | Product | nll | 2 | 0.000 ± 0.000 | 12.596 ± 0.025 |
| largest | Product | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| largest | Product | nll | 2 | 0.049 ± 0.069 | 12.817 ± 0.210 |
| medium | Product | standard | 2 | 0.000 ± 0.000 | 21.446 ± 0.000 |
| medium | Product | nll | 2 | 0.000 ± 0.000 | 12.675 ± 0.018 |
| shallow | Product | standard | 2 | 0.000 ± 0.000 | 21.126 ± 0.456 |
| shallow | Product | nll | 2 | 0.000 ± 0.000 | 12.690 ± 0.016 |
| midpoint | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 21.126 ± 0.456 |
| midpoint | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.667 ± 0.019 |
| large | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 17.060 ± 6.207 |
| large | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.519 ± 0.204 |
| deep | Dedicated parity | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| deep | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.656 ± 0.041 |
| original_data | Dedicated parity | standard | 2 | 0.024 ± 0.035 | 17.079 ± 5.237 |
| original_data | Dedicated parity | nll | 2 | 0.000 ± 0.000 | 12.670 ± 0.009 |
| midpoint | Gödel | standard | 2 | 0.146 ± 0.207 | 13.802 ± 2.652 |
| midpoint | Gödel | nll | 2 | 0.000 ± 0.000 | 12.846 ± 0.129 |
| large | Gödel | standard | 2 | 0.000 ± 0.000 | 21.449 ± 0.000 |
| large | Gödel | nll | 2 | 0.000 ± 0.000 | 17.062 ± 6.204 |
| deep | Gödel | standard | 2 | 0.122 ± 0.173 | 16.141 ± 7.507 |
| deep | Gödel | nll | 2 | 0.000 ± 0.000 | 21.116 ± 0.472 |
| original_data | Gödel | standard | 2 | 0.195 ± 0.276 | 15.547 ± 8.347 |
| original_data | Gödel | nll | 2 | 0.000 ± 0.000 | 14.559 ± 2.623 |
| midpoint | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 21.126 ± 0.456 |
| midpoint | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 13.133 ± 0.187 |
| large | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 21.116 ± 0.472 |
| large | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 17.058 ± 6.210 |
| deep | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 17.057 ± 6.212 |
| deep | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 13.182 ± 0.665 |
| original_data | Łukasiewicz | standard | 2 | 0.000 ± 0.000 | 21.448 ± 0.002 |
| original_data | Łukasiewicz | nll | 2 | 0.000 ± 0.000 | 14.874 ± 0.864 |
| midpoint | Product | standard | 2 | 0.000 ± 0.000 | 21.126 ± 0.456 |
| midpoint | Product | nll | 2 | 0.000 ± 0.000 | 12.672 ± 0.003 |
| large | Product | standard | 2 | 0.000 ± 0.000 | 16.776 ± 5.696 |
| large | Product | nll | 2 | 0.000 ± 0.000 | 12.687 ± 0.001 |
| deep | Product | standard | 2 | 0.220 ± 0.311 | 15.735 ± 8.082 |
| deep | Product | nll | 2 | 0.000 ± 0.000 | 12.644 ± 0.021 |
| original_data | Product | standard | 2 | 0.000 ± 0.000 | 21.484 ± 3.795 |
| original_data | Product | nll | 2 | 0.000 ± 0.000 | 12.665 ± 0.000 |

Remote mount `snow.home.leo_boisvert` · `/mnt/home/generic_consformer/lights_900m_20261211_212638`
