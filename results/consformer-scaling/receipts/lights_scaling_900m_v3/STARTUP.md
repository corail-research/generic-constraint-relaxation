# First 64 training updates on 32 H100s

Observed 2026-12-11T21:30:39.139658+00:00. All 32 workers reached the first validation check. Each number counts updates with an exactly zero total gradient norm before clipping. Each cell covers 64 updates of one model. The initial wave uses seed 1479 for 9M and 90M, and seed 1480 for 286M and 899M. Comparisons between the two reductions within a row use the same seed and data order.

| Parameters | Method | Standard | NLL |
|---|---|---:|---:|
| 9M | Dedicated | 0 | 0 |
| 9M | Gödel | 0 | 0 |
| 9M | Łukasiewicz | 0 | 0 |
| 9M | Product | 0 | 0 |
| 90M | Dedicated | 0 | 0 |
| 90M | Gödel | 0 | 0 |
| 90M | Łukasiewicz | 15 | 0 |
| 90M | Product | 33 | 0 |
| 286M | Dedicated | 17 | 0 |
| 286M | Gödel | 33 | 0 |
| 286M | Łukasiewicz | 47 | 0 |
| 286M | Product | 40 | 0 |
| 899M | Dedicated | 55 | 24 |
| 899M | Gödel | 60 | 10 |
| 899M | Łukasiewicz | 54 | 55 |
| 899M | Product | 54 | 0 |

Every standard 899M run reported zero gradient norms in at least 54 of 64 updates. This affects all four objectives. The paired NLL counts range from 0 to 55, depending on the objective. Warmup kept the first three benchmark gradients positive, but substantial optimization problems emerged later. These counts describe startup for the first 32 of 128 models. Each configuration has only one seed so far. Solve rates and the effect of model size require the completed study.

[Per-job evidence](startup_updates.json) · [Live progress](REPORT.md) · [Benchmark comparison](benchmark_results.json) · [Protocol](../../lights_scaling/PROTOCOL.md)
