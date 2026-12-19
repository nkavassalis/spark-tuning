## nemochonk-tp2-S2-dv32k (2026-12-19T13:09:55Z)

S2, MTP 2, pruned 32K draft head, effort low

Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (9 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 50.31 | 55.69 | 0.374 |
| C2 | 87.05 | 50.39 | 0.555 |
| C3 | 114.34 | 46.41 | 0.777 |
| C4 | 135.98 | 42.53 | 0.984 |
| C5 | 152.31 | 38.45 | 1.154 |
| C6 | 170.07 | 36.76 | 1.334 |

### Per-stream tok/s by category

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 66.43 | 59.07 | 52.3 | 45.35 | 42.44 | 41.77 |
| json | 63.07 | 57.32 | 52.46 | 48.81 | 42.54 | 38.92 |
| narrative | 45.91 | 41.08 | 40.03 | 35.33 | 32.53 | 30.05 |
| prose | 48.86 | 45.4 | 42.04 | 38.27 | 34.83 | 33.7 |
| math | 64.59 | 57.93 | 54.04 | 50.12 | 44.16 | 42.29 |
| reasoning | 47.42 | 43.31 | 39.25 | 36.98 | 33.54 | 32.05 |
| summary | 50.04 | 42.43 | 40.28 | 36.94 | 33.86 | 33.19 |
| structured | 54.41 | 52.19 | 46.2 | 42.15 | 38.67 | 36.67 |
| format | 60.52 | 54.76 | 51.11 | 48.78 | 43.47 | 42.19 |
| ceiling_count | 76.44 | 70.01 | 64.21 | 56.82 | 55.67 | 50.38 |

### DFlash accepted tokens per draft step (7 drafted per step)

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 1.38 | 1.36 | 1.27 | 1.14 | 1.24 | 1.3 |
| json | 1.24 | 1.27 | 1.24 | 1.24 | 1.2 | 1.07 |
| narrative | 0.63 | 0.64 | 0.67 | 0.65 | 0.67 | 0.61 |
| prose | 0.73 | 0.81 | 0.78 | 0.78 | 0.78 | 0.81 |
| math | 1.3 | 1.27 | 1.3 | 1.27 | 1.29 | 1.25 |
| reasoning | 0.69 | 0.71 | 0.7 | 0.71 | 0.72 | 0.72 |
| summary | 0.77 | 0.7 | 0.73 | 0.76 | 0.74 | 0.78 |
| structured | 0.94 | 0.96 | 0.96 | 0.96 | 0.96 | 0.98 |
| format | 1.15 | 1.17 | 1.19 | 1.22 | 1.25 | 1.25 |
| ceiling_count | 1.71 | 1.72 | 1.68 | 1.65 | 1.75 | 1.57 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 2000 | 1200 | 0.59 | 2032.3 |
| 8000 | 4681 | 1.315 | 3558.7 |
| 32000 | 18866 | 4.674 | 4036.1 |
| 64000 | 37693 | 9.314 | 4046.7 |
