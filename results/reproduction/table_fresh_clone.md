Cost table, part 1: accuracy of every seed, size, memory (all cost columns: seed 0 model).

| Configuration | acc seed 0 | acc seed 1 | acc seed 2 | range | size on disk (KB) | extra memory, batch 256, pass 1 / pass 2 (MB) |
|---|---|---|---|---|---|---|
| baseline float32 (64-1024-1024-10) | 0.9861 | 0.9861 | 0.9861 | 0.9861 to 0.9861 | 4404 | 13.1 / 13.1 |
| baseline + int8 | 0.9861 | 0.9861 | 0.9861 | 0.9861 to 0.9861 | 1112 | 11.9 / 11.9 |
| distilled student float32 (64-128-128-10) | 0.9833 | 0.9805 | 0.9833 | 0.9805 to 0.9833 | 106 | 4.4 / 4.4 |
| distilled + int8 | 0.9833 | 0.9805 | 0.9833 | 0.9805 to 0.9833 | 32 | 5.5 / 5.5 |
| control: label-only student float32 | 0.9749 | 0.9833 | 0.9833 | 0.9749 to 0.9833 | 106 | 4.4 / 4.5 |
| control: label-only student + int8 | 0.9749 | 0.9833 | 0.9833 | 0.9749 to 0.9833 | 32 | 5.5 / 5.5 |

Cost table, part 2: latency in ms, one thread, pass 1 (p1) and pass 2 (p2).

| Configuration | b1 median p1 / p2 | b1 p95 p1 / p2 | b32 median p1 / p2 | b32 p95 p1 / p2 |
|---|---|---|---|---|
| baseline float32 (64-1024-1024-10) | 0.217 / 0.291 | 0.295 / 0.387 | 0.807 / 1.026 | 2.421 / 1.108 |
| baseline + int8 | 0.160 / 0.075 | 0.262 / 0.138 | 0.544 / 0.329 | 0.658 / 0.427 |
| distilled student float32 (64-128-128-10) | 0.021 / 0.016 | 0.047 / 0.026 | 0.049 / 0.028 | 0.083 / 0.041 |
| distilled + int8 | 0.068 / 0.060 | 0.119 / 0.132 | 0.080 / 0.074 | 0.130 / 0.148 |
| control: label-only student float32 | 0.035 / 0.018 | 0.060 / 0.031 | 0.061 / 0.033 | 0.121 / 0.059 |
| control: label-only student + int8 | 0.058 / 0.044 | 0.101 / 0.072 | 0.070 / 0.051 | 0.126 / 0.089 |

Cost table, part 3: every comparison judged by the decision rule (A relative to B).

| A vs B | accuracy | size | memory | b1 median | b1 p95 | b32 median | b32 p95 |
|---|---|---|---|---|---|---|---|
| quantized vs baseline | not distinguishable | smaller | lower | faster | faster | faster | not distinguishable |
| distilled vs baseline | less accurate | smaller | lower | faster | faster | faster | faster |
| distilled_quantized vs baseline | less accurate | smaller | lower | faster | faster | faster | faster |
| distilled vs labels_only | not distinguishable | same | zero (under 1 MB) | not distinguishable | not distinguishable | not distinguishable | not distinguishable |
| distilled_quantized vs labels_only_quantized | not distinguishable | same | zero (under 1 MB) | not distinguishable | slower | not distinguishable | not distinguishable |
| distilled_quantized vs distilled | not distinguishable | smaller | higher | slower | slower | slower | slower |
| distilled_quantized vs quantized | less accurate | smaller | lower | not distinguishable | not distinguishable | faster | faster |
