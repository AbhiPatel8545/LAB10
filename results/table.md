Cost table, part 1: accuracy of every seed, size, memory (all cost columns: seed 0 model).

| Configuration | acc seed 0 | acc seed 1 | acc seed 2 | range | size on disk (KB) | extra memory, batch 256, pass 1 / pass 2 (MB) |
|---|---|---|---|---|---|---|
| baseline float32 (64-1024-1024-10) | 0.9861 | 0.9861 | 0.9861 | 0.9861 to 0.9861 | 4404 | 13.1 / 13.1 |
| baseline + int8 | 0.9861 | 0.9861 | 0.9861 | 0.9861 to 0.9861 | 1112 | 11.9 / 11.9 |
| distilled student float32 (64-128-128-10) | 0.9833 | 0.9805 | 0.9833 | 0.9805 to 0.9833 | 106 | 4.4 / 4.5 |
| distilled + int8 | 0.9833 | 0.9805 | 0.9833 | 0.9805 to 0.9833 | 32 | 5.5 / 5.5 |
| control: label-only student float32 | 0.9749 | 0.9833 | 0.9833 | 0.9749 to 0.9833 | 106 | 4.4 / 4.5 |
| control: label-only student + int8 | 0.9749 | 0.9833 | 0.9833 | 0.9749 to 0.9833 | 32 | 5.5 / 5.6 |

Cost table, part 2: latency in ms, one thread, pass 1 (p1) and pass 2 (p2).

| Configuration | b1 median p1 / p2 | b1 p95 p1 / p2 | b32 median p1 / p2 | b32 p95 p1 / p2 |
|---|---|---|---|---|
| baseline float32 (64-1024-1024-10) | 0.270 / 0.261 | 0.348 / 0.361 | 0.929 / 1.026 | 1.270 / 1.190 |
| baseline + int8 | 0.168 / 0.102 | 0.260 / 0.200 | 0.531 / 0.392 | 0.662 / 0.486 |
| distilled student float32 (64-128-128-10) | 0.021 / 0.020 | 0.035 / 0.038 | 0.038 / 0.036 | 0.070 / 0.067 |
| distilled + int8 | 0.088 / 0.063 | 0.157 / 0.109 | 0.078 / 0.077 | 0.146 / 0.133 |
| control: label-only student float32 | 0.020 / 0.030 | 0.025 / 0.060 | 0.037 / 0.028 | 0.058 / 0.042 |
| control: label-only student + int8 | 0.057 / 0.059 | 0.099 / 0.101 | 0.070 / 0.068 | 0.125 / 0.106 |

Cost table, part 3: every comparison judged by the decision rule (A relative to B).

| A vs B | accuracy | size | memory | b1 median | b1 p95 | b32 median | b32 p95 |
|---|---|---|---|---|---|---|---|
| quantized vs baseline | not distinguishable | smaller | lower | faster | faster | faster | faster |
| distilled vs baseline | less accurate | smaller | lower | faster | faster | faster | faster |
| distilled_quantized vs baseline | less accurate | smaller | lower | faster | faster | faster | faster |
| distilled vs labels_only | not distinguishable | same | zero (under 1 MB) | not distinguishable | not distinguishable | not distinguishable | slower |
| distilled_quantized vs labels_only_quantized | not distinguishable | same | zero (under 1 MB) | not distinguishable | not distinguishable | slower | slower |
| distilled_quantized vs distilled | not distinguishable | smaller | higher | slower | slower | slower | slower |
| distilled_quantized vs quantized | less accurate | smaller | lower | not distinguishable | faster | faster | faster |
