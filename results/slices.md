Per-class test accuracy, mean over seeds 0, 1, 2 (min to max in brackets). Test images per class: 0: 27, 1: 35, 2: 36, 3: 29, 4: 30, 5: 40, 6: 44, 7: 39, 8: 38, 9: 41

| class | baseline | quantized | distilled | distilled_quantized | labels_only | labels_only_quantized |
|---|---|---|---|---|---|---|
| 0 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| 1 | 0.971 (0.971 to 0.971) | 0.971 (0.971 to 0.971) | 0.971 (0.971 to 0.971) | 0.971 (0.971 to 0.971) | 0.971 (0.971 to 0.971) | 0.971 (0.971 to 0.971) |
| 2 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| 3 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| 4 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| 5 | 0.975 (0.975 to 0.975) | 0.975 (0.975 to 0.975) | 0.975 (0.975 to 0.975) | 0.975 (0.975 to 0.975) | 0.975 (0.975 to 0.975) | 0.975 (0.975 to 0.975) |
| 6 | 0.977 (0.977 to 0.977) | 0.977 (0.977 to 0.977) | 0.977 (0.977 to 0.977) | 0.977 (0.977 to 0.977) | 0.977 (0.977 to 0.977) | 0.977 (0.977 to 0.977) |
| 7 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.974 (0.974 to 0.974) | 0.974 (0.974 to 0.974) | 0.966 (0.949 to 0.974) | 0.966 (0.949 to 0.974) |
| 8 | 0.974 (0.974 to 0.974) | 0.974 (0.974 to 0.974) | 0.965 (0.947 to 0.974) | 0.965 (0.947 to 0.974) | 0.965 (0.947 to 0.974) | 0.965 (0.947 to 0.974) |
| 9 | 0.976 (0.976 to 0.976) | 0.976 (0.976 to 0.976) | 0.976 (0.976 to 0.976) | 0.976 (0.976 to 0.976) | 0.967 (0.951 to 0.976) | 0.967 (0.951 to 0.976) |

Classes flagged by the decision rule (mean paired change larger than the baseline's own seed-to-seed spread for that class):

| model | flagged classes (change in points / images, baseline spread in points) | worst class (mean accuracy) |
|---|---|---|
| quantized | none | class 1 (0.971) |
| distilled | class 7: -2.6 pts = -1.0 images, spread 0.0 pts; class 8: -0.9 pts = -0.3 images, spread 0.0 pts | class 8 (0.965) |
| distilled_quantized | class 7: -2.6 pts = -1.0 images, spread 0.0 pts; class 8: -0.9 pts = -0.3 images, spread 0.0 pts | class 8 (0.965) |
| labels_only | class 7: -3.4 pts = -1.3 images, spread 0.0 pts; class 8: -0.9 pts = -0.3 images, spread 0.0 pts; class 9: -0.8 pts = -0.3 images, spread 0.0 pts | class 8 (0.965) |
| labels_only_quantized | class 7: -3.4 pts = -1.3 images, spread 0.0 pts; class 8: -0.9 pts = -0.3 images, spread 0.0 pts; class 9: -0.8 pts = -0.3 images, spread 0.0 pts | class 8 (0.965) |
| baseline | n/a | class 1 (0.971) |

Quantizing one layer at a time (baseline models, test accuracy by seed):

| layer quantized | seed 0 | seed 1 | seed 2 | verdict vs float baseline |
|---|---|---|---|---|
| layer 0 (64 to 1024) | 0.9861 | 0.9861 | 0.9861 | not distinguishable |
| layer 2 (1024 to 1024) | 0.9861 | 0.9861 | 0.9861 | not distinguishable |
| layer 4 (1024 to 10) | 0.9861 | 0.9861 | 0.9861 | not distinguishable |
