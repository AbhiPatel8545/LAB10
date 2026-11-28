# Lab 10: Compress and Measure

AIGC 5500 Advanced Deep Learning. One model, an MLP 64-1024-1024-10 on the 8 by 8 digits, is compressed two ways (int8 post-training
quantization, and distillation into a 64-128-128-10 student), then both together. Every claim below is backed by a file in `results/`; the
tables are generated from those files by `table.py` and `slices.py`, not typed by hand.

**Short answer.** Quantization alone kept every prediction on the test set identical and made the model 4.0 times smaller and
2.0 (batch 1) to 2.1 (batch 32) times faster. Distillation made it 41 times smaller and
13 to 26 times faster for a loss of 1 to 2 test images (0.3 to 0.6 points). Putting int8 on top of the student made it
**slower** (3.7 times at batch 1, 2.1 times at batch 32) and used 1.1 MB more memory, in exchange for a file that is 3.3 times smaller. By my own decision rule only the quantized baseline is acceptable to replace the baseline;
the distilled models fail the accuracy and class checks (details in the results and in [MODEL_CARD.md](MODEL_CARD.md)).

## Setup

```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` was made with `pip freeze` and keeps only the five packages the code imports (torch, numpy, scikit-learn, matplotlib,
psutil), pinned to the versions used. Pure CPU, no downloads (the digits ship with scikit-learn).

## Run

`./run_all.sh` runs everything below in this order (it needs a command named `python`). **Total run time from a fresh clone and a fresh virtual environment: 237 seconds**
(about 4 minutes; the two minutes of `pip install` are not included), recorded in `results/reproduction/total_run_time.txt`.

| Script | What it does |
|---|---|
| `lab10_starter.py` | the unmodified starter, run once to check the environment (`results/starter_check_output.txt`) |
| `baseline.py` | piece 1: trains the baseline for seeds 0, 1, 2 and saves accuracy and per-class accuracy |
| `measure.py --pass 1 ...` | piece 1, 2, 4: size, extra memory, median and p95 latency at batch 1 and 32 for the seed-0 models, pass 1 |
| `quantize.py` | piece 2: `torch.ao.quantization.quantize_dynamic` on the Linear layers; accuracy, per-layer test, what is int8 |
| `compress.py` | piece 3 and 4: hand-written distillation loss, distilled and label-only students (3 seeds each), then int8 versions of both |
| `checks.py` | sanity checks (distillation loss against the library formula, identical student initialisation, determinism, int8 really measured) |
| `slices.py` | piece 5: per-class accuracy, classes flagged by the rule, one-layer-at-a-time quantization, `figures/per_class_accuracy.png` |
| `measure.py --pass 2 ...` | the same measurement again, later, in the reverse model order |
| `table.py` | piece 4: the cost table, every comparison judged by `rules.py`, `figures/accuracy_vs_latency.png`, `figures/accuracy_vs_size.png` |

`common.py` holds the model, the hand-written training loop and the shared protocol; `rules.py` is the decision rule as code. Trained models are
cached in `cache/` (git-ignored). Accuracy, per-class accuracy and sizes are seeded and were reproduced exactly in a fresh clone (field-by-field comparison
of `baseline.json`, `quantize.json`, `compress.json`, `slices.json` and the accuracy and size columns of `table.json`: no differences). Timings are not reproducible to the digit;
see "Known limitations". The tables below are from the original run in this repository; the table of the fresh-clone rerun is in `results/reproduction/`.

## Hardware and versions

CPU only. Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical CPUs, 7.8 GB RAM, Linux-6.18.44-fc-v880-x86_64-with-glibc2.39. This is a cloud virtual machine (a container), **not a laptop**, so
other tenants of the physical host are invisible to me. Python 3.13.18, torch 2.15.0+cu132 (CPU kernels only, no GPU), numpy 2.5.3, scikit-learn 1.9.1,
matplotlib 3.11.2, psutil 7.2.2; quantization engine `x86`. Every timing used **one thread** (`torch.set_num_threads(1)`), 30 warm-up calls then 300 timed calls per batch size;
memory is the starter's `peak_memory_mb` (batch 256, median of five fresh processes). **What else was running:** nothing of mine ran at the same time as a timing (scripts run one after another).
One second before each of the 12 timing runs the system CPU use was 0.0 to 1.0% and the one-minute load average 0.30 to 0.80 (recorded in each `results/timing/*.json`). The two passes were
about 3 minutes apart (234 s between the two baseline timings), not hours.

## The model and the protocol (piece 1)

Baseline: MLP 64-1024-1024-10 with ReLU, 1,126,410 parameters, Adam, lr 0.003, batch 64, 60 epochs, plain cross-entropy, seeds 0, 1, 2. The train/test split is the starter's fixed split
(1,438 train / 359 test); the seed changes only the initial weights and batch order. No early stopping and no hyperparameter was chosen on the test set. Reported accuracy is always on the 359 test images
(`checks.py` verifies this: seed-0 baseline test 0.9861, train 1.0000). One test image is 0.28 points.

| Seed | baseline test accuracy |
|---|---|
| 0 | 0.9861 |
| 1 | 0.9861 |
| 2 | 0.9861 |

All three seeds have the same accuracy (354 of 359) and, as `slices.json` shows, **make exactly the same errors per class**, so the baseline's seed-to-seed spread is zero. That makes the accuracy-range rule strict
(any difference in the other direction is a non-overlap) and means the "spread" used for classes is also zero. I report it as it is.

Cost of the seed-0 baseline (size and memory from the starter's functions; every number below is in the table further down, both passes):
size 4404 KB, extra memory at batch 256 13.1 / 13.1 MB (pass 1 / pass 2),
batch 1 median 0.270 / 0.261 ms and p95 0.348 / 0.361 ms, batch 32 median 0.929 / 1.026 ms and p95 1.270 / 1.190 ms.
The latency convention is **per forward pass of the whole batch** (not per image), in milliseconds.

## Piece 2: post-training int8 quantization

`quantize.py` calls `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`; nothing else is taken from a library. (That API prints a deprecation notice in this torch build, which I filter in `common.py`; it works.)
Read from the quantized model itself (`results/quantize.json`):

- **Stored as int8:** the weights of the three Linear layers, 1,124,352 values (65,536 + 1,048,576 + 10,240), one scale per layer tensor (per-tensor affine; scales 0.0042, 0.0115, 0.0114); stored integers span -128 to 127. These are the bytes that shrink the file.
- **Stored as float32:** the 2,058 bias values, the scales, and the structure around them (ReLU layers have no parameters).
- **Computed in integers:** each Linear runs the operator `quantized::linear_dynamic` (the profiler shows it as the only linear operator, `quantize.json`). As documented by PyTorch, it quantizes the incoming float activations to 8-bit on the fly, multiplies with the int8 weights using an integer kernel (int32 accumulation) and converts the result back to float32.
  I verified the weight dtype (`torch.qint8`), the operator name and the float32 output; I did **not** inspect the CPU instructions, so "int32 accumulation" is the documented behaviour, not something I measured.
- **Stays in float:** the input image, the activations between layers (ReLU is a float operator, `aten::relu`), the biases, the logits and the argmax.

Does the measurement agree with this account? Partly. The size agrees: 4404 KB to 1112 KB is 3.96 times (4.0 times is the ceiling for float32 to int8; the float biases and metadata account for the rest).
The latency does not reach the "4 times" that the size ratio might suggest: 2.0 times at batch 1 and 2.1 times at batch 32 on medians, with a large gap between my two timing passes for the quantized model
(batch 1 median 0.168 / 0.102 ms), so the speed-up is certain in direction and uncertain in size. Memory barely changed: 13.1 MB to 11.9 MB (about 1.2 MB, just above the 1 MB floor),
not 4 times. The reason I can offer, which I did not test, is that most of the extra memory is activations (a batch of 256 times 1,024 float32 values is 1 MB per layer) and the library's own allocations, not the weights.

**Accuracy.** The quantized model has the same accuracy as the float model for every seed (0.9861 / 0.9861 / 0.9861), gives the same predicted class on 100.0% of the test images, and its largest logit difference to the float model is
0.41 to 0.49 (so the arithmetic really is different; `checks.py` asserts the int8 model's outputs differ from the float model's and that it is still quantized after loading in a fresh process, which guards against measuring the float model by mistake).
**No layer and no class changed by more than the seed-to-seed spread:** quantizing each layer alone gives the baseline accuracy for all three seeds (table in the slice results below), and the class check flags no class for the quantized model.
Because the spread is zero here, "more than the spread" means "any change at all", and there was none.

## Prediction (written before piece 3 was run)

Piece 3 is distillation. The full prediction is in [PREDICTION.md](PREDICTION.md), committed as `8542474` before any student was trained or timed. It was written after pieces 1 and 2 were measured, which the file says.
It is kept unchanged. How it came out (details in the cost table below):

| Prediction | Result | Right? |
|---|---|---|
| Distilled student 0.975 to 0.986 per seed | 0.9833 / 0.9805 / 0.9833 | right |
| Label-only student 0.970 to 0.983 per seed | 0.9749 / 0.9833 / 0.9833 | right |
| Distilled vs label-only not distinguishable, gain at most 0.5 point | not distinguishable; mean 98.24% vs 98.05% (+0.19 point) | right |
| Student about 106 KB; distilled + int8 about 32 KB | 106 KB; 32 KB | right |
| Student batch 1 median about 0.06 ms, 4 to 5 times faster than baseline | 0.021 / 0.020 ms, 13 times faster | **wrong**: about 3 times lower than predicted. I over-estimated the fixed per-call overhead of five small layers |
| Student batch 32 median about 0.08 ms, over 10 times faster | 0.038 / 0.036 ms, 26 times faster | direction and "over 10 times" right, the 0.08 ms **wrong** (about half) |
| int8 student not faster than float student, possibly slower | 3.7 times slower at batch 1, 2.1 times at batch 32 | right in direction, but the size of the slowdown was larger than I expected |
| Student memory about 8 to 10 MB, within 1 MB of the int8 student | float student 4.4 MB, int8 student 5.5 MB (difference 1.1 MB, the int8 one is higher) | **wrong** on both. Memory followed the model size far more than I assumed (baseline 13.1 MB vs student 4.4 MB), and the int8 student is 1.1 MB above the float student, just over the 1 MB floor |
| Worst class of the distilled model is the same as the baseline's and no better | baseline worst class 1, distilled worst class 8 | **wrong**: the worst class changed |

## Decision rule (written before the table)

The full rule is in [DECISION_RULE.md](DECISION_RULE.md), committed as `8eddd96`, before any model was trained, and implemented in `rules.py`. In short: accuracy ranges over three seeds must not overlap; a latency difference must exceed the gap between the two timing passes
of both configurations, hold in each pass, and exceed 10% of the slower one; a memory difference under 1 MB is zero; a class "changed" only if the mean paired change is larger than the baseline's seed spread for that class;
a compressed model is acceptable only if it is not less accurate, no class is flagged as worse, and it is faster or smaller. It is applied as written to every comparison. I did not change it after seeing results.

## Results (pieces 3 and 4): cost table

The compressed model of piece 3 is a distilled student: teacher = the baseline of the same seed, student 64-128-128-10 (26,122 parameters), loss
`0.7 * T^2 * KL(teacher_T || student_T) + 0.3 * cross-entropy`, T = 4, written by hand in `compress.py` and tested against the library formula in `checks.py`.
The control is the same student trained on labels only, with identical initial weights, batch order, optimiser and epochs, so only the loss differs. The student agrees with its teacher on
99.4 to 99.7% of the test images, the label-only student on 98.9 to 99.7%. T and the weight 0.7 were fixed before any training and not tuned (no sweep was run).
Rows 1 to 4 are the required four; the last two rows are the controls.

| Configuration | acc seed 0 | acc seed 1 | acc seed 2 | range | size on disk (KB) | extra memory, batch 256, pass 1 / pass 2 (MB) |
|---|---|---|---|---|---|---|
| baseline float32 (64-1024-1024-10) | 0.9861 | 0.9861 | 0.9861 | 0.9861 to 0.9861 | 4404 | 13.1 / 13.1 |
| baseline + int8 | 0.9861 | 0.9861 | 0.9861 | 0.9861 to 0.9861 | 1112 | 11.9 / 11.9 |
| distilled student float32 (64-128-128-10) | 0.9833 | 0.9805 | 0.9833 | 0.9805 to 0.9833 | 106 | 4.4 / 4.5 |
| distilled + int8 | 0.9833 | 0.9805 | 0.9833 | 0.9805 to 0.9833 | 32 | 5.5 / 5.5 |
| control: label-only student float32 | 0.9749 | 0.9833 | 0.9833 | 0.9749 to 0.9833 | 106 | 4.4 / 4.5 |
| control: label-only student + int8 | 0.9749 | 0.9833 | 0.9833 | 0.9749 to 0.9833 | 32 | 5.5 / 5.6 |

| Configuration | b1 median p1 / p2 | b1 p95 p1 / p2 | b32 median p1 / p2 | b32 p95 p1 / p2 |
|---|---|---|---|---|
| baseline float32 (64-1024-1024-10) | 0.270 / 0.261 | 0.348 / 0.361 | 0.929 / 1.026 | 1.270 / 1.190 |
| baseline + int8 | 0.168 / 0.102 | 0.260 / 0.200 | 0.531 / 0.392 | 0.662 / 0.486 |
| distilled student float32 (64-128-128-10) | 0.021 / 0.020 | 0.035 / 0.038 | 0.038 / 0.036 | 0.070 / 0.067 |
| distilled + int8 | 0.088 / 0.063 | 0.157 / 0.109 | 0.078 / 0.077 | 0.146 / 0.133 |
| control: label-only student float32 | 0.020 / 0.030 | 0.025 / 0.060 | 0.037 / 0.028 | 0.058 / 0.042 |
| control: label-only student + int8 | 0.057 / 0.059 | 0.099 / 0.101 | 0.070 / 0.068 | 0.125 / 0.106 |

![accuracy against latency, every row of the cost table](figures/accuracy_vs_latency.png)

*Accuracy against median latency for every row, one panel per batch size. Horizontal bar: the two timing passes. Vertical bar: the three seeds. A second figure, [accuracy against size](figures/accuracy_vs_size.png), is also generated.*

### Every comparison under the decision rule

| A vs B | accuracy | size | memory | b1 median | b1 p95 | b32 median | b32 p95 |
|---|---|---|---|---|---|---|---|
| quantized vs baseline | not distinguishable | smaller | lower | faster | faster | faster | faster |
| distilled vs baseline | less accurate | smaller | lower | faster | faster | faster | faster |
| distilled_quantized vs baseline | less accurate | smaller | lower | faster | faster | faster | faster |
| distilled vs labels_only | not distinguishable | same | zero (under 1 MB) | not distinguishable | not distinguishable | not distinguishable | slower |
| distilled_quantized vs labels_only_quantized | not distinguishable | same | zero (under 1 MB) | not distinguishable | not distinguishable | slower | slower |
| distilled_quantized vs distilled | not distinguishable | smaller | higher | slower | slower | slower | slower |
| distilled_quantized vs quantized | less accurate | smaller | lower | not distinguishable | faster | faster | faster |

What the table says, with the rule applied as written:

- **Quantization of the baseline** (not distinguishable in accuracy, smaller, memory lower, latency faster at batch 1 and faster at batch 32 on medians) is the one change that costs nothing measurable. Memory is "lower" by 1.2 MB, only just over the 1 MB floor.
- **Distillation** (less accurate than the baseline: its range 0.9805 to 0.9833 is below the baseline's 0.9861, a gap of 1 to 2 test images) is 41 times smaller, uses 8.7 MB less memory and is, with its same-architecture control, the fastest model in the table.
  It does **not** beat the label-only student (not distinguishable): distillation's accuracy advantage (0.19 point on the mean, less than one test image) is inside the seed noise, as predicted.
- **int8 on the student is a loss** here: not distinguishable in accuracy, smaller on disk (106 to 32 KB), but memory higher and latency slower at batch 1 and slower at batch 32. With 128-wide layers the integer matrix products are too small to pay for
  quantizing the activations on each call. Smaller but not faster is exactly the inconvenient result the lab asks to report.
- **Distilled + int8 against the quantized baseline:** less accurate, smaller, lower memory, faster at batch 32.
- **Rule and noise.** The distilled and label-only students have the *same architecture*, so their true costs are equal. Yet the rule returned a difference in some cells in the original run (`distilled_quantized` vs `labels_only_quantized`: batch 32 median slower, p95 slower;
  `distilled` vs `labels_only`: batch 32 p95 slower). That is a false alarm, or at best a very small real effect of the different weight values, and it shows the floor of this protocol: for models this small, differences below roughly 10% of the latency (about 0.01 ms) should not be believed.
  In the fresh-clone rerun (`results/reproduction/table_fresh_clone.md`) these cells changed: 

- quantized vs baseline, batch32_p95_ms: faster then not distinguishable
- distilled vs labels_only, batch32_p95_ms: slower then not distinguishable
- distilled_quantized vs labels_only_quantized, batch1_p95_ms: not distinguishable then slower
- distilled_quantized vs labels_only_quantized, batch32_p50_ms: slower then not distinguishable
- distilled_quantized vs labels_only_quantized, batch32_p95_ms: slower then not distinguishable
- distilled_quantized vs quantized, batch1_p95_ms: faster then not distinguishable

  I read a cell as established only when it has the same verdict in both runs. The large effects (baseline vs student, int8 baseline vs baseline in medians, int8 student slower than float student) are identical in both runs.

## Piece 5: per-class accuracy (slice evaluation)

Written in `slices.py` (no library). Test images per class: 0: 27, 1: 35, 2: 36, 3: 29, 4: 30, 5: 40, 6: 44, 7: 39, 8: 38, 9: 41. All three baseline seeds are identical per class, so the baseline column has no spread.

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

![per-class accuracy of the baseline and the distilled + int8 model](figures/per_class_accuracy.png)

- **Quantization alone:** no class flagged, worst class is class 1, the same as the baseline's (0.971, one image).
- **Most compressed model (distilled + int8):** flagged: class 7 (-2.6 points = -1.0 images), class 8 (-0.9 points = -0.3 images). The int8 step changes none of the student's classes (the rows of `distilled` and `distilled_quantized` are identical), so these come from distillation, not from quantization.
- **Did the worst class change?** Yes. The baseline's worst class is 1 (one wrong image in 35), the compressed model's is 8 (mean 0.965). Several baseline classes tie at one wrong image, so "worst" in the baseline is a near-tie; class 7, which the baseline got right in all 39 images, loses one image in every compressed model.
- **Would the headline have shown it?** The headline fell from 0.9861 to 0.9805-0.9833, that is, 1 to 2 images, and it would have been reported as "about half a point". It would not have told a reader that
  the lost images are a digit 7 and a digit 8 (a loss of 2.6 points in class 7). The slice makes the concentration visible. But the evidence is one or two images out of 359, so I do not claim that the compressed model is truly worse on 7s; I claim that the check cannot rule it out.
  The label-only student shows the same pattern (and class 9 as well), so it is not specific to distillation.

## Model card

[MODEL_CARD.md](MODEL_CARD.md): intended use, data, headline metric, worst-slice results, cost numbers, what is unknown, and one situation where I would not deploy the compressed model.

## Conclusion

Argued from my own numbers. (1) On this task the cheap trick, int8 post-training quantization of the big MLP, is nearly free in accuracy (identical predictions on all 359 test images) and gives a 4.0 times smaller file and 2.0 to 2.1 times lower median latency, but memory moved by only about 1 MB.
(2) The much bigger win is changing the architecture: the distilled 64-128-128-10 student is 41 times smaller, 13 to 26 times faster and uses 8.7 MB less memory, for 1 to 2 test images of accuracy. Distillation itself did not help measurably against a label-only student of the same size.
(3) Stacking the two did not stack the benefits: int8 on a student that small made it slower. **Where this disagrees with the usual rule of thumb** (that "int8 means about 4 times smaller and 2 to 4 times faster"): the size claim held, the speed claim held only for the big model and reversed for the small one, and the memory claim did not hold at all.
(4) By the rule I wrote in advance, only the quantized baseline is acceptable as a replacement: the distilled models fail the accuracy check (range below the baseline's) and flag classes 7 and 8. If a loss of 1 to 2 test images is acceptable for the application, the float distilled student is the best row; I would not add int8 to it on this CPU.

## Known limitations

- **Small test set and zero seed spread.** 359 test images; one image is 0.28 points (2.6 points in class 7). The three baseline seeds make identical predictions, so the "seed-to-seed spread" is zero and the rule flags any single-image change. Differences of one or two images should be read as "cannot rule out", not as findings.
- **One split.** All seeds share the starter's split; seeds change initialisation and batch order only. I did not repeat with other splits.
- **Cost is measured on seed 0 only**, as the lab specifies, and on one machine: a shared 2-vCPU cloud VM with an Intel Xeon at 2.1 GHz, one thread, batch 1 and 32, forward pass only (no preprocessing, no Python request overhead). Another CPU, another int8 engine (fbgemm / onednn / qnnpack) or a different thread count can change the quantization speed-ups, and could reverse the int8-student result.
- **Timing noise.** The two passes were minutes apart, not hours; the quantized baseline's batch-1 median differs by 0.066 ms between passes (pass 1 was taken right after training), the fresh-clone rerun changed some verdicts (listed above), and identical-architecture students got different verdicts in some cells. For models at 0.02 to 0.09 ms, treat latency differences below about 10% as unresolved.
- **Memory** is the starter's measure (load a saved whole model, run batch 256 in a fresh process); it includes the cost of loading, and differences under 1 MB are read as zero. I did not test why memory tracks model size.
- **One student size, one temperature, one weight.** I did not sweep them (that would need a validation split), so the statement that distillation did not beat label-only training applies to T = 4, weight 0.7, 64-128-128-10 only. Pruning was not done (the lab asks for one of the two).
- **Dynamic quantization only** (activations quantized per call); static quantization with calibration and per-channel weights were not tried. `torch.ao.quantization` is deprecated in this torch version.
- **Commit history** is small and was made in a short working session; the commit order does follow the lab's order (rule, then measurements, then prediction, then piece 3, then table).
