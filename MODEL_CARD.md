# Model card: digit classifier compressed with distillation and int8 quantization

Two models are described: the **baseline** (MLP 64-1024-1024-10, float32) and the **compressed model** (MLP 64-128-128-10 distilled from the baseline, then int8 dynamic quantization). Details and evidence: [README.md](README.md).

**Intended use.** A teaching experiment on measuring compression honestly: classify 8 by 8 greyscale handwritten digits (64 values in [0, 1]) on a CPU, one thread, batch 1 to 32.
Not intended for any real digit-reading system (cheques, postal codes, forms): the data is tiny, clean and from one source.

**Data.** scikit-learn's `load_digits` (1,797 images, 10 classes), fixed split from the lab starter: 1,438 train / 359 test (27 to 44 test images per class). No validation split, no hyperparameter tuned on the test set. Training uses no augmentation.

**Training.** Adam, lr 0.003, batch 64, 60 epochs, seeds 0, 1, 2. The student minimises 0.7 * T^2 * KL(teacher || student) + 0.3 * cross-entropy with T = 4 (fixed in advance, not tuned).

**Headline metric: accuracy on the 359 test images (one image = 0.28 points).**

| Model | test accuracy, seeds 0 / 1 / 2 |
|---|---|
| baseline float32 | 0.9861 / 0.9861 / 0.9861 |
| baseline + int8 | 0.9861 / 0.9861 / 0.9861 |
| compressed (distilled + int8) | 0.9833 / 0.9805 / 0.9833 |

By the decision rule written in advance the compressed model is **less accurate** than the baseline (every baseline seed beats every compressed seed), by 1 to 2 test images.

**Worst-slice results (per-class accuracy, mean of 3 seeds).** Baseline: worst class 1, 0.971 (one wrong image of 35; several classes tie at one wrong image).
Compressed: worst class 8, 0.965. Classes flagged as worse than the baseline's own seed spread: class 7 (-2.6 points = -1.0 images), class 8 (-0.9 points = -0.3 images). Class 7 was 1.000 in the baseline and is 0.974 in the compressed model (one image of 39).
The headline alone (down 0.3 to 0.6 points) does not show that the loss sits in classes 7 and 8; the evidence is one or two images, so it is "cannot rule out", not proof.

**Cost (seed-0 model, one thread; two timing passes, pass 1 / pass 2; latency per forward pass of the batch).**

| | baseline | baseline + int8 | compressed |
|---|---|---|---|
| size on disk | 4404 KB | 1112 KB | 32 KB |
| extra memory, batch 256 | 13.1 / 13.1 MB | 11.9 / 11.9 MB | 5.5 / 5.5 MB |
| batch 1 median / p95 (ms) | 0.270 / 0.261 ; 0.348 / 0.361 | 0.168 / 0.102 ; 0.260 / 0.200 | 0.088 / 0.063 ; 0.157 / 0.109 |
| batch 32 median / p95 (ms) | 0.929 / 1.026 ; 1.270 / 1.190 | 0.531 / 0.392 ; 0.662 / 0.486 | 0.078 / 0.077 ; 0.146 / 0.133 |

Hardware: Intel Xeon 2.1 GHz cloud VM, 2 vCPUs, torch 2.15.0+cu132, engine `x86`. Of note: the float distilled student (no int8) is faster than the compressed model: median 0.021 / 0.020 ms at batch 1 and 0.038 / 0.036 ms at batch 32, memory 4.4 MB, size 106 KB.

**What is unknown.** Behaviour on any other data (real handwriting, other sizes, noise, rotation); other CPUs, int8 engines or thread counts (the int8 slowdown of the small student may not hold elsewhere);
whether the one or two lost images are real (359 test images, one split, baseline seeds identical); other student sizes, temperatures or weights (not swept); static or per-channel quantization (not tried); latency inside a real service (forward pass only).

**When I would not deploy the compressed model.** Where a single misread digit is costly and nobody checks it (for example reading amounts or codes automatically), because its measured losses are in classes 7 and 8 and the test set is too small to show how bad that is;
and, on a CPU like this one, wherever latency is the reason for compressing, because the int8 step makes the student slower than its float version, so the float distilled student, or the quantized baseline (the only compressed model that passed all three acceptance checks), is the better choice.
