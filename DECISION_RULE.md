# Decision rule (written before any model was trained and before any table was built)

This is committed before `baseline.py`, `quantize.py`, `compress.py` and `table.py` were run. It is applied as written to every
comparison in the results, by code (`table.py`, `slices.py`), not by eye. Test set: 359 images, so one image is 0.28 percentage points.

**Accuracy.** Each configuration has three test accuracies (seeds 0, 1, 2). Its range is [min, max] over the seeds.
Configuration A is *more accurate* than B only if A's range lies entirely above B's range (every A seed beats every B seed).
If the ranges overlap, the verdict is *not distinguishable*. Ranges that do not overlap with A lower are *less accurate*.
With three seeds I report ranges, not confidence intervals.

**Latency.** Every latency is measured in two passes at different times (pass 1, pass 2), same batch, threads, warm-up and repeats.
For one configuration and one batch size, let m = mean of the two pass medians and g = |pass 1 median - pass 2 median| (the gap
between the repeated timings). A is *faster* than B only if (i) |m_A - m_B| > max(g_A, g_B), and (ii) A is faster in both passes
taken separately, and (iii) |m_A - m_B| is more than 10% of the slower one's m. Otherwise: *not distinguishable*. The same rule is
applied to the 95th percentile. Latency is measured on seed 0 only (the lab fixes one seed for cost).

**Memory.** Extra resident memory at batch 256 (median of five fresh processes). A difference below 1 MB is read as zero, as the
starter says. A larger difference counts only if it has the same sign in both passes.

**Size on disk.** Deterministic (same file written by `torch.save` for every row). A difference counts if it is more than 1%.

**A class (or layer) "changed".** For class c, the change is the mean over seeds of (compressed accuracy - baseline accuracy of the same
seed). It is flagged only if |change| is larger than the baseline's own seed-to-seed spread for that class (max - min over the three
seeds). The same test is used for the headline accuracy and for the quantization of a single layer. A class has 27 to 38 test images,
so a spread of 0 is possible; then any non-zero mean change is flagged, and the README says how many images that is.

**Is the compressed model acceptable?** Only if (a) its headline range is not *less accurate* than the baseline's, (b) no class is flagged as
worse, and (c) it is *faster* or *smaller* by the rules above. A failure of (a) or (b) means it is not acceptable for the use in the model card.

**Training fairness.** Models compared with each other (distilled student vs label-only student) use the same architecture, data, optimiser,
learning rate, epochs, batch order and initial weights; only the loss differs. Hyperparameters of the distillation (temperature, weight) were
fixed before any result and are not tuned on the test set.
