# Prediction for piece 3 (distillation), written before `compress.py` was run

Piece 3 is **distillation**. Teacher: the baseline MLP 64-1024-1024-10 (1,126,410 parameters), one teacher per seed. Student: MLP 64-128-128-10
(26,122 parameters, 43 times fewer), trained with the loss `0.7 * T^2 * KL(teacher_T || student_T) + 0.3 * cross-entropy(labels)`, temperature T = 4,
on the same training images and with the same Adam / lr 0.003 / batch 64 / 60 epochs as the baseline. Control: the same student trained on labels only.
The temperature and weight were chosen here and are not tuned on the test set.

**What I already knew when writing this.** Pieces 1 and 2 had been measured (committed in `results/`): baseline test accuracy 0.9861 for all three
seeds; baseline size 4404 KB, batch 1 median 0.270 ms, batch 32 median 0.929 ms, extra memory 13.1 MB; the quantized baseline 1112 KB,
0.168 ms, 0.531 ms, 11.9 MB. Nothing about any student, distilled or not, had been trained or timed.

| Quantity | Prediction | Reason |
|---|---|---|
| Distilled student test accuracy | 0.975 to 0.986 per seed | 64-pixel digits are nearly linearly separable and a 128-128 MLP has plenty of capacity, so it loses at most about 1 point (3 images) |
| Label-only student test accuracy | 0.970 to 0.983 per seed | same capacity, but only hard labels |
| Distilled vs label-only | **not distinguishable** under the rule (ranges overlap); distillation helps by at most 0.5 point | the teacher is 100% accurate on the training set, so its soft targets add little beyond the labels; 359 test images and 3 seeds cannot resolve a gap that small |
| Size on disk, student | about 106 KB (26,122 float32 weights plus about 4 KB of file overhead, which is what the baseline shows) | size is parameters x 4 bytes |
| Size on disk, distilled + quantized | about 32 KB (int8 weights 25 KB, float biases 1 KB, plus overhead) | weights shrink 4x, as for the baseline (4404 to 1112 KB) |
| Latency, student, batch 1 | median about 0.06 ms, 4 to 5 times faster than the baseline | the baseline's cost at batch 1 is mostly the 1 M multiply-adds, the student has 43 times fewer, but a fixed per-call overhead for five small layers will stay, so less than 43 times |
| Latency, student, batch 32 | median about 0.08 ms, over 10 times faster than the baseline | batch 32 is compute-bound for the baseline (0.93 ms vs 0.27 ms at batch 1) and much less so for the student |
| Latency, distilled + quantized vs distilled float | **not faster**, possibly slower, at both batch sizes | quantizing the activations on the fly and requantizing the output are extra operations per layer; with 128-wide layers the saved arithmetic is tiny |
| Extra memory at batch 256 | student about 8 to 10 MB, within 1 MB of the quantized student | the weights of the baseline are 4.3 MB, the student's 0.1 MB, but most of the measured extra memory is the library's own allocations, which do not depend on the model |
| Per-class | the worst class of the distilled model is the same class as for the baseline (digits 8 or 9 are the usual confusions) and is no better | smaller models rarely fix a class the large one gets wrong |

I will keep this table unchanged in the README and mark where it was wrong.
