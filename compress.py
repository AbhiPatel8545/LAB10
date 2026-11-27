"""Pieces 3 and 4: distillation (written by hand) and the combined model (distilled student, then int8 quantization).

For each seed: the baseline of that seed is the teacher. Two students with the same architecture, the same initial weights and the same batch order
are trained, one on the distillation loss and one on labels only (the control). Both are then quantized with the piece-2 function.
Writes results/compress.json.
"""
import torch
import torch.nn.functional as F

from common import SEEDS, STUDENT_HIDDEN, label_loss, load_data, load_model, n_parameters, predictions, save_model, summarise, train_model, \
    write_json
from quantize import quantize

TEMPERATURE, ALPHA = 4.0, 0.7           # fixed before any student was trained (see PREDICTION.md); not tuned on the test set


def distillation_loss(student_logits, teacher_logits, labels, temperature=TEMPERATURE, alpha=ALPHA):
    """alpha * T^2 * KL(softmax(teacher/T) || softmax(student/T)) + (1 - alpha) * cross-entropy(student, labels).
    The T^2 keeps the size of the soft-target gradient comparable when T changes (Hinton et al., 2015). The teacher is a constant."""
    log_p_student = F.log_softmax(student_logits / temperature, dim=1)
    log_p_teacher = F.log_softmax(teacher_logits / temperature, dim=1)
    kl = (log_p_teacher.exp() * (log_p_teacher - log_p_student)).sum(dim=1).mean()
    hard = F.nll_loss(F.log_softmax(student_logits, dim=1), labels)
    return alpha * temperature ** 2 * kl + (1 - alpha) * hard


if __name__ == "__main__":
    data = load_data()
    Xtr, ytr, Xte, yte = data
    out = {"student_architecture": "64-%s-10" % "-".join(map(str, STUDENT_HIDDEN)), "temperature": TEMPERATURE, "alpha": ALPHA, "seeds": {}}
    for seed in SEEDS:
        teacher = load_model("baseline", seed)
        with torch.no_grad():
            teacher_logits = teacher(Xtr)                # fixed training images, so the soft targets are computed once
        distilled = train_model(STUDENT_HIDDEN, seed, Xtr, ytr, lambda logits, y, idx: distillation_loss(logits, teacher_logits[idx], y))
        labels_only = train_model(STUDENT_HIDDEN, seed, Xtr, ytr, label_loss)
        row = {"parameters": n_parameters(distilled)}
        for key, model in (("distilled", distilled), ("labels_only", labels_only)):
            save_model(model, key, seed)
            q = quantize(model)
            save_model(q, key + "_quantized", seed)
            row[key] = summarise(model, data)
            row[key + "_quantized"] = summarise(q, data)
            row[key]["agreement_with_teacher"] = float((predictions(model, Xte) == predictions(teacher, Xte)).float().mean())
            row[key + "_quantized"]["agreement_with_float_student"] = float((predictions(q, Xte) == predictions(model, Xte)).float().mean())
        out["seeds"][str(seed)] = row
        print("seed %d: distilled %.4f | labels-only %.4f | distilled+int8 %.4f | labels-only+int8 %.4f   (teacher %.4f)" % (
            seed, row["distilled"]["test_accuracy"], row["labels_only"]["test_accuracy"], row["distilled_quantized"]["test_accuracy"],
            row["labels_only_quantized"]["test_accuracy"], summarise(teacher, data)["test_accuracy"]))
    write_json("compress.json", out)
