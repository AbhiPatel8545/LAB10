"""Sanity checks on the pieces the lab says to write by hand and on the measurement protocol. Run after compress.py. Raises on failure."""
import subprocess
import sys

import torch
import torch.nn.functional as F

import lab10_starter as S
from common import (CACHE, SEEDS, STUDENT_HIDDEN, TEACHER_HIDDEN, build_mlp, is_quantized, load_data, load_model, predictions, read_json,
                    summarise, train_model)
from compress import ALPHA, TEMPERATURE, distillation_loss

if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_data()
    # 1. data: the split is fixed, disjoint, the right size, and in [0, 1]
    assert (len(Xtr), len(Xte)) == (1438, 359) and 0 <= float(Xtr.min()) and float(Xtr.max()) <= 1 and float(Xte.max()) <= 1
    rows_tr = {tuple(r) for r in Xtr.tolist()}
    print("1. split: 1438 train / 359 test, values in [0,1]; test images that also appear (identical pixels) in train: %d" % sum(tuple(r) in rows_tr for r in Xte.tolist()))
    # 2. the hand-written distillation loss against the library's KL divergence, and its limiting cases
    torch.manual_seed(0)
    s, t, y = torch.randn(32, 10), torch.randn(32, 10), torch.randint(0, 10, (32,))
    ref = ALPHA * TEMPERATURE ** 2 * F.kl_div(F.log_softmax(s / TEMPERATURE, 1), F.softmax(t / TEMPERATURE, 1), reduction="batchmean") + (1 - ALPHA) * F.cross_entropy(s, y)
    assert torch.allclose(distillation_loss(s, t, y), ref, atol=1e-6)
    assert float(distillation_loss(t, t, y, alpha=1.0)) < 1e-6, "KL of a distribution with itself must be 0"
    assert torch.allclose(distillation_loss(s, t, y, alpha=0.0), F.cross_entropy(s, y), atol=1e-6)
    s_req = s.clone().requires_grad_(True); t_req = t.clone().requires_grad_(True)
    distillation_loss(s_req, t_req.detach(), y).backward()
    assert s_req.grad is not None and t_req.grad is None
    print("2. distillation loss: equals the library KL-divergence formula (%.6f), 0 for identical logits, equals plain cross-entropy at alpha=0" % float(ref))
    # 3. the two students start from identical weights, so only the loss differs
    S.set_seed(0); a = build_mlp(STUDENT_HIDDEN); S.set_seed(0); b = build_mlp(STUDENT_HIDDEN)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    print("3. students: identical initial weights for the same seed")
    # 4. training is deterministic: retraining the seed-0 baseline reproduces the saved model's test predictions exactly
    again = train_model(TEACHER_HIDDEN, 0, Xtr, ytr)
    assert torch.equal(predictions(again, Xte), predictions(load_model("baseline", 0), Xte))
    print("4. retraining baseline seed 0 gives the same test predictions as the saved model")
    # 5. every model that is called quantized is quantized, differs from its float original, and is still quantized after being loaded in a fresh process
    for float_key, q_key in (("baseline", "quantized"), ("distilled", "distilled_quantized"), ("labels_only", "labels_only_quantized")):
        f, q = load_model(float_key, 0), load_model(q_key, 0)
        assert not is_quantized(f) and is_quantized(q)
        with torch.no_grad():
            diff = float((f(Xte) - q(Xte)).abs().max())
        assert diff > 0, "quantized and float outputs are identical, so the float model may have been measured"
        child = subprocess.run([sys.executable, "-c", "import torch; m = torch.load(r'%s', weights_only=False); print(type(m[0]).__module__)" % (
            CACHE + "/%s_s0.pt" % q_key)], capture_output=True, text=True)
        assert "quantized.dynamic" in child.stdout, child.stdout + child.stderr
        print("5. %-22s quantized layers present, max |logit difference| to float %.4f, loads as %s" % (q_key, diff, child.stdout.strip().splitlines()[-1]))
    # 6. the measurement protocol was identical for every model, pass and batch
    protocols = set()
    for key in ("baseline", "quantized", "distilled", "labels_only", "distilled_quantized", "labels_only_quantized"):
        for p in (1, 2):
            r = read_json(f"timing/{key}_pass{p}.json")
            protocols.add((r["threads"], r["warmup"], r["repeats"], r["seed"]))
    assert len(protocols) == 1, protocols
    print("6. timing protocol (threads, warm-up, repeats, seed) identical in all 12 timing files:", protocols.pop())
    # 7. the headline numbers in the result files are test accuracies (they differ from the train accuracies)
    base = read_json("baseline.json")["seeds"]["0"]
    assert abs(base["test_accuracy"] - S.accuracy(load_model("baseline", 0), Xte, yte)) < 1e-9 and base["train_accuracy"] != base["test_accuracy"]
    print("7. headline = accuracy on the 359 test images (baseline seed 0: test %.4f, train %.4f)" % (base["test_accuracy"], base["train_accuracy"]))
    print("all checks passed")
