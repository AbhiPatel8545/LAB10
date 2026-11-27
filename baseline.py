"""Piece 1 (training half): the fixed starting point, an MLP 64-1024-1024-10 trained on the digits for three seeds.

Writes results/baseline.json (accuracy and per-class accuracy of every seed) and caches the three trained models.
The cost measurements (size, memory, latency) are taken by measure.py, in two separate passes.
"""
from common import (EPOCHS, LR, BATCH, SEEDS, TEACHER_HIDDEN, environment_info, load_data, n_parameters, save_model, summarise,
                    train_model, write_json)

if __name__ == "__main__":
    data = load_data()
    Xtr, ytr, Xte, yte = data
    print("train", tuple(Xtr.shape), "test", tuple(Xte.shape))
    out = {"architecture": "64-%s-10" % "-".join(map(str, TEACHER_HIDDEN)), "epochs": EPOCHS, "optimizer": "Adam", "lr": LR,
           "batch_size": BATCH, "environment": environment_info(), "seeds": {}}
    for seed in SEEDS:
        model = train_model(TEACHER_HIDDEN, seed, Xtr, ytr)
        save_model(model, "baseline", seed)
        out["parameters"] = n_parameters(model)
        out["seeds"][str(seed)] = summarise(model, data)
        r = out["seeds"][str(seed)]
        print("seed %d: test accuracy %.4f (train accuracy %.4f)" % (seed, r["test_accuracy"], r["train_accuracy"]))
    write_json("baseline.json", out)
