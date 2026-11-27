"""Shared pieces for Lab 10: the model, its (hand-written) training loop, evaluation and the measurement protocol.

Everything that is compared in the lab goes through the functions here, so two configurations differ only in the thing
being tested: same data split, same optimiser settings, same epochs, same batch sizes, thread count, warm-up and repeats.
"""
import json
import os
import platform
import sys
import warnings

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

import lab10_starter as S

# torch.ao.quantization still works in this torch build but prints a deprecation notice on every call; the README discloses it.
warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")

SEEDS = (0, 1, 2)
SPLIT_SEED = 0                      # the starter's fixed split; the seeds below change initialisation and batch order only
TEACHER_HIDDEN = (1024, 1024)       # the fixed starting point: MLP 64-1024-1024-10
STUDENT_HIDDEN = (128, 128)         # the distilled student: MLP 64-128-128-10
EPOCHS, LR, BATCH = 60, 0.003, 64   # Adam, the same for every model that is trained
TIMING_BATCHES = (1, 32)
REPEATS, WARMUP, THREADS = 300, 30, 1
MEMORY_BATCH, MEMORY_REPEATS = 256, 5
CLASSES = tuple(range(10))
ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE, RESULTS, FIGURES = (os.path.join(ROOT, d) for d in ("cache", "results", "figures"))
for _d in (CACHE, RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)


def load_data():
    return S.load_digits_split(SPLIT_SEED)


def build_mlp(hidden):
    layers, width = [], 64
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, 10))


def label_loss(logits, y, idx):
    return F.cross_entropy(logits, y)


def train_model(hidden, seed, Xtr, ytr, loss_fn=label_loss):
    """Adam, lr 0.003, batch 64, 60 epochs, a fresh shuffle each epoch. loss_fn(logits, labels, row_indices) -> scalar.
    Seeding happens first, so the initial weights and the batch order depend only on (hidden, seed), never on loss_fn."""
    torch.set_num_threads(1)
    S.set_seed(seed)
    model = build_mlp(hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xtr))
        for start in range(0, len(Xtr), BATCH):
            idx = order[start:start + BATCH]
            loss = loss_fn(model(Xtr[idx]), ytr[idx], idx)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    model.eval()
    return model


def predictions(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).argmax(1)


def per_class_accuracy(pred, y):
    """Accuracy within each true class, and the number of test images of that class."""
    return [float((pred[y == c] == c).float().mean()) for c in CLASSES], [int((y == c).sum()) for c in CLASSES]


def summarise(model, data):
    """Accuracy on train and test (the headline number is the TEST one), per-class test accuracy and the test predictions."""
    Xtr, ytr, Xte, yte = data
    pred = predictions(model, Xte)
    per_class, counts = per_class_accuracy(pred, yte)
    return {"test_accuracy": S.accuracy(model, Xte, yte), "train_accuracy": S.accuracy(model, Xtr, ytr),
            "per_class_accuracy": per_class, "class_counts": counts, "test_predictions": pred.tolist()}


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def model_path(key, seed):
    return os.path.join(CACHE, f"{key}_s{seed}.pt")


def save_model(model, key, seed):
    torch.save(model, model_path(key, seed))      # saved whole: the starter's memory probe loads it with weights_only=False


def load_model(key, seed):
    return torch.load(model_path(key, seed), weights_only=False).eval()


def is_quantized(model):
    return any(type(m).__module__.startswith("torch.ao.nn.quantized") for m in model.modules())


def write_json(name, obj):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1)


def read_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def environment_info():
    cpu = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor() or "unknown"
    import matplotlib, sklearn
    return {"cpu_model": cpu, "logical_cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "platform": platform.platform(), "python": sys.version.split()[0], "torch": torch.__version__,
            "numpy": np.__version__, "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
            "psutil": psutil.__version__, "quantized_engine": torch.backends.quantized.engine,
            "timing_threads": THREADS, "gpu_used": False}
