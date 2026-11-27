"""Starter code for Lab 10: Compress and Measure.

Run this file once, unmodified, to confirm your environment works. It trains nothing. It loads the 8 by 8
digits, times a small untrained network, measures its size and peak memory the way the lab requires, and
prints one line for each. It takes a few seconds. You write everything about the models and the compression:
training, post-training quantization, distillation or pruning, the experiments, the slice evaluation, the model
card and every table. The starter contains none of them.

What is provided
    set_seed()            seeds numpy and torch together
    load_digits_split()   the 8 by 8 digits as float tensors in [0, 1], 64 values per image, fixed split
    time_model()          median and 95th percentile time (ms) of one forward pass, with warm-up
    size_kb()             size on disk (KB) of anything torch.save can write
    peak_memory_mb()      extra resident memory (MB) used by loading a saved model and running one batch,
                          measured in a fresh Python process so that other models do not contaminate it
    accuracy()            accuracy of a model on a split
    plot_tradeoff()       accuracy against a cost on one axis, every configuration labelled

What you write
    the model you compress (a model you built earlier in this course, or a multilayer perceptron on the
    digits), its training, the post-training quantization, distillation or pruning, the combined model, every
    measurement table, the slice evaluation and the model card.

Requirements: torch, numpy, scikit-learn, matplotlib, psutil. No downloads. A laptop CPU is enough.
"""
import os, subprocess, sys, tempfile, time, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)


def load_digits_split(seed=0, test_fraction=0.2):
    d = load_digits()
    X = (d.data / 16.0).astype(np.float32); y = d.target.astype(np.int64)
    idx = np.random.RandomState(seed).permutation(len(X)); n = int(len(X) * test_fraction)
    te, tr = idx[:n], idx[n:]
    return torch.tensor(X[tr]), torch.tensor(y[tr]), torch.tensor(X[te]), torch.tensor(y[te])


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def time_model(model, x, repeats=300, warmup=30, threads=1):
    """Median and 95th percentile (ms) of one forward pass on the batch x. Report the batch size and the thread count with it."""
    torch.set_num_threads(threads); model.eval(); ts = []
    with torch.no_grad():
        for _ in range(warmup): model(x)
        for _ in range(repeats):
            t = time.perf_counter(); model(x); ts.append((time.perf_counter() - t) * 1e3)
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))


def size_kb(obj):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f: path = f.name
    torch.save(obj, path); s = os.path.getsize(path) / 1024; os.remove(path); return s


_CHILD = r'''
import sys, psutil, torch
torch.set_num_threads(1)
p = psutil.Process()
path, batch = sys.argv[1], int(sys.argv[2])
x = torch.rand(batch, 64)
base = p.memory_info().rss
m = torch.load(path, weights_only=False); m.eval()
with torch.no_grad():
    for _ in range(3): m(x)
print((p.memory_info().rss - base) / 2**20)
'''


def peak_memory_mb(model, batch=256, repeats=5):
    """Extra resident memory (MB) from loading `model` (saved whole with torch.save) and running a batch of `batch`,
    median of `repeats` fresh processes. Memory of this size is noisy, so read differences of less than about 1 MB as zero."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f: path = f.name
    torch.save(model, path); out = []
    for _ in range(repeats):
        r = subprocess.run([sys.executable, "-c", _CHILD, path, str(batch)], capture_output=True, text=True)
        out.append(float(r.stdout.strip().splitlines()[-1]))
    os.remove(path); return float(np.median(out))


def plot_tradeoff(rows, cost_key, path, title=""):
    """rows: list of dicts with 'name', 'accuracy' and cost_key. Saves a scatter plot with every point labelled."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in rows:
        ax.scatter(r[cost_key], r["accuracy"], color="#1C3D6E"); ax.annotate(r["name"], (r[cost_key], r["accuracy"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(cost_key); ax.set_ylabel("test accuracy"); ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    set_seed(0)
    Xtr, ytr, Xte, yte = load_digits_split(0)
    net = nn.Sequential(nn.Linear(64, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))
    print("train", tuple(Xtr.shape), "test", tuple(Xte.shape))
    print("untrained accuracy %.3f (about 0.1 is expected)" % accuracy(net, Xte, yte))
    p50, p95 = time_model(net, Xte[:1]); print("batch 1: median %.3f ms, 95th percentile %.3f ms" % (p50, p95))
    p50, p95 = time_model(net, Xte[:32]); print("batch 32: median %.3f ms, 95th percentile %.3f ms" % (p50, p95))
    print("size on disk %.0f KB" % size_kb(net)); print("extra memory with a batch of 256: %.1f MB" % peak_memory_mb(net))
