"""Piece 4: the cost table, every comparison judged by the decision rule, and the accuracy-versus-latency figure.

Reads results/baseline.json, quantize.json, compress.json and results/timing/*_pass{1,2}.json. Writes results/table.json,
results/table.md and figures/accuracy_vs_latency.png and figures/accuracy_vs_size.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from common import FIGURES, SEEDS, read_json, write_json
from rules import accuracy_verdict, latency_verdict, memory_verdict, size_verdict

ROWS = [("baseline", "baseline float32 (64-1024-1024-10)"), ("quantized", "baseline + int8"),
        ("distilled", "distilled student float32 (64-128-128-10)"), ("distilled_quantized", "distilled + int8"),
        ("labels_only", "control: label-only student float32"), ("labels_only_quantized", "control: label-only student + int8")]
COMPARISONS = [("quantized", "baseline"), ("distilled", "baseline"), ("distilled_quantized", "baseline"),
               ("distilled", "labels_only"), ("distilled_quantized", "labels_only_quantized"),
               ("distilled_quantized", "distilled"), ("distilled_quantized", "quantized")]
STATS = [("batch1_p50_ms", "batch 1 median"), ("batch1_p95_ms", "batch 1 p95"), ("batch32_p50_ms", "batch 32 median"), ("batch32_p95_ms", "batch 32 p95")]


def accuracies():
    base, quant, comp = read_json("baseline.json")["seeds"], read_json("quantize.json")["seeds"], read_json("compress.json")["seeds"]
    out = {"baseline": [base[str(s)]["test_accuracy"] for s in SEEDS], "quantized": [quant[str(s)]["test_accuracy"] for s in SEEDS]}
    for key in ("distilled", "distilled_quantized", "labels_only", "labels_only_quantized"):
        out[key] = [comp[str(s)][key]["test_accuracy"] for s in SEEDS]
    return out


def costs():
    return {key: [read_json(f"timing/{key}_pass{p}.json") for p in (1, 2)] for key, _ in ROWS}


def build():
    acc, cost = accuracies(), costs()
    rows = {}
    for key, label in ROWS:
        p1, p2 = cost[key]
        rows[key] = {"label": label, "accuracy_by_seed": acc[key], "accuracy_mean": float(np.mean(acc[key])),
                     "accuracy_min": min(acc[key]), "accuracy_max": max(acc[key]), "size_kb": p1["size_kb"],
                     "size_kb_pass2": p2["size_kb"], **{f"{s}_pass{i + 1}": c[s] for i, c in enumerate((p1, p2)) for s, _ in STATS},
                     "memory_mb_pass1": p1["memory_mb_batch256"], "memory_mb_pass2": p2["memory_mb_batch256"],
                     "load_average_pass1": p1["load_average_1min_before"], "load_average_pass2": p2["load_average_1min_before"]}
    verdicts = []
    for a, b in COMPARISONS:
        ra, rb = rows[a], rows[b]
        v = {"a": a, "b": b, "accuracy": accuracy_verdict(ra["accuracy_by_seed"], rb["accuracy_by_seed"]),
             "size": size_verdict(ra["size_kb"], rb["size_kb"]),
             "memory": memory_verdict((ra["memory_mb_pass1"], ra["memory_mb_pass2"]), (rb["memory_mb_pass1"], rb["memory_mb_pass2"]))}
        for s, _ in STATS:
            v[s] = latency_verdict((ra[s + "_pass1"], ra[s + "_pass2"]), (rb[s + "_pass1"], rb[s + "_pass2"]))
        verdicts.append(v)
    return rows, verdicts


def markdown(rows, verdicts):
    names = dict(ROWS)
    t1 = ["| Configuration | acc seed 0 | acc seed 1 | acc seed 2 | range | size on disk (KB) | extra memory, batch 256, pass 1 / pass 2 (MB) |",
          "|---|---|---|---|---|---|---|"]
    for key, _ in ROWS:
        r = rows[key]
        t1.append("| %s | %.4f | %.4f | %.4f | %.4f to %.4f | %.0f | %.1f / %.1f |" % (
            r["label"], *r["accuracy_by_seed"], r["accuracy_min"], r["accuracy_max"], r["size_kb"], r["memory_mb_pass1"], r["memory_mb_pass2"]))
    t2 = ["| Configuration | b1 median p1 / p2 | b1 p95 p1 / p2 | b32 median p1 / p2 | b32 p95 p1 / p2 |", "|---|---|---|---|---|"]
    for key, _ in ROWS:
        r = rows[key]
        t2.append("| %s | " % r["label"] + " | ".join("%.3f / %.3f" % (r[s + "_pass1"], r[s + "_pass2"]) for s, _ in STATS) + " |")
    t3 = ["| A vs B | accuracy | size | memory | b1 median | b1 p95 | b32 median | b32 p95 |", "|---|---|---|---|---|---|---|---|"]
    for v in verdicts:
        t3.append("| %s vs %s | %s | %s | %s | %s | %s | %s | %s |" % (v["a"], v["b"], v["accuracy"], v["size"], v["memory"],
                  *(v[s] for s, _ in STATS)))
    return "\n".join(["Cost table, part 1: accuracy of every seed, size, memory (all cost columns: seed 0 model).", "", *t1, "",
                      "Cost table, part 2: latency in ms, one thread, pass 1 (p1) and pass 2 (p2).", "", *t2, "",
                      "Cost table, part 3: every comparison judged by the decision rule (A relative to B).", "", *t3, ""])


def plots(rows):
    colours = {"baseline": "#1C3D6E", "quantized": "#2E86AB", "distilled": "#B5651D", "distilled_quantized": "#7A1F5C",
               "labels_only": "#6B6B6B", "labels_only_quantized": "#A8A8A8"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, b in zip(axes, (1, 32)):
        for key, _ in ROWS:
            r = rows[key]
            x = [r[f"batch{b}_p50_ms_pass1"], r[f"batch{b}_p50_ms_pass2"]]
            m = np.mean(x)
            ax.errorbar(m, r["accuracy_mean"], xerr=[[m - min(x)], [max(x) - m]], yerr=[[r["accuracy_mean"] - r["accuracy_min"]], [r["accuracy_max"] - r["accuracy_mean"]]],
                        fmt="o", color=colours[key], capsize=3)
            ax.annotate(key, (m, r["accuracy_mean"]), fontsize=8, xytext=(5, 5 if key != "labels_only_quantized" else -11), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("median latency, batch %d, 1 thread (ms, log scale)" % b); ax.grid(alpha=0.3)
        ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.3] if b == 1 else [0.03, 0.05, 0.1, 0.3, 0.5, 1.0])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("test accuracy (mean of 3 seeds, bar = range)")
    fig.suptitle("Accuracy against latency, every row of the cost table (horizontal bar = the two timing passes)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "accuracy_vs_latency.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for key, _ in ROWS:
        r = rows[key]
        ax.errorbar(r["size_kb"], r["accuracy_mean"], yerr=[[r["accuracy_mean"] - r["accuracy_min"]], [r["accuracy_max"] - r["accuracy_mean"]]],
                    fmt="o", color=colours[key], capsize=3)
        ax.annotate(key, (r["size_kb"], r["accuracy_mean"]), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("size on disk (KB, log scale)"); ax.set_ylabel("test accuracy (mean; bar = min to max)"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "accuracy_vs_size.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    rows, verdicts = build()
    write_json("table.json", {"rows": rows, "comparisons": verdicts})
    text = markdown(rows, verdicts)
    with open(os.path.join(os.path.dirname(FIGURES), "results", "table.md"), "w") as f:
        f.write(text)
    plots(rows)
    print(text)
