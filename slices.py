"""Piece 5 (and the class/layer part of piece 2): per-class accuracy of the baseline and the compressed models, judged by the decision rule.

Reads results/*.json, writes results/slices.json, results/slices.md and figures/per_class_accuracy.png. The slice evaluation is
written here (no library): per-class accuracy is the share of the test images of one true class that the model gets right.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, FIGURES, RESULTS, SEEDS, read_json, write_json
from rules import accuracy_verdict, class_change

MODELS = ["baseline", "quantized", "distilled", "distilled_quantized", "labels_only", "labels_only_quantized"]
MOST_COMPRESSED = "distilled_quantized"


def per_class_by_seed():
    base, quant, comp = read_json("baseline.json")["seeds"], read_json("quantize.json")["seeds"], read_json("compress.json")["seeds"]
    out = {"baseline": [base[str(s)]["per_class_accuracy"] for s in SEEDS], "quantized": [quant[str(s)]["per_class_accuracy"] for s in SEEDS]}
    for key in MODELS[2:]:
        out[key] = [comp[str(s)][key]["per_class_accuracy"] for s in SEEDS]
    counts = base["0"]["class_counts"]
    return out, counts


def analyse():
    pc, counts = per_class_by_seed()
    headline = {k: [read for read in v] for k, v in {}.items()}
    mean = {k: np.mean(v, axis=0) for k, v in pc.items()}
    result = {"class_counts": counts, "models": {}}
    for key in MODELS:
        worst = int(np.argmin(mean[key]))
        result["models"][key] = {"per_class_by_seed": pc[key], "per_class_mean": mean[key].tolist(), "worst_class": worst,
                                 "worst_class_mean": float(mean[key][worst]), "worst_class_by_seed": [float(v[worst]) for v in pc[key]],
                                 "worst_class_min_over_seeds_per_seed_worst": [float(min(v)) for v in pc[key]]}
        if key != "baseline":
            change, spread, flagged = class_change(pc[key], pc["baseline"])
            result["models"][key].update({"change_vs_baseline": change, "baseline_seed_spread": spread, "flagged": flagged,
                                          "flagged_classes": [c for c in CLASSES if flagged[c]],
                                          "images_changed_per_class": [round(change[c] * counts[c], 2) for c in CLASSES]})
    q = read_json("quantize.json")["seeds"]
    base = read_json("baseline.json")["seeds"]
    base_acc = [base[str(s)]["test_accuracy"] for s in SEEDS]
    layers = {}
    for name, label in (("0", "layer 0 (64 to 1024)"), ("2", "layer 2 (1024 to 1024)"), ("4", "layer 4 (1024 to 10)")):
        acc = [q[str(s)]["accuracy_when_only_this_layer_is_quantized"][name] for s in SEEDS]
        layers[label] = {"accuracy_by_seed": acc, "verdict_vs_baseline": accuracy_verdict(acc, base_acc),
                         "change_vs_baseline_mean": float(np.mean(np.array(acc) - np.array(base_acc))),
                         "baseline_seed_spread": max(base_acc) - min(base_acc)}
    result["quantize_one_layer_at_a_time"] = layers
    # would the headline have shown it?
    comp = result["models"][MOST_COMPRESSED]
    headline_base = [base[str(s)]["test_accuracy"] for s in SEEDS]
    cs = read_json("compress.json")["seeds"]
    headline_comp = [cs[str(s)][MOST_COMPRESSED]["test_accuracy"] for s in SEEDS]
    result["headline"] = {"baseline_by_seed": headline_base, MOST_COMPRESSED + "_by_seed": headline_comp,
                          "verdict": accuracy_verdict(headline_comp, headline_base),
                          "worst_class_baseline": result["models"]["baseline"]["worst_class"],
                          "worst_class_compressed": comp["worst_class"],
                          "worst_class_drop_points": 100 * (result["models"]["baseline"]["worst_class_mean"] - comp["worst_class_mean"])}
    return result


def markdown(r):
    n = r["class_counts"]
    lines = ["Per-class test accuracy, mean over seeds 0, 1, 2 (min to max in brackets). Test images per class: " + ", ".join(
        "%d: %d" % (c, n[c]) for c in CLASSES), "", "| class | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for c in CLASSES:
        cells = []
        for key in MODELS:
            v = [s[c] for s in r["models"][key]["per_class_by_seed"]]
            cells.append("%.3f (%.3f to %.3f)" % (np.mean(v), min(v), max(v)))
        lines.append("| %d | " % c + " | ".join(cells) + " |")
    lines += ["", "Classes flagged by the decision rule (mean paired change larger than the baseline's own seed-to-seed spread for that class):", "",
              "| model | flagged classes (change in points / images, baseline spread in points) | worst class (mean accuracy) |", "|---|---|---|"]
    for key in MODELS[1:]:
        m = r["models"][key]
        flagged = "; ".join("class %d: %+.1f pts = %+.1f images, spread %.1f pts" % (c, 100 * m["change_vs_baseline"][c], m["images_changed_per_class"][c],
                            100 * m["baseline_seed_spread"][c]) for c in m["flagged_classes"]) or "none"
        lines.append("| %s | %s | class %d (%.3f) |" % (key, flagged, m["worst_class"], m["worst_class_mean"]))
    b = r["models"]["baseline"]
    lines.append("| baseline | n/a | class %d (%.3f) |" % (b["worst_class"], b["worst_class_mean"]))
    lines += ["", "Quantizing one layer at a time (baseline models, test accuracy by seed):", "", "| layer quantized | seed 0 | seed 1 | seed 2 | verdict vs float baseline |", "|---|---|---|---|---|"]
    for name, v in r["quantize_one_layer_at_a_time"].items():
        lines.append("| %s | %.4f | %.4f | %.4f | %s |" % (name, *v["accuracy_by_seed"], v["verdict_vs_baseline"]))
    return "\n".join(lines) + "\n"


def plot(r):
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.38
    for i, (key, colour) in enumerate((("baseline", "#1C3D6E"), (MOST_COMPRESSED, "#7A1F5C"))):
        by_seed = np.array(r["models"][key]["per_class_by_seed"])
        mean = by_seed.mean(axis=0)
        x = np.arange(10) + (i - 0.5) * width
        ax.bar(x, mean, width, color=colour, label=key, yerr=[mean - by_seed.min(axis=0), by_seed.max(axis=0) - mean], capsize=2)
    ax.set_xticks(range(10)); ax.set_xlabel("true digit class"); ax.set_ylabel("accuracy within the class")
    ax.set_ylim(0.85, 1.06); ax.legend(loc="upper center", ncol=2); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-class test accuracy, mean of 3 seeds (black bar = min to max); y axis starts at 0.85")
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "per_class_accuracy.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    result = analyse()
    write_json("slices.json", result)
    text = markdown(result)
    with open(os.path.join(RESULTS, "slices.md"), "w") as f:
        f.write(text)
    plot(result)
    print(text)
    print("headline:", result["headline"])
