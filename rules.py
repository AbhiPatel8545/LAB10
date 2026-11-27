"""The decision rule of DECISION_RULE.md as code. Every comparison in table.py and slices.py goes through these functions."""
import numpy as np

LATENCY_MARGIN = 0.10      # a latency difference must also exceed 10% of the slower configuration
MEMORY_FLOOR_MB = 1.0      # below this a memory difference is read as zero (the starter's advice)
SIZE_MARGIN = 0.01         # a size difference must exceed 1%


def accuracy_verdict(a, b):
    """a, b: lists of per-seed accuracies. 'more accurate' only if every seed of a beats every seed of b; 'less accurate' if the reverse."""
    if min(a) > max(b):
        return "more accurate"
    if max(a) < min(b):
        return "less accurate"
    return "not distinguishable"


def latency_verdict(a, b):
    """a, b: (pass 1, pass 2) values in ms of the same statistic and batch. 'faster' only if the mean difference exceeds both
    configurations' own gap between the two passes, A is faster in each pass, and the difference exceeds 10% of the slower mean."""
    ma, mb = np.mean(a), np.mean(b)
    gap = max(abs(a[0] - a[1]), abs(b[0] - b[1]))
    big = abs(ma - mb) > gap and abs(ma - mb) > LATENCY_MARGIN * max(ma, mb)
    if big and a[0] < b[0] and a[1] < b[1]:
        return "faster"
    if big and a[0] > b[0] and a[1] > b[1]:
        return "slower"
    return "not distinguishable"


def memory_verdict(a, b):
    """a, b: (pass 1, pass 2) extra memory in MB."""
    d = [x - y for x, y in zip(a, b)]
    if all(abs(x) < MEMORY_FLOOR_MB for x in d) or np.mean(np.abs(d)) < MEMORY_FLOOR_MB:
        return "zero (under 1 MB)"
    if all(x < 0 for x in d):
        return "lower"
    if all(x > 0 for x in d):
        return "higher"
    return "unstable sign"


def size_verdict(a, b):
    if abs(a - b) <= SIZE_MARGIN * max(a, b):
        return "same"
    return "smaller" if a < b else "larger"


def class_change(compressed_by_seed, baseline_by_seed):
    """Both lists have one per-class accuracy vector per seed. Returns, per class, the mean paired change, the baseline's seed spread
    (max - min), and whether the change is flagged (|change| larger than the spread)."""
    comp, base = np.array(compressed_by_seed), np.array(baseline_by_seed)
    change = (comp - base).mean(axis=0)
    spread = base.max(axis=0) - base.min(axis=0)
    return change.tolist(), spread.tolist(), (np.abs(change) > spread + 1e-12).tolist()
