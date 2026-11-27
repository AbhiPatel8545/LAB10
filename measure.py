"""Cost measurements (pieces 1, 2, 4): size on disk, extra memory at batch 256, median and 95th-percentile latency at batch 1 and 32.

    python measure.py --pass 1 baseline quantized      measure these models (seed 0) and write results/timing/<name>_pass1.json

Every model gets exactly the same protocol: one thread, 30 warm-up calls, 300 timed calls per batch size, memory in five fresh
processes (the starter's functions). The same measurement is run twice, in two separate passes at different times of the run;
pass 2 visits the models in the reverse order of pass 1, so an order effect would show up as a gap between the passes.
"""
import argparse
import os
import time

import psutil
import torch

import lab10_starter as S
from common import MEMORY_BATCH, MEMORY_REPEATS, REPEATS, RESULTS, THREADS, TIMING_BATCHES, WARMUP, environment_info, is_quantized, \
    load_data, load_model, write_json

QUANTIZED_KEYS = ("quantized", "distilled_quantized", "labels_only_quantized")


def measure_model(key, pass_id, seed=0):
    model = load_model(key, seed)
    assert is_quantized(model) == (key in QUANTIZED_KEYS), f"{key}: the model is not the kind its name says"   # never time the wrong one
    Xte = load_data()[2]
    load_before = os.getloadavg()[0]
    cpu_before = psutil.cpu_percent(interval=1.0)           # what else is running, over one second before the timings
    row = {"model": key, "pass": pass_id, "seed": seed, "threads": THREADS, "warmup": WARMUP, "repeats": REPEATS,
           "load_average_1min_before": load_before, "cpu_percent_before": cpu_before, "unix_time": time.time()}
    for b in TIMING_BATCHES:
        p50, p95 = S.time_model(model, Xte[:b], repeats=REPEATS, warmup=WARMUP, threads=THREADS)
        row[f"batch{b}_p50_ms"], row[f"batch{b}_p95_ms"] = p50, p95
    row["size_kb"] = S.size_kb(model)
    row["memory_mb_batch256"] = S.peak_memory_mb(model, batch=MEMORY_BATCH, repeats=MEMORY_REPEATS)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="pass_id", type=int, required=True, choices=(1, 2))
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    os.makedirs(os.path.join(RESULTS, "timing"), exist_ok=True)
    keys = list(args.models) if args.pass_id == 1 else list(reversed(args.models))
    for key in keys:
        row = measure_model(key, args.pass_id)
        row["environment"] = environment_info()
        write_json(f"timing/{key}_pass{args.pass_id}.json", row)
        print("%-22s pass %d | batch 1: p50 %.3f p95 %.3f ms | batch 32: p50 %.3f p95 %.3f ms | %.0f KB | extra memory %.1f MB | load avg %.2f, cpu %.0f%%" % (
            key, args.pass_id, row["batch1_p50_ms"], row["batch1_p95_ms"], row["batch32_p50_ms"], row["batch32_p95_ms"],
            row["size_kb"], row["memory_mb_batch256"], row["load_average_1min_before"], row["cpu_percent_before"]))
