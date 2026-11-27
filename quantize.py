"""Piece 2: post-training dynamic quantization of the Linear layers to int8, with real integer kernels.

Uses torch.ao.quantization.quantize_dynamic (the library supplies the integer kernels, nothing else). Writes results/quantize.json:
accuracy and per-class accuracy of every seed, agreement with the float model, what is int8 and what stays float, and the accuracy
when only one layer at a time is quantized.
"""
import torch
import torch.nn as nn
from torch.ao.quantization import quantize_dynamic

from common import SEEDS, is_quantized, load_data, load_model, predictions, save_model, summarise, write_json


def quantize(model, names=None):
    """Int8 weights for the Linear layers (all of them, or only the submodules called `names`). Returns a copy."""
    q = quantize_dynamic(model, set(names) if names else {nn.Linear}, dtype=torch.qint8)
    assert is_quantized(q), "quantize_dynamic returned a float model"
    return q


def describe_storage(q):
    """What is stored as int8 and what stays float, read from the quantized model itself."""
    layers = []
    for name, m in q.named_children():
        if is_quantized(m):
            w, b = m.weight(), m.bias()
            layers.append({"layer": name, "weight_dtype": str(w.dtype), "weight_elements": w.numel(), "weight_scheme": str(w.qscheme()),
                           "weight_scale": float(w.q_scale()), "int8_min": int(w.int_repr().min()), "int8_max": int(w.int_repr().max()),
                           "bias_dtype": str(b.dtype), "bias_elements": b.numel()})
    return layers


def integer_ops_used(q, x):
    """Names of the operators that run during one forward pass (torch profiler), to show which ones are the integer kernels."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        with torch.no_grad():
            q(x)
    return sorted({e.key for e in prof.key_averages() if e.key.startswith(("quantized::", "aten::relu", "aten::linear"))})


if __name__ == "__main__":
    data = load_data()
    Xte, yte = data[2], data[3]
    out = {"engine": torch.backends.quantized.engine, "seeds": {}}
    for seed in SEEDS:
        base = load_model("baseline", seed)
        q = quantize(base)
        save_model(q, "quantized", seed)
        r = summarise(q, data)
        r["agreement_with_float_model"] = float((predictions(q, Xte) == predictions(base, Xte)).float().mean())
        with torch.no_grad():
            r["max_abs_logit_difference"] = float((q(Xte) - base(Xte)).abs().max())
        r["accuracy_when_only_this_layer_is_quantized"] = {
            name: summarise(quantize(base, [name]), data)["test_accuracy"] for name in ("0", "2", "4")}
        out["seeds"][str(seed)] = r
        print("seed %d: quantized test accuracy %.4f, agrees with float model on %.4f of test images, per-layer-only %s" % (
            seed, r["test_accuracy"], r["agreement_with_float_model"], r["accuracy_when_only_this_layer_is_quantized"]))
    q0 = load_model("quantized", 0)
    out["storage_seed0"] = describe_storage(q0)
    out["operators_in_one_forward_pass_seed0"] = integer_ops_used(q0, Xte[:32])
    out["float_layers_left"] = [type(m).__name__ for m in q0 if not is_quantized(m)]
    print("storage:", out["storage_seed0"])
    print("operators:", out["operators_in_one_forward_pass_seed0"], "| modules left in float:", out["float_layers_left"])
    write_json("quantize.json", out)
