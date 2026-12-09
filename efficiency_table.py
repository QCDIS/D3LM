"""Efficiency table per dataset: latency and tokens/s of one request (batch 1), throughput, memory and energy.

    python efficiency_table.py              # all datasets; also prints LaTeX rows
    python efficiency_table.py code

Lat: seconds per request at batch 1. T/s: tokens/s of one request at batch 1. Corp T/s: tokens/s over the whole
set at batch 32. Mem: peak GPU memory at batch 1 (model footprint). E/Q and E/Tok: GPU energy per query and per
generated token at batch 32 (the setting of the break-even analysis). Fixed output length (EOS ignored).
Inputs: bench/<dataset>__<arch>.json (run_energy.sh) and bench/<dataset>__<arch>__bs1.json (run_latency.sh).
"""
import json
import os
import sys

ARCHS = [("teacher", "Teacher, BF16"), ("teacher_int8", "Teacher, INT8"), ("teacher_nf4", "Teacher, NF4"),
         ("teacher_awq", "Teacher, AWQ-INT4"), ("p14", "Pruned, 14 layers"), ("p7", "Pruned, 7 layers"),
         ("p5", "Pruned, 5 layers"), ("llama32-1b", "Llama-3.2-1B"), ("qwen25coder-1.5b", "Qwen2.5-Coder-1.5B"),
         ("qwen25-1.5b", "Qwen2.5-1.5B"), ("smollm2-1.7b", "SmolLM2-1.7B"), ("gemma3-1b", "Gemma-3-1B")]


def rec(path, bs):
    if not os.path.exists(path):
        return None
    return next((r["mean"] for r in json.load(open(path))["hf"] if r["batch_size"] == bs), None)


for ds in sys.argv[1:] or ["pubmedqa", "climate", "code"]:
    print(f"\n=== {ds}")
    print(f"{'model':22}{'Lat (s)':>9}{'T/s':>8}{'Corp T/s':>10}{'Mem GB':>8}{'E/Q (J)':>9}{'E/Tok (J)':>10}")
    tex = []
    for arch, label in ARCHS:
        b32, b1 = rec(f"bench/{ds}__{arch}.json", 32), rec(f"bench/{ds}__{arch}__bs1.json", 1)
        if b32 is None and b1 is None:
            continue
        lat = b1["seconds"] / b1["requests"] if b1 else None
        tps = b1["tokens_per_s"] if b1 else None
        mem = b1["peak_mem_gb"] if b1 else None
        corp, eq, et = (b32["tokens_per_s"], b32.get("j_per_request"), b32.get("j_per_token")) if b32 else (None,) * 3
        f = lambda v, p: "-" if v is None else f"{v:.{p}f}"
        print(f"{label:22}{f(lat, 2):>9}{f(tps, 1):>8}{f(corp, 0):>10}{f(mem, 2):>8}{f(eq, 1):>9}{f(et, 3):>10}")
        tex.append(f"\\quad {label} & {f(lat, 2)} & {f(tps, 1)} & {f(corp, 0)} & {f(mem, 2)} & {f(eq, 1)} & {f(et, 3)} \\\\")
    print("LaTeX rows:\n" + "\n".join(tex).replace("& - ", "& -- "))