"""Coarse, non-overlapping module spans in one loaded single-device decoder."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from engine import Stage
from source import Reader
from worker import run
from hyperflare_recipes.recipes.qwen38.geometry import adapt_qwen4_config_dict


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    cfg = adapt_qwen4_config_dict(json.loads(Path("model/config.json").read_text()))[
        "text_config"
    ]
    model = Stage(
        cfg, Path("full/expert.cubin").read_bytes(), 0, 40, source=Reader("model")
    )
    ids = json.loads(sys.stdin.readline())
    control = run(model, "single", None, ids, 12)
    marks = []
    hooks = []

    def watch(module, group, idx):
        def pre(*_):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append([group, idx, event, time.perf_counter_ns()])

        def post(*_):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks[-1].extend((event, time.perf_counter_ns()))

        hooks.extend(
            [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]
        )

    for idx, layer in enumerate(model.layers):
        if layer.ple is not None:
            watch(layer.ple, "ple", idx)
        if hasattr(layer, "linear_attn"):
            watch(layer.linear_attn, "recurrent", idx)
        else:
            watch(layer.self_attn, "indexed_attention", idx)
        watch(layer.attn_hyper_connection, "mixer", idx)
        watch(layer.mlp_hyper_connection, "mixer", idx)
        watch(layer.mlp, "experts_and_router", idx)
    watch(model.head, "head", 40)
    watch(model.mixer, "final_mixer", 40)
    model.reset()
    token = None
    stats = []
    elapsed = []
    outputs = []
    logits = hashlib.sha256()
    for step in range(12):
        marks.clear()
        begin = time.perf_counter_ns()
        val = model.run(ids=torch.tensor([ids if not step else [token]], device="cuda"))
        token = val.argmax().item()
        outputs.append(token)
        logits.update(val.view(torch.uint8).cpu().numpy().tobytes())
        elapsed.append((time.perf_counter_ns() - begin) / 1e6)
        stats.append(
            [
                (g, i, a.elapsed_time(b), (end - start) / 1e6)
                for g, i, a, start, b, end in marks
            ]
        )
    for h in hooks:
        h.remove()
    if outputs != control["ids"] or logits.hexdigest() != control["logits_sha256"]:
        raise RuntimeError("instrumentation changed outputs")
    grouped = defaultdict(list)
    for row in stats[1:]:
        for g in {s[0] for s in row}:
            samples = [s for s in row if s[0] == g]
            grouped[g].append([sum(s[k] for s in samples) for k in [2, 3]])
    report = dict(
        control=control,
        step_ms=elapsed,
        per_module=stats,
        median_span_ms={
            g: [statistics.median(t) for t in zip(*v)] for g, v in grouped.items()
        },
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
