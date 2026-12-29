"""Physical TP3 shard capacity check using the production loader. No serving."""

import json
import sys
import time
import socket
from dataclasses import replace
from pathlib import Path
import torch
from ignition import planning
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.weights import (
    ModelWeights,
    DeepSeekWeightLoader,
)

rank = int(sys.argv[1])
feedback_only = "--feedback" in sys.argv
suffix = "-feedback" if feedback_only else ""
root = Path(
    "/var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe"
)
device = torch.device("cuda:0")
ckpt = next(c for c in RECIPE.checkpoints if c.revision == root.name)
free, total = torch.cuda.mem_get_info()
print(
    socket.gethostname(),
    planning.__file__,
    sys.version,
    torch.__version__,
    free,
    total,
    flush=True,
)
assert torch.cuda.get_device_capability() == (12, 1)
gpus = tuple(
    planning.Gpu(i, "NVIDIA GB10", f"rank-{i}", total, free, (12, 1), integrated=True)
    for i in range(3)
)
p = RECIPE.parameters
params = replace(
    p,
    tensor_parallel=3,
    multi_host=True,
    roce_chain=True,
    max_concurrency=1,
    prefill_chunk=8192,
    vision=replace(p.vision, image_concurrency=1),
    mla_compute_mode="auto",
    draft_quantization=replace(
        p.draft_quantization,
        draft_head_quantization="nvfp4",
        markov_head_quantization="fp8",
    ),
    vocabulary_parallel_sampling=True,
    packed_prefill=True,
    row_shard_prefill=True,
    row_shard_attention=True,
)
plan = planning.plan(RECIPE, ckpt, gpus, selected=(0, 1, 2), parameters=params)
assert (
    plan.fits and plan.world_size == 3 and plan.parameters.speculation.draft_tokens == 7
)
result = dict(
    rank=rank,
    host=socket.gethostname(),
    free=free,
    total=total,
    planned_weights=plan.weights_bytes,
    fixed=plan.fixed_bytes,
    supply=plan.supply_bytes,
    headroom=plan.headroom_bytes,
    revision=ckpt.revision,
)
print(json.dumps(result), flush=True)
manifest = inspect_indexed_checkpoint(root)
assert len(manifest.shards) == 48 and all(
    x.resolve().is_relative_to(root) for x in manifest.shard_paths
)
print("metadata", len(manifest.tensors), flush=True)
start = time.monotonic()
original = DeepSeekWeightLoader.load_layer


def observe(self, layer, *, draft=False):
    if layer % 4 == 0 or draft:
        print(
            "load",
            layer,
            draft,
            round(torch.cuda.memory_allocated() / 2**30, 3),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    return original(self, layer, draft=draft)


DeepSeekWeightLoader.load_layer = observe
with torch.no_grad():
    model = ModelWeights.load(
        manifest,
        device,
        shard=TensorParallelShard(rank, 3),
        dspark=not feedback_only,
        vocabulary_parallel_sampling=True,
        expert_scale_compression="csf",
        draft_head_quantization="nvfp4",
        markov_head_quantization="fp8",
        row_shard_attention=True,
    )
    if feedback_only:
        # Keep the full projection required to ship three BF16 KV rows to the RTX.
        # TP3 does not evenly partition the 5120 projection output.
        with DeepSeekWeightLoader(
            manifest,
            device,
            shard=model.shard,
            dspark=True,
            prefixes=(
                "mtp.0.main_proj",
                "mtp.0.main_norm",
                "mtp.0.attn.wkv",
                "mtp.1.attn.wkv",
                "mtp.2.attn.wkv",
            ),
            trellismx_source=None,
        ) as loader:
            proj = loader.load_linear("mtp.0.main_proj")
            norm = loader.load_tensor("mtp.0.main_norm.weight")
            kv = loader.load_linear_group(tuple(f"mtp.{i}.attn.wkv" for i in range(3)))
            assert norm.numel() == 5120 and torch.isfinite(norm).all()
            assert proj.out_features == 5120 and kv.out_features == 1536
            result.update(feedback=[proj.out_features, norm.numel(), kv.out_features])
    torch.cuda.synchronize()
    result.update(
        seconds=time.monotonic() - start,
        layers=len(model.layers),
        draft_layers=0 if model.draft is None else len(model.draft.layers),
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak=torch.cuda.max_memory_allocated(),
        free_after=torch.cuda.mem_get_info()[0],
        head_shape=list(model.head.shape),
        system=[
            line
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemAvailable:", "SwapFree:"))
        ],
        memory=[
            line
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith(("VmRSS:", "VmSwap:"))
        ],
    )
    assert result["layers"] == 40 and result["draft_layers"] == (
        0 if feedback_only else 3
    )
    assert model.head.shape == (43136, 5120) and torch.isfinite(model.head[:3]).all()
    Path("loaded" + suffix + ".json").write_text(json.dumps(result, indent=2))
    print("LOADED", json.dumps(result), flush=True)
    for _ in range(240):
        if Path("release" + suffix).exists():
            break
        time.sleep(1)
