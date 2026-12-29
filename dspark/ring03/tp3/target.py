"""Rank-local checkpoint and Engram staging for a fixed eight-row verifier."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import datetime
import os
import torch
import torch.distributed as dist
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.weights import (
    ModelWeights,
    DeepSeekWeightLoader,
)
from hyperflare_recipes.recipes.deepseek41.engram import Tables

ROOT = Path(
    "/var/tmp/checkpoints/deepseek-ai--DeepSeek-V4.1-Flash-1214/8108c1f477ea07125394e8be834696f6f9b13cfe"
)
D = torch.device("cuda:0")
W = 8


def log(*args):
    print(datetime.datetime.now().strftime("%T"), *args, flush=True)


def allocate(name, shape, dtype):
    # Synchronous reads consume the device hashes directly.
    return SimpleNamespace(
        host_view=torch.zeros(shape, dtype=dtype),
        device_view=torch.zeros(shape, dtype=dtype, device=D),
    )


def load(rank, *, tokens=W):
    manifest = inspect_indexed_checkpoint(ROOT)
    assert len(manifest.shards) == 48 and all(
        x.resolve().is_relative_to(ROOT) for x in manifest.shard_paths
    )
    sh = TensorParallelShard(rank, 3)
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    config = ModelConfig.load(ROOT)
    tables = Tables.prepare(
        manifest,
        config,
        tokens=tokens,
        device=D,
        sequence=torch.ones(1, dtype=torch.int64, device=D),
        frame=torch.zeros(1, dtype=torch.int32, device=D),
        host_allocator=allocate,
        shard=sh,
    )
    # The raw checkpoint uses global row indices. The per-rank compact export
    # remap is unnecessary when loading directly from those original files.
    tables = replace(tables, row_mapping={})
    log("tables", tables.staged_heads, tables.local_heads())
    with DeepSeekWeightLoader(
        manifest,
        D,
        shard=sh,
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
        feedback = SimpleNamespace(
            main_projection=loader.load_linear("mtp.0.main_proj"),
            main_norm=loader.load_tensor("mtp.0.main_norm.weight"),
            context_kv=loader.load_linear_group(
                tuple(f"mtp.{i}.attn.wkv" for i in range(3))
            ),
        )
    log("loading target", torch.cuda.mem_get_info())
    w = ModelWeights.load(
        manifest,
        D,
        shard=sh,
        dspark=False,
        expert_scale_compression="csf",
        row_shard_attention=False,
        vocabulary_parallel_sampling=True,
        engram_full_projection=False,
    )
    w = replace(w, draft=feedback)
    log(
        "weights",
        len(w.layers),
        torch.cuda.memory_allocated(),
        torch.cuda.mem_get_info(),
    )
    return w, tables


class Disk:
    def __init__(self, tables):
        self.tables = tables
        self.prefetch = os.environ.get("DSPARK_LAB_READ_AHEAD") == "1"
        self.fds = {
            s.path: os.open(s.path, os.O_RDONLY)
            for sources in tables.sources.values()
            for s in sources
        }

    def stage(self, *, prefetch=None):
        if prefetch is None:
            prefetch = self.prefetch
        indices_by_layer = {
            k: v.hashes.flatten().tolist() for k, v in self.tables.inputs.items()
        }
        if prefetch:
            # Queue the same rows before the blocking reads. Cache residency is
            # a hint only. The normal offset checks and exact reads still run.
            for layer, indices in indices_by_layer.items():
                for s, width in zip(self.tables.sources[layer], (256, 8), strict=True):
                    fd = self.fds[s.path]
                    for index in indices:
                        if index == -1:
                            continue
                        if not 0 <= index < s.nbytes // width:
                            raise ValueError((layer, index))
                        os.posix_fadvise(
                            fd, s.offset + index * width, width, os.POSIX_FADV_WILLNEED
                        )
        for layer, v in self.tables.inputs.items():
            indices = indices_by_layer[layer]
            for dst, s, width in zip(
                (v.weights, v.scales), self.tables.sources[layer], (256, 8), strict=True
            ):
                fd = self.fds[s.path]
                buf = bytearray(len(indices) * width)
                for i, index in enumerate(indices):
                    if index == -1:
                        continue
                    if not 0 <= index < s.nbytes // width:
                        raise ValueError((layer, index))
                    raw = os.pread(fd, width, s.offset + index * width)
                    if len(raw) != width:
                        raise EOFError()
                    buf[i * width : (i + 1) * width] = raw
                dst.view(torch.uint8).view(-1).copy_(
                    torch.frombuffer(buf, dtype=torch.uint8)
                )
            v.ready.record(torch.cuda.current_stream())

    def close(self):
        for fd in self.fds.values():
            os.close(fd)


@torch.no_grad()
def run(rt, coord, rank, mode):
    torch.manual_seed(773)
    from hf_requests import capacity

    tokens = capacity(mode) if mode.startswith("recipe") else W
    w, tables = load(rank, tokens=tokens)
    dist.barrier()
    disk = Disk(tables)
    try:
        from forward import execute

        execute(w, tables, disk, rt, coord, rank, mode)
    finally:
        disk.close()
