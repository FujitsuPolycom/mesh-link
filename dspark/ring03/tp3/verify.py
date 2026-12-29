"""Three-Spark Hyperflare diagnostic. No changes to the installed packages."""

import sys
import os
import datetime
import torch
import torch.distributed as dist
from b12x.comm import roce
import ignition.components
from ignition.preparation.collectives import CollectivePreparation

D = torch.device("cuda:0")
rank = int(sys.argv[1])
mode = sys.argv[2]


def log(*args):
    print(datetime.datetime.now().strftime("%T"), *args, flush=True)


def init():
    torch.cuda.set_device(0)
    dist.init_process_group(
        "gloo",
        init_method="tcp://198.51.100.12:29788",
        rank=rank,
        world_size=3,
        timeout=datetime.timedelta(minutes=10),
    )
    group = dist.group.WORLD
    log("joined", rank)
    coordinator = CollectivePreparation(group, timeout=datetime.timedelta(minutes=10))
    # Use the Python b12x provider on this standalone lab session only.
    ignition.components.roce = roce
    from hf_requests import capacity

    mib = (16 if capacity(mode) > 512 else 8) if mode.startswith("recipe") else 2
    rt = roce.AllReduce(
        exchange_group=group,
        device=D,
        max_size=mib << 20,
        pipe_bytes=mib << 21,
        max_gather_bytes=mib << 20,
        ring_open=True,
        gid_index=3,
    )
    log("transport", rt.world_size)
    src = torch.full((8, 5120), rank + 1, dtype=torch.bfloat16, device=D)
    out = torch.empty_like(src)
    dist.barrier()
    from hyperflare_recipes.components.collectives import PreparedAllReduce
    from b12x.preparation import PreparationSession

    with PreparationSession(device=D, autotune=False) as sess:
        op = PreparedAllReduce(
            src,
            out,
            runtime=rt,
            coordinator=coordinator,
            session=sess,
            name="test.transport",
        )
        op.functional(session=sess)
        sess.freeze()
        out = op(src)
    torch.cuda.synchronize()
    assert torch.all(out == 6), out[0, :12]
    log("all-reduce passed", out[0, :4].tolist())
    return rt, coordinator


if __name__ == "__main__":
    log("Engram read ahead", os.environ.get("DSPARK_LAB_READ_AHEAD", "0"))
    rt, coord = init()
    try:
        if mode != "transport":
            from target import run

            run(rt, coord, rank, mode)
        dist.barrier()
    finally:
        rt.close()
        dist.destroy_process_group()
