"""Replay only the recipe's existing verifier forward on fixed-shape inputs."""

import torch
import torch.distributed as dist
from target import log


class Replay:
    def __init__(self, dec, rt, m, disk, pool):
        self.table_requests = dec.table_requests
        self.commit = dec.commit
        self.window_commit = dec.window_commit
        self.m = m
        self.rt = rt
        self.graph = torch.cuda.CUDAGraph()
        self.history = dec.table_requests(m)
        disk.stage()
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(2):
                dec(m, prepublished_raw_history=self.history)
        torch.cuda.synchronize()
        dist.barrier()
        with rt.capture(stream), torch.cuda.graph(self.graph, stream=stream):
            self.out = dec(m, prepublished_raw_history=self.history)
        dist.barrier()
        self.graph.replay()
        torch.cuda.synchronize()
        rt.check_health()
        if getattr(dec, "encoder_only", False):
            assert all(x is None for x in self.out[:3])
        else:
            assert self.out[1].isfinite().all()
        log("replay ready", torch.cuda.mem_get_info())

    def __call__(self, m, *, prepublished_raw_history):
        assert m is self.m
        self.history.copy_(prepublished_raw_history)
        self.graph.replay()
        return self.out
