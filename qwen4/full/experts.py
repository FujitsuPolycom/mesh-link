"""Single-GPU checkpoint expert projections for the two-host diagnostic."""

import ctypes as c
import torch
from torch import nn
from torch.nn import functional as F
from source import PROJECTIONS, FIELDS


class Kernels:
    def __init__(self, cubin):
        self.cuda = c.CDLL("libcuda.so.1")
        self.module = c.c_void_p()
        self.kernels = {}
        self.check(self.cuda.cuModuleLoadData(c.byref(self.module), c.c_char_p(cubin)))
        for op in ("quant", "project", "collect"):
            ptr = c.c_void_p()
            self.check(
                self.cuda.cuModuleGetFunction(c.byref(ptr), self.module, op.encode())
            )
            self.kernels[op] = ptr

    def check(self, code):
        if code:
            raise RuntimeError(f"CUDA returned {code}")

    def launch(self, name, x, y, *args):
        params = [
            c.c_uint64(t.data_ptr()) if torch.is_tensor(t) else c.c_int(t) for t in args
        ]
        addresses = (c.c_void_p * len(params))(*(c.addressof(p) for p in params))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(
            self.cuda.cuLaunchKernel(
                self.kernels[name], x, y, 1, 256, 1, 1, 0, stream, addresses, None
            )
        )


class Experts(nn.Module):
    def __init__(self, weights, kernels):
        super().__init__()
        self.k = kernels
        self.bank = {}
        for name in PROJECTIONS:
            p, s, w, i = [weights[f"bank.{name}.{field}"].cuda() for field in FIELDS]
            rows, cols = (2048, 512) if name == "down_proj" else (512, 2048)
            if (
                p.dtype != torch.uint8
                or p.shape != (256, rows, cols // 2)
                or s.dtype != torch.float8_e4m3fn
                or s.shape != (256, rows, cols // 16)
                or w.dtype != torch.float32
                or i.dtype != torch.float32
                or w.numel() != 256
                or i.numel() != 256
                or not all(t.is_contiguous() for t in (p, s, w, i))
            ):
                raise ValueError(f"wrong tensor type or shape for {name}")
            self.bank[name] = (p, s, w, i)

    def linear(self, x, idx, name):
        p, s, w, i = self.bank[name]
        routes = idx.numel()
        rows, cols = p.shape[1], p.shape[2] * 2
        z = torch.empty((routes, cols), dtype=torch.float32, device=x.device)
        y = torch.empty((routes, rows), dtype=torch.float32, device=x.device)
        self.k.launch(
            "quant", cols // 256, routes, x, idx, i, z, cols, int(name != "down_proj")
        )
        self.k.launch("project", rows // 8, routes, z, idx, p, s, w, i, y, rows, cols)
        return y

    def forward(self, x, idx, probs):
        if (
            x.dtype != torch.bfloat16
            or x.shape[1] != 2048
            or not 1 <= x.shape[0] <= 512
            or idx.shape != (x.shape[0], 8)
            or probs.shape != idx.shape
        ):
            raise ValueError(
                "expected contiguous text batch of 1..512 tokens, eight routes"
            )
        idx = idx.long().contiguous()
        x = x.contiguous()
        probs = probs.bfloat16().contiguous()
        gate = self.linear(x, idx, "gate_proj")
        up = self.linear(x, idx, "up_proj")
        hidden = (F.silu(gate) * up).bfloat16()
        down = self.linear(hidden, idx, "down_proj")
        result = torch.empty_like(x)
        self.k.launch("collect", 8, len(x), down, idx, probs, result)
        return result
