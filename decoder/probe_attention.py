"""Isolate the existing Mistral attention kernel with synthetic cached keys and values."""

import ctypes as c
import hashlib
import json
from pathlib import Path
import statistics
import sys

P = c.c_void_p
Int = c.c_int
U = c.c_uint64
S = c.c_size_t
API = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")


def call(name, *args):
    result = getattr(API, name)(*args)
    if result != 0:
        raise RuntimeError(f"{name} returned {result}")


def run():
    cubin = Path("mistral.cubin").read_bytes()
    context, module, stream, kernel, begin, end = P(), P(), P(), P(), P(), P()
    state = U()
    call("cuInit", 0)
    call("cuDevicePrimaryCtxRetain", c.byref(context), 0)
    call("cuCtxPushCurrent_v2", context)
    call("cuModuleLoadData", c.byref(module), c.c_char_p(cubin))
    call("cuModuleGetFunction", c.byref(kernel), module, b"attention")
    call("cuStreamCreate", c.byref(stream), 1)
    for event in (begin, end):
        call("cuEventCreate", c.byref(event), 0)
    # Same State geometry as the 4096-position Mistral graph.
    size = (2 << 20) + 30 * 4096 * 1024 * 4
    call("cuMemAlloc_v2", c.byref(state), S(size))
    call("cuMemsetD16_v2", state, 0x3C00, S(size // 2))
    unused = U(0)
    layer = Int()
    params = (P * 3)(c.addressof(state), c.addressof(unused), c.addressof(layer))

    def submit():
        for j in range(20):
            layer.value = j
            call("cuLaunchKernel", kernel, 32, 1, 1, 256, 1, 1, 0, stream, params, None)

    def position(n):
        pos = Int(n - 1)
        call("cuMemcpyHtoD_v2", U(state.value + 2 * 5120 + 4), c.byref(pos), S(4))

    position(4096)
    for _ in range(12):
        submit()
    call("cuStreamSynchronize", stream)
    times = {n: [] for n in (128, 512, 1024, 1536, 2048, 3072, 3584, 4096)}
    for i in range(5):
        for n in list(times)[:: 1 if i % 2 == 0 else -1]:
            position(n)
            call("cuEventRecord", begin, stream)
            submit()
            call("cuEventRecord", end, stream)
            call("cuEventSynchronize", end)
            ms = c.c_float()
            call("cuEventElapsedTime", c.byref(ms), begin, end)
            times[n].append(ms.value)
    for event in (begin, end):
        call("cuEventDestroy_v2", event)
    call("cuStreamDestroy_v2", stream)
    call("cuModuleUnload", module)
    call("cuMemFree_v2", state)
    call("cuCtxPopCurrent_v2", c.byref(context))
    call("cuDevicePrimaryCtxRelease_v2", 0)
    print(
        json.dumps(
            dict(
                cubin_sha256=hashlib.sha256(cubin).hexdigest(),
                synthetic_bf16="0x3c00",
                layers=20,
                samples_ms=times,
                median_ms={n: statistics.median(v) for n, v in times.items()},
            )
        )
    )


if __name__ == "__main__":
    run()
