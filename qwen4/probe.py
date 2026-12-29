"""GPU diagnostic for the Qwen4 layer-19 to layer-20 carry in the SM120 TP1 path.

Uses the production decode PDL and prefill Triton kernels. Checkpoint mixer
weights are real. Upstream MoE outputs and the intervening attention block
are fixtures. No Helios graph contracts or full-model results are implied.
"""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
import b12x
from hyperflare_recipes.components import hyperconnection_decode_pdl as decode
from hyperflare_recipes.components import hyperconnection_combine as prefill
from hyperflare_recipes.recipes.qwen38 import staged
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G
from hyperflare_recipes.recipes.qwen38.hyperconnection import (
    normalization_gain,
    packed_down_projection,
)
from ignition.preparation.aot import StageTensorSpec

H, R, L = G.hidden_size, G.residual_width, G.hc_lowrank
EPS = 1e-6
DEV = torch.device("cuda", 0)
BF = torch.bfloat16


def require(ok, message):
    if not ok:
        raise ValueError(message)


def mixer(weights, kind):
    # Exercise the recipe's normalization and packed injection layout.
    module = torch.nn.Module()
    for key in (
        "hc_norm",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
    ):
        sub = torch.nn.Module()
        sub.weight = torch.nn.Parameter(
            weights[f"{kind}_hyper_connection.{key}.weight"], requires_grad=False
        )
        setattr(module, key, sub)
    return (
        normalization_gain(module),
        packed_down_projection(module),
        module.input_mix_weight_up.weight,
    )


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    return graph, result


def mismatch(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype, "incompatible tensors")
    require(
        a.numel() > 0
        and torch.isfinite(a).all().item()
        and torch.isfinite(b).all().item(),
        "empty or invalid result",
    )
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .count_nonzero()
        .item()
    )


def measure(graph):
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for _ in range(8):
        graph.replay()
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(50):
            graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / 50)
    return samples


def build_ops(weights, rows):
    mixed = rows <= 32
    kind = "mix" if mixed else "norm"
    specs = staged._carry_specs(kind, rows, H, R, DEV)
    require(
        all(isinstance(s, StageTensorSpec) and s.dtype == BF for s in specs),
        "carry ABI changed",
    )
    norm, down, up = mixer(weights, "attn")
    post = mixer(weights, "mlp")
    route = weights["mlp.gate.weight"]

    def empty(width):
        return torch.empty((rows, width), dtype=BF, device=DEV)

    residual, routed, shared, gate, injection = [empty(x) for x in (R, H, H, 1, 4)]
    zero = empty(H).fill_(-0.0)
    zero_inj = empty(4).zero_()
    if mixed:
        for d, u in ((down, up), post[1:]):
            require(
                decode.supports_decode_combine_mix_pdl(rows, rows, H, L, d, u, DEV),
                "ineligible decode kernel",
            )

        def plan(fused):
            return decode.warmup_decode_combine_mix_pdl(
                tokens=rows,
                hidden_size=H,
                lowrank=L,
                has_next_injection=True,
                fuse_mlp=fused,
                eps=EPS,
                device=DEV,
            )

        fused, plain = plan(True), plan(False)

        def producer():
            return decode.launch_decode_combine_mix_pdl(
                residual,
                routed,
                injection,
                norm,
                down,
                up,
                spec=fused,
                shared_projected=shared,
                shared_gate=gate,
            )

        def rebuild(x):
            return decode.launch_decode_combine_mix_pdl(
                x, zero, zero_inj, norm, down, up, spec=plain
            )

        def consume(carry):
            x, block, inj = carry
            # Identity block isolates the two real hyperconnections. No GDN is simulated.
            result = decode.launch_decode_combine_mix_pdl(
                x, block, inj, *post, spec=plain
            )
            return (*result, torch.mm(result[1], route.T))
    else:
        require(
            prefill.supports_triton_combine_norm(rows, DEV, hidden=H, fuse_mlp=True),
            "ineligible prefill kernel",
        )
        grid, options = prefill.warmup_combine_norm(
            residual,
            routed,
            injection,
            norm,
            empty(R),
            empty(R),
            eps=EPS,
            fuse_mlp=True,
        )

        def combine(x, block, inj, proj, sg):
            return prefill.launch_combine_norm(
                x,
                block,
                inj,
                norm,
                grid=grid,
                options=options,
                shared_projected=proj,
                shared_gate=sg,
            )

        def producer():
            return combine(residual, routed, injection, shared, gate)

        def rebuild(x):
            return combine(x, zero, zero_inj, zero, gate_zero)

        gate_zero = empty(1).zero_()

        def consume(carry):
            return (torch.mm(carry[1], down.T),)

    inputs = (residual, routed, shared, gate, injection)
    for x in inputs:
        x.normal_()
    return kind, specs, inputs, producer, rebuild, consume


def test_case(weights, rows, frames=None):
    kind, specs, inputs, producer, rebuild, consume = build_ops(weights, rows)
    residual, routed, shared, gate, injection = inputs
    packet = torch.empty_like(residual)

    def send():
        carry = producer()
        packet.copy_(carry[0])
        return carry

    def baseline():
        carry = producer()
        return (*carry, *consume(carry))

    rx = torch.zeros_like(residual)

    def receiver():
        carry = rebuild(rx)
        return (*carry, *consume(carry))

    control, expected = capture(baseline)
    source, written = capture(send)
    target, actual = capture(receiver)
    require(
        tuple(s.shape for s in specs) == tuple(t.shape for t in written),
        "shape mismatch",
    )
    require(
        all(t.dtype == s.dtype for t, s in zip(written, specs, strict=True)),
        "dtype mismatch",
    )
    require(packet.data_ptr() != rx.data_ptr(), "shared carry storage")
    raw = sum(x.nbytes for x in written)
    cases = []
    for seed in (41, 92, 165):
        torch.manual_seed(seed)
        for x in inputs:
            x.normal_()
        # Include signed zero, a zero-filled trailing row and a large dynamic range.
        residual[0, 0::64] = -0.0
        if rows > 1:
            for x in inputs:
                x[-1].zero_()
        if seed == 165:
            residual[:, 1::8] *= 64
            gate.fill_(-9)
        control.replay()
        source.replay()
        if frames is not None and rows in (1, 4, 32, 64, 512):
            # Store the actual full carrier. The compact packet is its first tensor.
            with (frames / f"{rows}-{seed}.bf16").open("wb") as f:
                for field in written:
                    f.write(
                        field.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    )
        rx.copy_(packet)
        # Drop the producer's storage before using the reconstructed state.
        packet.fill_(float("nan"))
        for x in written:
            x.fill_(float("nan"))
        for x in inputs:
            x.fill_(float("nan"))
        target.replay()
        diff = [mismatch(a, b) for a, b in zip(expected, actual, strict=True)]
        require(not any(diff), f"{rows=} {seed=} mismatches {diff}")
        rx[0, 1] = 32 if float(rx[0, 1]) != 32 else -32
        target.replay()
        wrong = mismatch(expected[-1], actual[-1])
        require(wrong > 0, "downstream projection did not detect corrupted input")
        cases.append(
            {"seed": seed, "mismatch_bytes": diff, "corrupt_projection_bytes": wrong}
        )
    for x in inputs:
        x.normal_()
    source.replay()
    rx.copy_(packet)

    def rebuild_only():
        return rebuild(rx)

    replay, rebuilt = capture(rebuild_only)
    cost = measure(replay)
    require(
        not any(mismatch(a, b) for a, b in zip(written, rebuilt, strict=True)),
        "timed replay mismatch",
    )
    return dict(
        rows=rows,
        kind=kind,
        full_bytes=raw,
        residual_bytes=rx.nbytes,
        serialization_saved_us=(raw - rx.nbytes) * 8 / 1000,
        rebuild_us=cost,
        median_us=statistics.median(cost),
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=Path)
    args = parser.parse_args()
    if args.frames:
        args.frames.mkdir(exist_ok=True)
    require(not args.out.exists(), "use a new results file")
    require(torch.cuda.get_device_capability(0) == (12, 0), "SM120 required")
    require((H, R, L) == (2048, 8192, 256), "unexpected Qwen4 geometry")
    metadata = json.loads(Path("tensors.json").read_text())
    raw = load_file("layer20.safetensors")
    require(
        raw.keys() == metadata["tensors"].keys() and len(raw) == 9,
        "wrong tensor subset",
    )
    for name, t in raw.items():
        require(
            hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
            == metadata["tensors"][name]["sha256"],
            name,
        )
    report = dict(
        model=metadata["source"],
        torch=torch.__version__,
        python=sys.version,
        device=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        paths=[m.__file__ for m in (b12x, staged, prefill, decode)],
        results=[],
    )
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        weights = {k: v.to(DEV) for k, v in raw.items()}
        for rows in args.rows:
            result = test_case(weights, rows, args.frames)
            report["results"].append(result)
            print(
                rows,
                result["kind"],
                result["full_bytes"],
                result["residual_bytes"],
                result["median_us"],
                flush=True,
            )
    torch.cuda.synchronize()
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
