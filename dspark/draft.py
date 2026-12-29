"""Standalone DeepSeek 1017 DSpark measurement. No target or verifier."""

import json
from pathlib import Path
import statistics
import os
import sys
import torch
from b12x.preparation import PreparationSession
from ignition.preparation.checkpoint import IndexedCheckpoint, _read_header
from ignition.preparation.scratch import ScratchArena
from ignition.components.sampling import DeviceRequestState, RUNNING
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.dspark import PreparedContext
from hyperflare_recipes.components.markov_sampling import PreparedMarkovProposals
from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN
from hyperflare_recipes.recipes.deepseek41.weights import (
    DeepSeekWeightLoader,
    DSparkWeights,
    ModelWeights,
)
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft
from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch

D = torch.device("cuda:0")
V = 129280


def weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    selected = {
        k: v
        for k, v in index.items()
        if k.startswith("mtp.") or k in ("embed.weight", "head.weight")
    }
    assert len(selected) == 2403
    tensors, shards = {}, []
    for filename in sorted(set(selected.values())):
        shard, entries = _read_header(root / filename, filename)
        shards.append(shard)
        tensors.update(
            {k: v for k, v in entries.items() if selected.get(k) == filename}
        )
    assert tensors.keys() == selected.keys()
    manifest = IndexedCheckpoint(root, tensors, tuple(shards))
    shard = TensorParallelShard(0, 1)
    with DeepSeekWeightLoader(
        manifest, D, shard=shard, dspark=True, trellismx_source=None
    ) as loader:
        embed, head = loader.load_tensors(("embed.weight", "head.weight"))
        print("loaded shared tensors", flush=True)
        draft = DSparkWeights.load(loader)
        return ModelWeights(
            loader.config,
            shard,
            embed,
            None,
            head,
            (),
            draft,
            torch.cuda.memory_allocated(),
        )


def metadata(start, n, first):
    m = Metadata.allocate(n, 1, 2, D, samples=n)
    ids = torch.full((1, n), 128799, device=D, dtype=torch.long)
    ids[0, 0] = first
    m.set(
        torch.tensor([start], device=D),
        torch.tensor([n], dtype=torch.int32, device=D),
        torch.tensor([0], device=D),
        torch.tensor([[0, 1]], dtype=torch.int32, device=D),
        ids,
        torch.tensor([1], device=D, dtype=torch.int32),
    )
    return m


def sampler(w, pending, session):
    state = DeviceRequestState.allocate(D, vocab_size=V, capacity=1)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=D))
    slots = torch.zeros(1, device=D, dtype=torch.int32)
    epochs = torch.full((1,), 7, device=D, dtype=torch.int64)
    live = torch.ones(1, device=D, dtype=torch.int32)
    seeds = torch.tensor([DRAFT_RNG_DOMAIN ^ 919], device=D)
    offsets = torch.zeros(1, device=D, dtype=torch.int64)
    ids = torch.zeros((1, 7), dtype=torch.int64, device=D)
    q = torch.empty((1, 7, V), device=D)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    op = PreparedMarkovProposals(
        torch.zeros_like(q, dtype=torch.bfloat16),
        w.draft.markov_embedding,
        w.draft.markov_head,
        pending,
        ids,
        q,
        valid,
        state,
        slots,
        epochs,
        live,
        seeds,
        offsets,
    )
    op.prepare()
    op.functional(session=session)

    def sample(logits):
        op.run(logits[:7].view(1, 7, V), pending, ids, q, valid, seeds, offsets)
        return ids, q, valid

    return sample, offsets


def capture(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn()
    graph.replay()
    return graph, out


def bench(graph, groups=21, repeats=30):
    for _ in range(30):
        graph.replay()
    times = []
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(groups):
        a.record()
        for _ in range(repeats):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) / repeats)
    return dict(median_ms=statistics.median(times), group_ms=times, repeats=repeats)


@torch.no_grad()
def main():
    torch.manual_seed(1947)
    w = weights(Path("model").resolve())
    print("loaded DSpark", w.config.draft, torch.cuda.memory_allocated(), flush=True)
    pool = ContinuationPool.allocate(w.config, 2, 2, D, dspark=True)
    pool.clear_for_preparation()
    # Fill a complete sliding window with controlled feedback, then append three rows.
    cm = metadata(0, 128, 1234)
    tail = metadata(128, 3, 1234)
    dm = metadata(131, 7, 1131)
    aux = torch.randn((128, 3 * 5120), device=D, dtype=torch.bfloat16)
    accepted = torch.randn((3, 3 * 5120), device=D, dtype=torch.bfloat16)
    with PreparationSession(
        device="cuda:0", autotune=("--tune" in sys.argv)
    ) as session:
        arena = ScratchArena(D, overlap=False)
        ctx = PreparedContext(
            w, aux, cm, pool, session=session, name="init", workspace=arena
        )
        step = PreparedContext(
            w, accepted, tail, pool, session=session, name="tail", workspace=arena
        )
        print("prepared context", flush=True)
        scratch = DraftScratch.allocate(7, 7, 1, D, experts=128, top_k=3)
        draft = PreparedDraft(
            w,
            scratch,
            dm,
            pool,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="draft",
            workspace=arena,
        )
        print("prepared draft", flush=True)
        sample, offsets = sampler(w, dm.token_ids[:1], session)
        arena.finalize()
        session.freeze()
        ctx(aux, cm.lengths, cm)

        def project():
            return step.context_projection(step.norm(step.project(accepted)))

        kv = project()
        assert (
            kv.shape == (3, 1536) and kv.dtype == torch.bfloat16 and step.fused_commit
        )

        def commit():
            step._commit_kv_fused(
                kv,
                tail,
                tail.lengths,
                tail.positions,
                tail.positions,
                compute_slot=True,
            )

        def forward():
            return draft(dm)[0]

        def run():
            commit()
            logits = forward()
            return logits, *sample(logits)

        step(accepted, tail.lengths, tail)
        ref = forward().clone()
        head = draft.head
        try:
            draft.head = lambda x: x
            hidden = forward().clone()
            backbone_graph, backbone_output = capture(forward)
        finally:
            draft.head = head
        torch.testing.assert_close(head(backbone_output), ref, atol=0, rtol=0)
        torch.testing.assert_close(kv, project(), atol=0, rtol=0)
        commit()
        torch.testing.assert_close(forward(), ref, atol=0, rtol=0)
        ids, q, valid = [v.clone() for v in sample(ref)]
        print("reference", ids.tolist(), valid.tolist(), q.sum(-1).tolist(), flush=True)
        assert valid.all() and torch.isfinite(ref).all() and torch.isfinite(q).all()
        torch.testing.assert_close(
            q.sum(-1), torch.ones_like(q[..., 0]), atol=2e-5, rtol=0
        )
        graphs = {"backbone": backbone_graph}
        outputs = {}
        for name, fn in [
            ("head", lambda: head(hidden)),
            ("project", project),
            ("commit", commit),
            ("draft", forward),
            ("markov", lambda: sample(ref)),
            ("combined", run),
        ]:
            graphs[name], outputs[name] = capture(fn)
        logits, tokens, probs, ok = outputs["combined"]

        def compare():
            for a, b in zip([logits, tokens, probs, ok], [ref, ids, q, valid]):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

        compare()
        saved = kv.clone()
        kv.copy_(torch.randn_like(kv))
        graphs["combined"].replay()
        changed = (logits != ref).sum().item()
        assert changed > 0
        kv.copy_(saved)
        graphs["combined"].replay()
        compare()
        result = dict(
            autotune="--tune" in sys.argv,
            deterministic=os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT"),
            input="synthetic BF16 feedback, 128 initial rows + 3 accepted, one request",
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            changed_logits=changed,
            ids=ids.tolist(),
            probability_mass=q.sum(-1).tolist(),
            max_allocated=torch.cuda.max_memory_allocated(),
            max_reserved=torch.cuda.max_memory_reserved(),
            timing={},
        )
        for name, g in graphs.items():
            result["timing"][name] = bench(g)
            print(name, result["timing"][name]["median_ms"], flush=True)
        compare()
        result["memory"] = [
            s.strip()
            for s in Path("/proc/self/status").read_text().splitlines()
            if s.startswith(("VmRSS:", "VmSwap:"))
        ]
        Path("gpu.json").write_text(json.dumps(result, indent=2))
        print("passed", changed, result["memory"], flush=True)
        if "--wire" in sys.argv:
            from wire import exchange

            exchange(kv, dm.token_ids[:1], offsets, run, capture)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
