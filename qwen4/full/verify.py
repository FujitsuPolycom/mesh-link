"""Compare unsplit, full-carry and residual-only text inference on the same checkpoint."""

from generate import check, make_tasks, single, split, ROOT, CACHE, Path, json
from hashlib import sha256


def main():
    import sys

    dest = Path(sys.argv[1])
    check(not dest.exists(), "use a fresh result path")
    prompts = [
        "What is the capital of France? Answer with one word.",
        "What is 1234 + 5678? Give only the number.",
        "In two sentences, explain how two GPUs can run one language model over Ethernet.",
        "Write a short story about a robot that discovers a library under the sea. Describe what happens next in 300 words.",
    ]
    tok, tasks = make_tasks(prompts, 64)
    base = single(tasks)
    for r in base["results"]:
        print("reference", tok.decode(r["ids"]), flush=True)
    pairs = [(i, b) for i in range(len(tasks)) for b in (i % 2 == 0, i % 2 != 0)]
    a, b = split([(*tasks[i], flag) for i, flag in pairs])
    result = dict(
        prompts=prompts, tasks=tasks, reference=base, first=a, last=b, comparison=[]
    )
    for (i, full), x, y in zip(pairs, a["results"], b["results"], strict=True):
        ref = base["results"][i]
        item = dict(
            prompt=i,
            mode=x["mode"],
            tokens=len(x["ids"]),
            tok_s=x["tps"],
            prefill_ms=x["first_ms"],
            payload=x["activation_bytes"],
            text=tok.decode(y["ids"], skip_special_tokens=True),
            wire_ok=x["boundary_sha256"] == y["boundary_sha256"]
            and x["activation_bytes"]
            == y["activation_bytes"]
            == (len(tasks[i][0]) + len(y["ids"]) - 1) * (20488 if full else 16384),
            tokens_ok=x["ids"] == y["ids"] == ref["ids"],
            logits_ok=ref["logits_sha256"] == y["logits_sha256"],
        )
        result["comparison"].append(item)
        print(json.dumps(item), flush=True)
    result["checkpoint"] = (
        "local-inference-lab/Qwen4-35B-A3B-NVFP4@79ff2f57e1debb9133b79db88fccacb63019268c"
    )
    result["sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in [
            *ROOT.glob("*.py"),
            ROOT / "expert.cu",
            CACHE / "expert.cubin",
            CACHE / "config.json",
            CACHE / "tokenizer.json",
            ROOT.parent / "files.json",
        ]
    }
    with dest.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    for row in result["comparison"]:
        check(
            row["wire_ok"] and row["tokens_ok"] and row["logits_ok"],
            f"failed {row['prompt']} {row['mode']}",
        )


if __name__ == "__main__":
    main()
