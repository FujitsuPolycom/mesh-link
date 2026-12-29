"""Execute on the API host so LAN management time stays outside the measurement."""

import json
import time
import urllib.request
import sys

base = "http://127.0.0.1:18015"


def metrics():
    data = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    result = {}
    for line in data.splitlines():
        if line.startswith("vllm:spec_decode_") and "_total{" in line:
            name = line.split("{")[0]
            result[name] = result.get(name, 0) + float(line.split()[-1])
    return result


def bench(params):
    prior = metrics()
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps(params).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    ids = []
    text = []
    usage = None
    last = None
    first_n = 0
    try:
        with urllib.request.urlopen(req, timeout=100) as response:
            for line in response:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                part = json.loads(line[6:])
                if "error" in part:
                    raise RuntimeError(part["error"])
                if part.get("usage"):
                    usage = part["usage"]
                for c in part.get("choices", []):
                    text.append(c["text"])
                    token_ids = c.get("token_ids") or []
                    if token_ids:
                        last = time.perf_counter()
                        if first is None:
                            first = last
                            first_n = len(token_ids)
                        ids.extend(token_ids)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:600]) from e
    wall = time.perf_counter() - start
    after = metrics()
    delta = {k: v - prior.get(k, 0) for k, v in after.items()}
    assert usage and len(ids) == usage["completion_tokens"] == params["max_tokens"], (
        usage,
        len(ids),
        "".join(text)[:60],
    )
    return dict(
        ttft_ms=(first - start) * 1e3,
        seconds=wall,
        first_batch=first_n,
        decode_tps=(len(ids) - first_n) / (last - first),
        end_to_end_tps=len(ids) / wall,
        usage=usage,
        ids=ids,
        text="".join(text),
        metrics=delta,
    )


if __name__ == "__main__":
    print(json.dumps(bench(json.loads(sys.argv[1])), ensure_ascii=True), flush=True)
