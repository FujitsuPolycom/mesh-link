"""Sequential C1 requests with mode changes only between complete requests."""

import subprocess as sp
import shlex
import os
from pathlib import Path
import sys
import json
from cluster import root, ssh

prompts = {
    "smoke": "The first ten powers of two, beginning with 1, are 1, 2, 4,",
    "code": "Implement a simple LRU cache in Python with get and put operations and explain its time complexity.\n\n```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n",
    "story": "Write an original short story set in an observatory on the Moon.\n\nAt three in the morning, Mara noticed that one of the stars had moved.",
    "list": "Continue the sequence by spelling out the integers in English, with one number per line.\n1. one\n2. two\n3. three\n4. four\n",
    "long": "Read the engineering log. Summarize the failure modes and propose three next steps.\n"
    + "".join(
        f"Run {i} had {i % 4} retransmits and {21 + (i % 9)} ms latency. "
        for i in range(100)
    )
    + "\nSummary:\n",
}
mode, topic, n, name = sys.argv[1:]
assert mode in ("local", "remote", "direct", "fast", "ahead", "adaptive")
out = Path(os.environ.get("DSPARK_RESULTS", root)) / (name + ".json")
if out.exists():
    raise FileExistsError(out)
params = dict(
    prompt=prompts[topic],
    model="DeepSeek-V4.1-Flash-1214-TP4",
    temperature=0,
    max_tokens=int(n),
    ignore_eos=True,
    stream=True,
    return_token_ids=True,
    stream_options={"include_usage": True},
)
sp.run([sys.executable, "-B", root / "cluster.py", mode], check=True, stdout=sp.DEVNULL)
script = (root / "request.py").read_text()
data = json.loads(ssh(0, "python3 - " + shlex.quote(json.dumps(params)), script))
data.update(mode=mode, topic=topic)
out.write_text(json.dumps(data, indent=2))
print(
    name,
    round(data["decode_tps"], 2),
    round(data["ttft_ms"], 1),
    data["metrics"],
    data["ids"][:9],
    flush=True,
)
