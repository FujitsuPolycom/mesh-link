"""Collect width-conditioned MTP costs without changing the live service."""

import json
import re
from pathlib import Path
import sys
import hashlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "native-flare"))
from bench import issue, CLIENT, BASE  # noqa: E402


def snapshot():
    r = CLIENT.get(BASE + "/metrics", timeout=8)
    r.raise_for_status()
    values = {}
    for line in r.text.splitlines():
        if not line.startswith("flare_"):
            continue
        name, value, *_ = line.split()
        if re.fullmatch(
            r'flare_speculative_\w+\{batch="1",width="\d+"\}', name
        ) or name in (
            "flare_requests_completed_total",
            "flare_speculative_draft_tokens",
            "flare_generated_tokens_total",
            "flare_draft_request_rounds_total",
            "flare_verification_request_rounds_total",
            "flare_accepted_draft_tokens_total",
            "flare_verification_draft_tokens_total",
            "flare_request_decode_seconds_sum",
        ):
            values[name] = float(value)
    return values


def run(dst):
    prev = json.loads((ROOT.parent / "native-flare" / "benchmark.json").read_text())
    cases = {
        "coding": "Write a complete Python module implementing an asynchronous least-recently-used cache, followed by thorough unit tests. Include type annotations and docstrings.",
        "story": "Write a detailed original science fiction story about an ocean explorer and an underwater archive. Include several characters and at least 1,000 words.",
    }
    issue(
        "chat/completions",
        dict(
            messages=[dict(role="user", content="Count to twenty.")],
            reasoning_effort="off",
            max_tokens=48,
        ),
    )
    rows = []
    for rep in range(3):
        for case in list(cases) if rep % 2 == 0 else list(reversed(cases)):
            old = next(x for x in prev if x["case"] == case and x["trial"] == rep + 1)
            tag = old["tag"]
            prompt = f"{tag} is the document ID. Do not repeat the ID. " + cases[case]
            before = snapshot()
            r, wall = issue(
                "chat/completions",
                dict(
                    messages=[dict(role="user", content=prompt)],
                    reasoning_effort="off",
                    temperature=0.0,
                    max_tokens=512,
                ),
            )
            after = snapshot()
            delta = {k: v - before.get(k, 0) for k, v in after.items()}
            if (
                delta["flare_requests_completed_total"] != 1
                or after["flare_speculative_draft_tokens"] != 5
            ):
                raise RuntimeError("unisolated request or wrong core")
            by_width = {}
            for k, v in delta.items():
                m = re.fullmatch(
                    r'flare_speculative_(\w+)_total\{batch="1",width="(\d+)"\}', k
                )
                if m and v:
                    by_width.setdefault(m[2], {})[m[1]] = int(v)
            timing = r["timings"]
            rounds = sum(w["rounds"] for w in by_width.values())
            if (
                not rounds
                or sum(w.get("offered_drafts", 0) for w in by_width.values())
                != timing["draft_n"]
            ):
                raise RuntimeError(delta)
            entry = dict(
                case=case,
                trial=rep + 1,
                tag=tag,
                timings=timing,
                by_width=by_width,
                counts={k[6:]: v for k, v in delta.items() if "{" not in k},
                wall_s=wall,
                output_sha256=hashlib.sha256(
                    r["choices"][0]["message"]["content"].encode()
                ).hexdigest(),
            )
            rows.append(entry)
            print(
                case,
                rep + 1,
                round(timing["predicted_per_second"], 1),
                rounds,
                timing["draft_n"],
                timing["draft_n_accepted"],
                flush=True,
            )
            dst.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    if dest.exists():
        raise FileExistsError(dest)
    run(dest)
