"""Recompute the offload screen from recorded observations, with no GPU access."""

import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit():
    live, trace, metadata, link = map(load, ["live", "spans", "profiled", "link"])
    require(len(live) == 6 and len(trace) == 149, "unexpected run count")
    require(len({r["corr"] for r in trace}) == 149, "duplicate launch")
    recorded = {}
    for line in metadata["metrics"]:
        m = re.fullmatch(
            r'flare_speculative_rounds_total\{batch="1",width="([0-9]+)"\} (\d+)', line
        )
        if m:
            recorded[int(m[1])] = int(m[2])
    require(
        sum(r["width"] - 1 for r in trace)
        == sum(metadata[k]["draft_n"] for k in ["code", "story"]),
        "drafts missing",
    )
    timing = {}
    for w in range(1, 7):
        group = [r for r in trace if r["width"] == w]
        require(len(group) == recorded[w] > 0, "width counts")
        for r in group:
            require(
                len(r["head_us"]) == w - 1
                and r["graph_us"] >= r["before_validate_us"] >= r["draft_span_us"] >= 0,
                "timing bounds",
            )
            require(
                math.isclose(
                    r["graph_us"],
                    r["before_validate_us"]
                    + r["target_and_commit_us"]
                    + r["absorb_us"],
                ),
                "incomplete timing",
            )
        timing[w] = dict(
            samples=len(group),
            **{
                k: st.median(r[k] for r in group)
                for k in [
                    "graph_us",
                    "draft_span_us",
                    "before_validate_us",
                    "absorb_us",
                ]
            },
        )
    for item in link["summary"]:
        group = [
            r
            for r in link["runs"]
            if (r["request"], r["response"]) == (item["request"], item["response"])
        ]
        samples = sorted(v for g in group for v in g["ns"])
        require(len(group) == 4 and len(samples) == item["count"] > 0, "link matrix")
        for p in (50, 95, 99):
            require(
                samples[math.ceil(len(samples) * p / 100) - 1] / 1000
                == item[f"p{p}_us"],
                "percentile mismatch",
            )
    proxies = {}
    for host in ("rtx4080s", "rtx5090"):
        h = load("head-" + host)
        require(
            h["check"]
            and h["bytes"] == 248320 * 2048 * 9 // 16
            and h["bytes"] > h["l2_bytes"],
            "head payload",
        )
        require(
            hashlib.sha256((ROOT / "head.cu").read_bytes()).hexdigest()
            == h["source_sha256"],
            "probe source",
        )
        proxies[host] = st.median(h["times_us"])
    result = {}
    for case in ("coding", "story"):
        group = [r for r in live if r["case"] == case]
        require({x["trial"] for x in group} == {1, 2, 3}, "missing live repeat")
        rounds, emitted, drafts, accepted = 0, 0, 0, 0
        budget = 0
        for r in group:
            v = r["by_width"]
            t = r["timings"]
            require(
                t["predicted_n"] == 512
                and r["counts"]["requests_completed_total"] == 1,
                "request",
            )
            require(sum(x["emitted_tokens"] for x in v.values()) == 511, "emissions")
            require(
                sum(x.get("accepted_drafts", 0) for x in v.values())
                == t["draft_n_accepted"],
                "accepted",
            )
            require(
                sum(x.get("offered_drafts", 0) for x in v.values()) == t["draft_n"],
                "offered",
            )
            for k, x in v.items():
                rounds += x["rounds"]
                emitted += x["emitted_tokens"]
                drafts += x.get("offered_drafts", 0)
                accepted += x.get("accepted_drafts", 0)
                budget += timing[int(k)]["draft_span_us"] * x["rounds"]
        require(emitted == rounds + accepted, "round accounting")
        total = sum(x["timings"]["predicted_ms"] for x in group) * 1000
        result[case] = dict(
            rounds=rounds,
            drafts=drafts,
            accepted=accepted,
            emitted=emitted,
            median_tps=st.median(x["timings"]["predicted_per_second"] for x in group),
            committed_per_round=emitted / rounds,
            mean_round_us=total / rounds,
            estimated_draft_fraction=budget / total,
            projected_gain_pct_no_draft_cost=100 * budget / (total - budget),
            min_async_candidate_tps=drafts * 1e6 / total,
        )
    return dict(
        by_width={str(k): v for k, v in timing.items()},
        live=result,
        head_read_proxy_us=proxies,
        median_observed_head_us=st.median(v for r in trace for v in r["head_us"]),
        link=link["summary"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
