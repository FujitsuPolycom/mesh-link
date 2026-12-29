"""Read an Nsight SQLite export on the profiling host and label MTP regions."""

import itertools
import json
import sqlite3
import sys

db = sqlite3.connect("file:" + sys.argv[1] + ".sqlite?mode=ro", uri=True)
sql = """select correlationId,graphId,start,end,s.value,gridX
from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
order by correlationId,start"""
result = []
for (corr, graph), rows in itertools.groupby(db.execute(sql), lambda t: t[:2]):
    spans = list(rows)

    def find(name):
        return [i for i, x in enumerate(spans) if x[4] == name]

    if not find("ChainSpeculativeSampling"):
        continue
    n = len(find("_draft_scores"))
    pack = find("_pack_draft_metadata")
    (validate,) = find("_validate_round")
    sample = find("_select_and_sample")
    (accepted,) = find("ChainSpeculativeSampling")
    heads = [
        i
        for i, x in enumerate(spans)
        if x[5] == 7760 and "NVFP4MultiRowTCGemvKernel" in x[4]
    ]
    if not (
        len(pack) == n + 1
        and len(sample) == len(heads) == n
        and validate < accepted < pack[-1]
    ):
        raise ValueError("unexpected speculative kernel pattern")
    for i in range(n):
        if not (pack[i] < heads[i] < sample[i] < min(validate, pack[i + 1])):
            raise ValueError("bad proposal order")
    pre = spans[0][2]
    end = max(t[3] for t in spans)
    result.append(
        dict(
            corr=corr,
            graph=graph,
            width=n + 1,
            kernels=len(spans),
            start_ns=pre,
            graph_us=(end - pre) / 1000,
            before_validate_us=(spans[validate][2] - pre) / 1000,
            draft_span_us=(spans[sample[-1]][3] - spans[pack[0]][2]) / 1000 if n else 0,
            head_us=[(spans[i][3] - spans[i][2]) / 1000 for i in heads],
            absorb_us=(end - spans[pack[-1]][2]) / 1000,
            target_and_commit_us=(spans[pack[-1]][2] - spans[validate][2]) / 1000,
        )
    )
if not result:
    raise RuntimeError("no speculative rounds")
print(json.dumps(result))
