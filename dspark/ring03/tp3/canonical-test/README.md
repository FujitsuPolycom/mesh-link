# Long sampling with stable history selection

**All eight comparisons matched target-only generation exactly.** Both 417-token dispatch prompts used the same text with different seeds. Each produced 384 tokens in all four arms. The 740-token maintenance prompt produced 1,024 identical tokens with trim, later and target-only generation. No measured sequence reached EOS. All 1,700 worker exchanges matched the request logs. On the two dispatch seeds the scoring-only arm reproduced the baseline proposal and verification decisions.

| Prompt | Policy | Prefill tok/s | First token, s | Decode tok/s | End-to-end tok/s | Rounds |
|---|---|---:|---:|---:|---:|---:|
| Dispatch, two seeds | Trim | 114.13 | 3.64 | 48.56 | 33.27 | 235 |
| Dispatch, two seeds | Scored | 110.90 | 3.75 | 47.90 | 32.66 | 235 |
| Dispatch, two seeds | Later | 111.65 | 3.72 | 48.25 | 32.89 | 233 |
| Dispatch, two seeds | Target | 120.28 | 3.47 | 21.49 | 18.04 | 766 |
| Maintenance, one seed | Trim | 104.84 | 7.05 | 62.10 | 43.51 | 226 |
| Maintenance, one seed | Later | 111.06 | 6.65 | 63.73 | 45.08 | 223 |
| Maintenance, one seed | Target | 120.87 | 6.12 | 22.15 | 19.58 | 1,023 |

The later fork won on 6/36 attempts across the dispatch prompts and 4/16 attempts on maintenance. It reduced round count in both workloads but only beat trimming on the single maintenance run. Its decode quarters there were 52.24, 61.54, 76.33 and 70.18 tok/s, yielding 3.60, 4.44, 5.70 and 5.19 tokens per round. Its application traffic averaged 1.58 Mb/s across the 1 GbE link. The target-only arm uses one live row in an eight-row graph, so it is a correctness control. This experiment does not establish a gain over optimized on-device speculation or give a sustained mixed-workload rate of 63.73 tok/s.

Across the three ranks including warmups, the reference counted 390,537 active row selections. It changed 98,874 selected position lists, with zero changes in recomputed score multisets and zero invalid coverage checks. Peak sampled RSS was 2,946,912 / 2,940,016 / 2,948,840 KiB including closeout. The 5090 worker sampled 2,396,320 KiB. All processes reported zero swap and exited successfully. Minimum sampled free device memory on a Spark was 945,348,608 bytes.

## What changed

The [original long trial](../long-test/README.md) produced different tokens beyond 512 context positions, including when both arms used the same draft policy. [Fixed-state replay](../stable-test/README.md) reproduced the discrepancy without a remote drafter. This run takes the two dispatch seeds and the maintenance seed from that trial and repeats them with the 5090 active and a [stable PyTorch reference](../stable_index.py) on each Spark. The scored arm still ignores the additional 5090 choices. Each prompt also runs through the same reference with no drafter, one live target row at a time.

The reference uses the original packed MXFP4 data, checks candidate coverage and compares the sorted scores of the original and canonical selections on every step. When several positions have the same score, earlier positions win. It keeps the lookup tensors alive with their CUDA graph, including for inactive or partially filled blocks. The [initial lifetime failure](../long-interrupted/README.md) and both original long-context divergences are recorded separately. This reference is an isolated diagnostic with a 2,048-position limit. It does not modify the native FlashInfer selector or deploy a server.

Throughput is total output tokens after the first divided by total decode time. The first-token timer includes prompt processing, cache initialization and random draw generation, and ends before the first draft is returned. Prefill includes draft priming. End-to-end timing includes that entire path and decode, excluding model loading, tokenization, detokenization and HTTP. The schedule uses fixed-length raw completions, temperature 1.0 and no truncation of the vocabulary. The [same stop and timing conventions](../long-test/README.md) apply to the original and reference runs.

## Reproduction

Run `python -B long_report.py canonical-test` from the TP3 directory to audit saved traces. To rerun on the staged lab, start `python -Bu ../peer.py --seven --tree --coupled --long`. Wait for READY and run `python -B run.py canonical`. Wait for three zero exits with `python -B run.py status` and the 5090 worker exit, then use `python -B collect.py NEW --branch` and `python -B long_report.py NEW`. Only one lab group can use the staging directories at a time.

[Summary](summary.json) · [Lab hashes](lab-sha256.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · Rank 1 (`r1-branch.json`, raw trace omitted) · Rank 2 (`r2-branch.json`, raw trace omitted) · [5090 worker](peer.json)
