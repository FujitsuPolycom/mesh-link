# RTX 5090 draft latency and verification yield

The [paired trial](summary.json) uses DeepSeek V4.1 Flash 1214 on three GB10 Sparks and rtx5090-host's RTX 5090 over 1 GbE. These are temperature-1.0 raw completions with 128-row prefill and the same eight-row verification budget. The [three text inputs](../draft_cases.py) use fresh seeds and fixed outputs of 192, 192 and 256 tokens. Each variant ran twice per prompt with reversed order. No measured output hit EOS. Discard the short warmup. Time excludes setup, prefill and the first output token.

The **standard** worker prepares the next 32-position block of random words on the CPU but waits until the next request needs them to upload and transform them. **Ahead** performs that upload and Gumbel conversion on a separate 5090 stream while the Sparks verify. Only the seed is exchanged, as before. The worker finishes the copy and transform before handing the tensor to the request stream. The block is bounded, and a fresh request retires its predecessor's work. **Balanced** keeps GPU read-ahead and gives the verifier a four-candidate line and two-candidate sibling when the estimated yield is more than 6% above both the line and the usual three-way fork. The 6% margin was chosen on earlier traces. The score is a heuristic.

| Untuned worker | Worker p95 | Complete exchange p95 | Rounds | Verified output per round | Pooled tok/s | Passes |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 12.02 ms | 13.22 ms | 384 | 3.32 | 50.96 | 50.26, 51.68 |
| Ahead | 6.53 ms | 7.76 ms | 384 | 3.32 | 51.77 | 51.76, 51.79 |
| Balanced | 6.51 ms | 7.70 ms | 376 | 3.39 | 52.12 | 51.52, 52.73 |

Worker time spans receipt of the complete feedback through sending the reply. Exchange time includes host staging, Ethernet, the worker and proposal redistribution on the Spark fabric. The worker p95 improvement came from the 44 refill calls, whose mean fell from 12.01 to 6.42 ms. The mean of all exchanges fell by 0.67 ms. The candidate policy selected two paths on 42 rounds and the sibling won 10 times. It saved two prose and six report rounds, with no change in the coding round count. The sample is small. Gains from changing branches were workload-dependent.

All 18 measured speculative completions matched target-only output. All six standard/ahead pairs had identical proposals, decisions and commits. The [worker trace](peer.json) matched all 1,216 exchanges, including the read-ahead bit and exact block refill boundaries. Ranks reported sampled RSS of 3,288,320 / 3,273,896 / 3,297,232 KiB with zero swap, the 5090 sampled 2,359,636 KiB RSS with zero swap, and all ranks exited zero. See the [source record](sources.json), rank 0 (`r0-branch.json`, raw trace omitted), rank 1 (`r1-branch.json`, raw trace omitted) and rank 2 (`r2-branch.json`, raw trace omitted).

From the TP3 directory run `python -B hf_draft_report.py hf-draft`. For a new staged run, start `python -Bu hf_lab.py worker`, wait for READY, then `python -B hf_lab.py recipedraft`. Wait for the worker and all three ranks to exit cleanly. Use `python -B hf_lab.py collect NEW` followed by `python -B hf_draft_report.py NEW`. The [tuned trial](../hf-draft-tuned/README.md) uses the same workload and the worker's `--tune` option.
