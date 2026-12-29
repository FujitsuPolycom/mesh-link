# Ring 03 link comparison and TP3 capacity check

## Live TP4, seven greedy candidates

The four Sparks ran one isolated DeepSeek V4.1 Flash 1214 verifier for all three paths. We used the [seven-candidate configuration](ranks.json) with one request, fixed verification depth, prefix caching off and the normal synchronous drafter. The same RTX 5090 worker served both offload paths. Rank 1 used its 1 GbE LAN interface. Rank 0 used the existing direct 10 GbE cable to rtx5090-host. Both ends negotiated 10,000 Mb/s. Both sockets were established. The [worker trace](worker.json) shows 745 LAN requests and 753 direct requests including warmup and run-ahead work. The test changes the sending rank and path together, so it compares actual deployments and cannot isolate the effect of line rate alone.

| Measurement | Local on Sparks | 1 GbE | Direct 10 GbE |
| --- | ---: | ---: | ---: |
| 384-token list, pooled decode tok/s | 165.65 | 157.11 | 157.35 |
| List, observed decode range | 164.04–167.23 | 154.12–163.69 | 156.59–158.35 |
| List, end-to-end tok/s | 150.95 | 143.74 | 143.62 |
| Full eight-row exchange, median ms | — | 2.758 | 2.514 |
| Of which RTX worker, median ms | — | 2.122 | 2.122 |
| Code, prose and log summary, pooled decode tok/s | 66.78 | 60.64 | 60.04 |

All 18 list runs returned the same 384 IDs. The six groups used all permutations of the three modes. The direct link shortened the median full exchange by 0.245 ms. The measured decode change of +0.15% sits inside run variation. Direct offload remained 5.0% behind local drafting. Each full update sends 24,592 bytes and returns 32 bytes. At line rate the serialization difference alone is about 0.177 ms. The timing includes staging and receipt, and excludes the sharded projection before sending and the rank distribution after receiving.

The 18 mixed requests generated 192 tokens each, with two runs per prompt per placement. All 18 sequences differed. Changes in acceptance and output make the mixed numbers descriptive only. See [summary](summary.json), [LAN trace](remote.csv) and [direct trace](direct.csv). The per-request JSON files include the IDs, verifier counters, timings and cache state. Use `python -B route_report.py` in the parent directory to validate the records and recompute the figures. A live rerun uses the isolated lab's seven-token creation and start commands, `python -Bu peer.py --seven --dual` and `python -Bu routes.py` with a fresh output directory. Run only one request at a time and switch routes at request boundaries.

## Three physical GB10s

SparkRing rejected a three-Spark plan for the installed TP4 profile. The vLLM configuration checks for even division of the 64 attention heads, which fails at width three. Its existing DSpark plugin cannot be used directly on that topology.

The separate Hyperflare recipe pads output groups and supports a three-rank chain. Its planner was exercised with each host's measured CUDA memory, the original 1214 revision, CSF compression, one request and 8,192-token prefill. The production loader then placed ranks 0, 1 and 2 on spark-0, spark-1 and spark-2 concurrently. This exercise checks actual weight storage. It does not run network collectives, allocate all serving state, prepare a verifier graph or produce TP3 tokens. The large Engram tables stay on NVMe. The [loader](../tp3_load.py) and [coordinator](../tp3_probe.py) use the pinned source archives described in the [component study](../../README.md).


Both layouts loaded all 40 target layers on each rank. The second run retained the 5,120-wide main projection and normalization and the three 512-wide KV projections while omitting the local draft layers and draft-specific heads. The loader's Torch allocation fell by **2.587 GiB per Spark**. CUDA free memory varied between runs, so it is reported separately. No loading process swapped.

| Host | Local DSpark allocated GiB | Feedback only allocated GiB | Local free GiB | Feedback only free GiB |
| --- | ---: | ---: | ---: | ---: |
| spark-0 | [96.133](tp3-r0.json) | [93.546](tp3-feedback-r0.json) | 4.03 | 6.97 |
| spark-1 | [96.133](tp3-r1.json) | [93.546](tp3-feedback-r1.json) | 4.55 | 7.31 |
| spark-2 | [96.133](tp3-r2.json) | [93.546](tp3-feedback-r2.json) | 4.55 | 7.41 |

These numbers do not include the full serving graph, KV cache and runtime working space. The estimate of 88.61 GiB for planned weights fell below actual standalone allocations. The [subsequent TP3 diagnostic](../tp3/README.md) uses the Hyperflare verifier and a Python-side draft interface. The live vLLM test does not remove any local weights.

The TP3 ranks used core f5df933f89d07c4a4a08bd2fb6440d91f3b50627, recipes 05d0c86f44132cd848ff2b641e15766fcbe6e7b0 and FlashInfer 69ede0835dd76d2f76d35015b938451f5247760e. Only progress instrumentation wrapped the layer loader. All three nodes loaded the full rank-specific checkpoint tensors from local NVMe and held them simultaneously before release. The temporary TP4 containers were removed and all five GPUs released.
