# Live Ring 03 draft offload · December 18, 2026

The [TP3 Hyperflare diagnostic](tp3/README.md) now verifies 5090 drafts on three physical Sparks, including two interleaved histories.

See the [direct 10 GbE comparison and TP3 load test](routes/README.md) and the [follow-up experiments](pipeline/README.md) for the asynchronous implementation and wider verification tests. The results below are the original five-token baseline.

Four GB10 Sparks verified proposals from rtx5090-host's RTX 5090 over the 1 GbE interface on rank 1. **Keep drafting on the ring for speed with this implementation.** The standalone seven-token DeepSeek 1017 estimate in the [component study](../README.md) used a different target and runtime.

| Workload | Local draft | Remote draft | Result |
| --- | ---: | ---: | --- |
| Four prompts, twice per mode, 256 generated tokens each | 79.53 tok/s | 72.77 tok/s | −8.5% pooled decode |
| Same requests including prefill | 73.26 tok/s | 67.64 tok/s | 27.95 vs 30.28 seconds |
| Identical 384-token lists, three trials per mode | 149.32 tok/s | 140.11 tok/s | −6.2% pooled decode |

[Mixed results](summary.json) use local, remote, remote, local order with alternating prompt order. Individual trial files include streamed IDs, usage, timings and verifier counter deltas. The 30–1,619 token prompts covered story, code, counting and log summarization. Pooled decode divides all tokens after the first streamed batch by summed first-to-last stream intervals. The verifier accepted 1,432 of 3,125 offered tokens locally and 1,411 of 3,235 remotely. The three open-ended cases varied even between runs of the same mode. In the story test even the first target token varied. The first_difference entries are zero-based comparisons of trials 0/1, 3/2, 0/3 and 1/2 respectively. Null means exact equality.

The four 512-token trials (steady-*) diverged after the first 461 common tokens. The six fixed-* trials stopped at 384, where all output IDs matched. All six had zero prefix hits, 64 verifier rounds and 320/320 accepted candidates each. Local decode ranged from 146.54 to 150.91 tok/s, remote from 138.96 to 142.05. The additional elapsed decode time divided by verifier rounds was 2.63 ms per round. This includes all orchestration and compute changes. It does not isolate Ethernet. The [worker trace](steps.json) contains 1,078 transactions from 14 live requests including warm-up and run-ahead work. Its last three requests had a median 1.956 ms from receiving the payload through sending the reply for six-row updates. The last two run-ahead proposals per request fall outside the 64 measured verifier rounds. Each record holds the sequence number, starting position, row count and worker nanoseconds. The early a-* and warm-local runs precede the corrected plugin and are excluded.

## Configuration and limitations

The [four temporary containers](ranks.json) used Ring 03's installed vLLM/SIRCL image and DeepSeek-V4.1-Flash-1214 at revision `8108c1f477ea07125394e8be834696f6f9b13cfe`. The RTX worker loaded [matching shards](weights.sha256) using the [pinned Hyperflare archives](../../qwen4/prepare.ps1). All model and kernel storage was on local NVMe. Every Spark worker and the RTX process reported zero swap. RTX host RSS was 2,127,908 KiB and peak Torch allocation was 10,650,334,208 bytes. Both modes used one request, temperature zero, five greedy drafts, standard verification, no prefix cache and no adaptive verification. The managed service normally uses probabilistic block rejection and adaptive verification. The local image uses NVFP4 draft and Markov heads, while the RTX worker uses BF16 heads. This is a comparison of the complete draft paths, with the same verifier. It does not establish stochastic correctness, a memory saving, or support for concurrent clients.

The first attempt stalled because only rank 1 entered a sharded projection. The test was stopped and restarted with every rank performing that gather. Rank 1 sends only the retained context suffix at 3,072 BF16 payload bytes per accepted position, plus a 16-byte header. The RTX worker applies the recipe's KV commit and returns five token IDs and a sequence number in 24 bytes. The four ranks distribute the IDs through an all-reduce of byte values represented exactly in BF16. The original target sampler verifies them. A disconnect or error requires restarting the lab. This protocol assumes a trusted private LAN and a single uninterrupted request stream.

## Recheck

Run `python -B matrix.py` and `python -B audit.py` here for offline checks. The saved logs and measurements are local. The temporary containers were removed, the managed deployment remains stopped, and the RTX GPU was released. Staging remains available for repeat experiments.

On the same idle lab, run `python -B cluster.py create`, then `python -B cluster.py start`. In a separate terminal run `python -B peer.py` and wait for READY. Wait for the verifier's loopback health endpoint on port 18015 to return 200. Set `DSPARK_RESULTS` to a fresh output directory and run `python -B matrix.py --run`. Use `python -B bench.py local list 384 fixed-0` and subsequent local or remote runs in the order in audit.py. The mode switch assumes no overlapping requests. Afterward use `python -B cluster.py local`, `python -B cluster.py stop` and `python -B cluster.py remove`. The host aliases, private staging paths and stopped source container IDs are lab-specific. The standalone launcher uses the same staged environment as the measured manual launch. Only the original lab sequence was run end to end.
