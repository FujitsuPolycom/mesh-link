# Overnight TP3 and RTX 5090 check

## Morning audit

The test ran from 11:09:16 p.m. to 5:40:02 a.m. Central. All 3,415 cycle records matched across the three rank journals. All 424,560 worker transactions matched the expected stream, sequence, position and row count, including isolated replays. The harness compared 1,485,960 proposed IDs against replay. All 857 target-only comparisons matched. Live draft acceptance was 70.89%.

| Interleaved sessions | Aggregate output tok/s | First 400 cycles | Last 400 cycles |
|---|---:|---:|---:|
| 2 | 38.38 | 38.28 | 38.64 |
| 4 | 36.94 | 36.97 | 37.12 |

Rates include prompt processing during the live portion and exclude isolated replay and the target-only checks. The 5090 spent a median 2.18 ms per live worker call and 2.28 ms at p95, excluding inbound transfer. All four processes exited successfully. No test workers remained at the morning check.

The highest sampled Spark GPU temperature was 61 °C. Each Spark reported zero process swap throughout. The lowest sampled CUDA free memory was 0.86 GiB, even though the range of allocated Torch tensor memory stayed below 1 MiB per rank. The cause of the reduced headroom is unresolved.

## Final collector snapshot

**Completed** · Updated 2026-12-19 05:40:12 Central Standard Time on workstation.

Three Sparks verify greedy DeepSeek 1214 proposals. One RTX 5090 takes turns between independent histories. No Jetson hardware participates. The hard cutoff is 05:45 Central on December 19.

Rank 0 has recorded **10,246 requests** and **648,976 generated tokens** in 3,415 complete cycles.

- Two-stream cycles 1,707
- Four-stream cycles 1,708
- Proposed IDs checked by replaying the same histories in isolation 1,485,960
- Target-only comparisons 857, with 0 differing continuations
- Accepted draft tokens 547,447 of 772,247 offered

| Host | Status | Complete cycles | Last GPU temperature | Process swap |
|---|---|---:|---:|---:|
| rtx5090-host | exit 0 | — | — | — |
| spark-0 | exit 0 | 3415 | 55 | 0 |
| spark-1 | exit 0 | 3415 | 59 | 0 |
| spark-2 | exit 0 | 3415 | 58 | 0 |

Temperatures are in °C and swap is in KiB. Totals cover completed cycles only. A differing target-only output is retained for review. A draft replay mismatch aborts the run.
