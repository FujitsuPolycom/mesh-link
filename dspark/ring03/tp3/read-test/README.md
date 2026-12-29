# TP3 Engram read-ahead experiment

On three physical GB10s with the 5090 drafting seven candidates, the verifier stages sparse Engram rows from local NVMe. Every row needs 256 weight bytes and eight scale bytes. The lab's optional read-ahead path tells Linux which offsets it will need before reading any of them. It then runs the same checked blocking reads and moves the same bytes to the GPU. It does not quantize activations, drop rows or change the verifier.

## Live findings

Eight new story prompts ran with 48 output tokens each. During the first pass, we alternated read-ahead off/on/on/off in blocks of four steps, inverting the order for alternating prompts. We ran each prompt again with the opposite assignments at the same positions. The same eight prompts also ran with all hints enabled, all disabled and adaptive verification with hints. No system page caches were cleared, so the initial pass should not be read as a guaranteed cold-cache measurement.

| Rank 0 median per decode step | Ordinary reads | Read ahead |
| --- | ---: | ---: |
| First pass, staging | 51.22 ms | 2.03 ms |
| First pass, whole round | 145.14 ms | 83.45 ms |
| Repeat pass, staging | 1.35 ms | 1.47 ms |
| Repeat pass, whole round | 81.99 ms | 81.01 ms |

The first-pass groups contained 98 ordinary and 97 hinted steps. Each step received the opposite treatment on its repeat. These are medians of groups, not a request-level speedup. Staging includes input packing, hash extraction, reads and transfer. The round also includes GPU work, cross-rank agreement, cache commit and the 5090 exchange. Slow ranks can extend GPU collective waits. The three ranks' first-pass staging medians with read-ahead ranged from 2.00 to 2.05 ms. Without hints they ranged from 50.49 to 62.10 ms.

All eight stories matched across all four fixed-width passes, including every output ID. Warm full-request decode rates were 23.67 tok/s without hints and 23.78 with hints. The adaptive version reached 26.75 tok/s but produced a different continuation for every story. Keep it opt-in. A separate [depth comparison](../depth-test/README.md) shows the behavior on other prompts.

In a [separate replay regression](../read-control/summary.json), the standard fixed-width path used read-ahead for every step. All 224 output IDs matched both the target-only control and the previous run without hints. This included a 185-token prompt, cache wraparound and a repeated request. All three ranks exited successfully. Re-run its audit with `python -B validate.py read-control`.

## Evidence and reruns

The [report](report.json) comes from the rank traces and peer record. Use `python -B read_report.py read-test` from the parent directory. The audit checks rank agreement, proposal prefixes, rejected tokens, committed positions, feedback sizes and experimental assignments. It checks the measured suffix of the worker trace because two warmups precede the trials. The adjacent depth-test/r*-reads.json files hold the isolated randomized storage probes. Those compare first reads from separate sampled offsets and verify identical bytes on repeated reads.

The [TP3 staging and setup](../README.md) still apply. Start the seven-candidate peer and run `python -B run.py reads` for the counterbalanced test. Collect with `python -B collect.py NEW --reads` after all ranks report zero exit status. Use `python -B run.py replay --read-ahead` for the fixed-width correctness suite. Run `python -B run.py depth` separately with a fresh peer for the depth trial and collect with `--depth`. The depth and read experiments specify their own policies. Each lab uses one active request and synthetic benchmark prompts with the real 1214 checkpoint. No installed service or upstream repository was changed.
