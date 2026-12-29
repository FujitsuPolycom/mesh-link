# Remote DSpark with longer Hyperflare recipe inputs

The three GB10 target ranks generated **1,600 identical output tokens** with and without the 5090. The remote path accepted 1,192 draft tokens within the output budgets in 403 rounds. Five initializations and 403 committed updates matched all 408 worker records. Each request sent at most 128 prompt positions, including after the long-to-short transition.

| Raw completion | Prompt | Output | Prefill blocks | First token | Prefill tok/s | Decode tok/s | Accepted draft tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Selection boundary | 513 | 32 | 5 | 0.98 s | 502 | 64.86 | 25 |
| Ferry dispatch | 417 | 384 | 4 | 0.84 s | 477 | 52.51 | 279 |
| Turbine report | 740 | 1,024 | 6 | 1.35 s | 536 | 56.43 | 766 |
| Repeated turbine input | 1,903 | 128 | 15 | 3.42 s | 554 | 89.51 | 109 |
| Fresh short request | 17 | 32 | 1 | 0.14 s | 106 | 27.94 | 13 |

These are individual fixed-length, single-stream diagnostics on DeepSeek V4.1 Flash 1214 at temperature 1.0, with one seed per prompt and no sampling filters. The 1,903-token input repeats source text to test capacity. No measured completion hit EOS. The 1,024-token completion decoded at 46.77, 54.81, 63.17 and 65.01 tok/s across quarters. Prefill uses Hyperflare's 128-row recipe decoder. Its rate includes draft initialization, while the first-token timer ends when the first target token is available. Decode excludes that token and prompt processing. These results do not measure native Helios serving or establish a speedup over local drafting.

## What runs

The [recipe handoff](../hf-recipe/README.md) retains the last 128 live rows and projects them once. The 1,903-token case starts the 5090 at position 1,775. The 17-token case then starts at zero. Prompt initialization transfers at most 393,216 BF16 payload bytes over the 1 GbE link, with no per-chunk draft round trips. Only verified prefixes advance the 5090's window.

The lab installs the [cutoff tie-break](../fast-proof/README.md) around capture for prefill and verification whenever a request exceeds 496 combined positions. All three ranks checked every active selection. Across 281,142 row checks 89,343 native position lists changed at ties, with no score or candidate coverage errors. The eight source layers contributed five full-rate and three half-rate streams. Empty and padded rows do not count as live history. The three ranks reported maximum sampled RSS of 3,215,220 / 3,204,496 / 3,218,344 KiB, and the remote worker sampled 2,392,004 KiB. All reported zero process swap. The minimum sampled free device memory on a Spark was 1,350,873,088 bytes.

## Local use

The [larger prefill comparison](../hf-1024/README.md) covers opt-in 512- and 1,024-row chunks. Keep 128 rows for the baseline. Larger chunks can change the continuation at the same seed.

From the Hyperflare workspace, use the existing private NVMe staging and the four available GPUs. This example runs two independent raw completions with a single load. The second file starts a fresh history. The command runs a target-only check for each file before returning the verified text.

```powershell
$lab = 'mesh-link/dspark/ring03/tp3'
python -B "$lab/hf_prompt.py" --file "$lab/hf-wide/examples/turbines.txt" --file "$lab/hf-wide/examples/map.txt" --tokens 128 --seed 7138
```

Use a positional prompt or repeated UTF-8 `--file` arguments. Up to 2,031 input and output tokens combined fit per request, leaving space for a final verification block and following proposal. The limit applies independently to each file. The command uses the trusted lab network and writes prompt data and traces to lab scratch. Use non-sensitive inputs. The first load takes a few minutes.

The two-file run (`../hf-files/r0-branch.json`, raw trace omitted) returned 128 checked tokens per input. The 740-token prompt reproduced the first 128 output IDs from the separate 1,024-token generation. The next request sent just its 16 input positions at offset zero. The [worker trace](../hf-files/peer.json) contains 87 exchanges over one connection.

## Evidence and path to main

The [local Recipes patch](recipe-qualification.patch) applies to `1c4b9e62b105b7f25b3274f0e0aaf6730211e175`. Applying it to a temporary index at that revision reproduced the staged tree exactly. It contains the qualification module, CPU tests and the remaining qualification task. The Python transport, CUDA capture hooks and machine addresses stay outside that patch. Core and FlashInfer are unmodified. The [native contract boundary](../hf-recipe/README.md#native-integration-boundary) still applies.

For the fixed cases, launch `python -Bu hf_lab.py worker` from the TP3 directory. After READY run `python -B hf_lab.py recipewide` in a second shell. Wait for three zero exits in `python -B hf_lab.py status` and a clean worker exit, then run `python -B hf_lab.py collect NEW` and `python -B hf_report.py NEW --wide`. Verify the saved run with `python -B hf_report.py hf-wide --wide`. The [pinned hashes](sources.json) include the rank and worker scripts. [The measured driver](../hf_trial.py) predates the file-list interface.

[Summary](summary.json) · Rank 0 (`r0-branch.json`, raw trace omitted) · Rank 1 (`r1-branch.json`, raw trace omitted) · Rank 2 (`r2-branch.json`, raw trace omitted) · [Worker](peer.json)
