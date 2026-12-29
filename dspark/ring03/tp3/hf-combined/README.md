# Run the local DSpark experiments together

Two independent temperature-1.0 completions shared one load of DeepSeek V4.1 Flash 1214 on three GB10 Sparks and an RTX 5090 on 1 GbE. The test used GPU read-ahead, tuned draft kernels, the selective two-path policy, 1,024-row prefill and guarded encoder-only execution. Each response matched all 512 output IDs from a target-only control with full decoder work at the same chunk width. All 343 draft exchanges matched the logged positions, lengths, sequence numbers and action codes.

| Prompt | Input tokens | Encoder-only chunks | First token | Prefill tok/s | Decode tok/s | Verification rounds | Target-only rounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Turbines | 740 | 0 | 0.50 s | 1,358 | 45.29 | 177 | 511 |
| Harbor | 1,331 | 1 | 0.90 s | 1,438 | 48.92 | 164 | 511 |

Each prompt sent 128 positions to initialize the 5090. The [harbor log](harbor.txt) contains a unique pump repair label at 08:00. Generation began with `COBALT-FERN-731` and identified Southwind, even though the label fell in the first, encoder-only chunk. This checks one retrieval example. It does not validate all subsequent prose or establish retrieval quality in general. The turbine answer matched the first 512 output tokens of the separate [long completion](../hf-1024-long/summary.json). Neither output reached EOS within the budget.

The draft worker's median decode reply took 2.64 ms from complete payload receipt to reply. The three ranks reported 3,291,320 / 3,288,228 / 3,303,876 KiB RSS at exit. The worker sampled 2,348,600 KiB RSS. All reported zero swap and exited successfully. Timings are for the measured remote arm and exclude startup, tokenization and the separate control pass.

## Try the same run

Run from the Hyperflare workspace on workstation with the [pinned lab staging](../hf-recipe/README.md) available. Use non-sensitive text on the private LAN. The diagnostic writes input and output traces on the lab hosts and checks each request against a separate target-only generation before printing the result.

```powershell
$lab = 'mesh-link/dspark/ring03/tp3'
python -B "$lab/hf_prompt.py" --file "$lab/hf-wide/examples/turbines.txt" --file "$lab/hf-combined/harbor.txt" --prefill-rows 1024 --tokens 512 --seed 7138 --tune-worker --draft-policy balanced --encoder-prefill
```

The default policy `ahead` overlaps sampling-buffer preparation on the RTX. Use `standard` for the synchronous control or `balanced` for the experimental two-path rule. Tuning takes extra startup time. The default 128-row prefill retains the baseline behavior. The optional encoder-only mode needs 512 or 1,024 rows and skips a complete chunk's decoder only when more than 256 positions remain. Changing the width can change the continuation. The lab allows 2,031 combined input and output tokens per request.

This is a recipe-level diagnostic with Python coordination. Core and FlashInfer are unchanged. The [local Recipes patch](recipe-qualification.patch) covers the handoff, CPU tests and remaining qualification work. Its staged tree was reconstructed from Recipes `1c4b9e62b105b7f25b3274f0e0aaf6730211e175`. The machine-specific transport and experimental attention hooks stay in the lab. Native Helios support for remote proposals remains outside this patch.

[Result](summary.json) · Target trace (`r0-branch.json`, raw trace omitted) · [Worker trace](peer.json) · [Pinned sources](sources.json) · [Draft comparison](../hf-draft-tuned/README.md) · [Encoder comparison](../hf-encoder1024/README.md)
