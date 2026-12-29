# Initial recipe consistency check

These traces are a failed control. The [independent target run](../hf-target/r0-branch.json) and the paired target and remote run (`r0-branch.json`, raw trace omitted) used the pulled recipe and a 128-position prefill graph. Four of five paired requests differed. Those same four target-only outputs differed across launches. All ranks rejected the paired run. The worker sent five initial suffix replies and 84 decode replies.

The Spark launcher omitted the deterministic dynamic MoE output setting used by the earlier isolated lab. The follow-up [control](../hf-controls/r0-branch.json) and [integration test](../hf-recipe/README.md) use that setting on the Spark ranks as well as the 5090. This comparison checks the complete runs and does not isolate the first diverging operator.
