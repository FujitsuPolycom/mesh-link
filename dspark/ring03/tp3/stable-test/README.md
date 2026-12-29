# Why the same long prefix changed target logits

The [long trial](../long-test/README.md) showed different draft scores at positions 512 and 513, even when the verifier ignored the extra candidates. The [replay](../index_probe.py) removes the 5090, sampling and draft selection. It feeds one fixed 800-token sequence from the dispatch control into the original TP3 target in eight-row blocks. At 18 block starts the test snapshots every continuation row and KV page. It runs a reference forward and then restores the snapshot before each of five additional passes through the same graph. It commits once per block. Hooks copy eight layers' inputs, projected queries, selected history positions and attention outputs during capture. The audit also compares feedback and logits.

| Same-state comparisons, per rank | Original selector | Stable reference |
|---|---:|---:|
| Changed below 512 | 0 / 25 | 0 / 25 |
| Changed at or above 512 | 65 / 65 | 0 / 65 |
| Changed logits at or above 512 | 65 / 65 | 0 / 65 |

On ranks 0, 1 and 2 the first observed difference was the selection at layer 20 in 63, 59 and 61 comparisons respectively. For example, in rank 0's first differing comparison (`../repeat-test/r0-index-probe.json`, raw trace omitted), position 515 exchanged history entry 346 for 396. The pinned FlashInfer MXFP4 indexer permits different logical positions at equal-score cutoff ties. The target's first full-rate index source has a 512-entry limit at layer 20. Different histories can carry different values even when their ranking scores tie.

The [diagnostic reference](../stable_index.py) runs the original selector, recomputes dense scores from the same packed MXFP4 queries and keys, sorts equal scores by ascending position, and restores logical order. It compares the original and replacement sets of scores using the recomputed scores. It also checks that every visible position is eligible for the candidate-indexed layers. Across 17,280 inspected row selections (including all three ranks), there were zero score multiset changes and zero candidate coverage failures. The reference exchanged selected positions on 1,296 / 1,309 / 1,332 rows across ranks. The two runs advance along their respective histories. The comparison is between repeated forwards within each run, not cross-run logit equality.

This is a bounded PyTorch reference inside the standalone lab. It does extra work and cannot replace a high-performance indexer in a serving engine. It only covers this geometry and at most 2,048 positions. It leaves installed libraries, source repositories and managed servers unchanged.

From the TP3 directory run `python -B index_report.py` to check both sets of saved evidence. To repeat on the staged lab use `python -B run.py repeat`, wait for three zero exits, and collect with `python -B collect.py NEW --repeat`. Use `python -B run.py stable` and a different output directory for the reference. The probe uses the saved `long-test/r0-branch.json` as the fixed input source. No draft worker should be started for the replay.

[Comparison](summary.json) · Original rank 0 (`../repeat-test/r0-index-probe.json`, raw trace omitted) · [Stable rank 0](r0-index-probe.json) · [Rank 1](r1-index-probe.json) · [Rank 2](r2-index-probe.json)
