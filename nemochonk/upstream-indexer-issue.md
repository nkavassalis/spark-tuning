# Draft issue for mistral/Mistral5-NemoChonk-Preview: long-prompt prefill on SM120 is dominated by the padded indexer

**Not posted.** For the user to review and post as an issue (not a PR: the fix needs kernel work in the fork, which we haven't
written). Everything below the line is the issue body. Profile files and method: `NEMOCHONK.md` "Where long-prompt prefill time goes".

---

**Title:** Mistral 5 Nano: long-prompt prefill on SM120 (GB10) is dominated by the DSA indexer (4 heads padded to 32; fused top-k is SM100-only)

### Setup

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`), fork at `16916ca` plus tonyd2wild's GB10 recipe, two DGX Spark (GB10, SM121)
at TP=2 over the CX7 link, MXFP8 trunk on b12x (`S2`), MTP 2 drafts, 1M context, `max_num_batched_tokens` 8192.

### What we see

Cold prefill slows with prompt length: ~4,000 tok/s at 28K, ~3,080 at 250K, ~2,290 at 500K, ~1,740 at 740K. One cold
249,245-token prefill under the torch profiler (rank 0, 33 steps of 7,744 tokens, 81.2 s of kernel time):

| Per step | context 7.7K | 124K | 240K | whole prefill |
|---|---|---|---|---|
| `deep_gemm::sm120_fp8_mqa_logits<32,…>` (indexer scoring) | 12 ms | 369 ms | 722 ms | 13.3 s |
| `topKPerRowPrefill` (indexer top-2048) | 7 ms | 253 ms | 495 ms | 8.3 s |
| everything else (MoE, GDP, GEMMs, NCCL, sparse MQA) | ~1.9 s | ~1.9 s | ~1.9 s | ~59.6 s |

Everything except the indexer is flat per step. At 250K the indexer is 27% of prefill; extrapolating, ~42% at 500K and ~59% at 1M.

### Why

1. `MistralLarge5Indexer` pads the indexer's 4 query heads to 32 (`_padded_indexer_num_heads`, because DeepGEMM's MQA-logits
   kernel asserts 32 or 64 heads), so the scoring does 8× the needed FP8 math. The 28 extra heads are then multiplied by zero weights.
2. `use_fused_mqa_topk` requires 32 heads and SM100, so on SM120 the indexer materializes FP32 logits for every (query, key) pair
   and runs `topKPerRowPrefill` over them. At 250K that's ~1.1 TB written and read back across the indexer layers, which matches the
   8.3 s of top-k at GB10's ~273 GB/s.

### Possible fixes (estimates from the profile, not measured)

- An MQA-logits path for small head counts (4) on SM120, e.g. a Triton kernel or a DeepGEMM variant: ~11.6 s saved at 250K,
  ~47 s at 500K, ~186 s at 1M.
- `fused_mqa_topk_prefill` for SM120 and for 4 heads: most of the top-k time on top (~8 / ~33 / ~133 s).

Together, a cold 1M-token prompt would go from ~10 min to ~4.5 min on this setup. Decode is unaffected (it reads only the top
2,048). Happy to test a branch on two Sparks.

Things ruled out: the cross-node all-reduce is not link-bound here (forcing `NCCL_PROTO=Simple` changed nothing), and the indexer
already runs DeepGEMM's SM120 kernel, not a fallback.

AI assistance (Claude) was used for the profiling and analysis; I reviewed the numbers and the code paths cited.
