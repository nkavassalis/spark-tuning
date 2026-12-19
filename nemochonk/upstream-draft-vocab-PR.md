# Draft PR for mistral/Mistral5-NemoChonk-Preview: `draft_vocab_file`

Branch: `nkavassalis/Mistral5-NemoChonk-Preview:draft-vocab-head` (one commit on `16916ca`). **Not opened.** The fork's
contribution policy bans pure agent PRs: the submitter must review every changed line, run the tests and defend the change,
and add the DCO `Signed-off-by:` themselves (`git commit --amend -s`). Before opening it: run their `pr-checklist` skill and
`pre-commit run`. Ruff 0.17.2 check/format and typos were run on the changed files and pass. Then paste the body below.

---

### Motivation

A drafter that shares the target's lm_head reads every row of it on each draft pass. Mistral 5 Nano's head is 262,144 x 3,072 BF16,
and in a decode profile on two DGX Sparks (GB10, TP=2, MTP 2 drafts, `stock` weights) the two draft passes spent 9.6 ms of a
51 ms step in that head (cuBLAS GEMV, ~4.6 ms each). The drafter only proposes tokens: a short list of the tokens the model
actually writes is enough, and the target still verifies with its full head.

### Modifications

- `SpeculativeConfig.draft_vocab_file`: a JSON file of token ids (list or `{"token_ids": [...]}`); EAGLE and MTP drafters
  that share the target lm_head (not Gemma 4's own head). Not combinable with `draft_lm_head_quantization`.
- `online/lm_head.py`: `pruned_lm_head_copy` builds a `PrunedLMHead` holding this rank's rows of the list. It is derived
  state like the quantized copies: `_SOURCES` now maps each copy to its source head and a derive function, so the existing
  refresh-on-weight-replacement and reload swap cover both kinds.
- `LogitsProcessor._apply_head`: a pruned head is projected onto its rows (through the normal path, so fp32 `head_dtype`
  and quantized-method dispatch are unchanged) and scattered into the full shard with -inf elsewhere. `_get_logits`,
  `get_top_tokens` and `get_top_k_tokens` all go through it, so greedy, probabilistic and local-argmax drafting work as before.
- `eagle/utils.py`: `share_target_lm_head` installs the pruned copy where it already installs the quantized one.
- Docs: `docs/features/speculative_decoding/mtp.md`.

No duplicate: searched open/closed PRs and issues for draft vocab / pruned vocab / draft head; the related open #18 quantizes
the drafter's head copy instead (fewer bytes per row rather than fewer rows); the two are complementary but not combined here.

### Result

Mistral5-NemoChonk-Nano-95B-A7B-Preview, 2x DGX Spark (GB10, sm_121) over ConnectX-7 RoCE, TP=2, MTP 2 drafts, tonyd2wild's GB10
recipe `S2` (stock weights, MXFP8 trunk on b12x). Measured with an earlier runtime patch with the same logic (scatter into the
shard after projecting the kept rows); the list is the model's own generations' top tokens plus a code/prose frequency fill-up,
32,768 ids, 99.0% coverage of held-out generated tokens. 500 tokens `ignore_eos`, median of 3, code/TS/edit prompts at 1K and
128K characters, `reasoning_effort=high`:

| Draft head | tok/s T=0 | tok/s T=0.6 | acceptance length | ms per engine step |
|---|---|---|---|---|
| full | 44.8 | 44.1 | 1.98 / 1.95 | 44.1 |
| pruned to 32,768 | **54.0** | **52.8** | 1.99 / 1.95 | **36.8** |

Model evaluation (pruned vs full, same server settings, paired per problem): no measurable change.
Sampling as on the model card (temperature 1.0, top_p 1.0, min_p 0.005; long context greedy), 32K-token budget, one run each. "Pairs" are
problems only the pruned run solved / only the full run solved, two-sided sign test.

| Task | full head | pruned 32,768 | pairs | p |
|---|---|---|---|---|
| LiveCodeBench, 80 stdin problems (`reasoning_effort=high`) | 73.8 | 72.5 | 1 / 2 | 1.0 |
| HumanEval+ (`high`) | 94.5 | 95.1 | 1 / 0 | 1.0 |
| HumanEval+ (`low`) | 93.3 | 92.7 | 3 / 4 | 1.0 |
| MBPP+ (`low`) | 79.1 | 78.6 | 10 / 12 | 0.83 |
| Long-context retrieval, 64K/128K prompts (144 questions) | 99.3 | 98.6 | 0 / 1 | 1.0 |

Greedy outputs are not bit-identical run to run on this stack even without the change (2 runs of the same unpatched server
agree on 4 of 24 prompts), so the check is the evaluation, not an identity test.

### Tests

On `16916ca` + this commit, GB10 (sm_121), vllm-omni nightly image, Python 3.12 (the image's; the guide asks 3.13+ for perf work):

```
$ pytest -q tests/v1/worker/test_gpu_draft_vocab.py tests/v1/worker/test_gpu_draft_lm_head.py
FAILED tests/v1/worker/test_gpu_draft_lm_head.py::test_tracks_bf16_head_through_logits_processor[nvfp4-0.15-0.75]
FAILED tests/v1/worker/test_gpu_draft_lm_head.py::test_refresh_follows_target_update[nvfp4]
FAILED tests/v1/worker/test_gpu_draft_lm_head.py::test_draft_weight_update_loads_lm_head[nvfp4]
FAILED tests/v1/worker/test_gpu_draft_lm_head.py::test_layerwise_reload_of_drafter_keeps_copy
4 failed, 8 passed, 89 warnings in 29.13s
```

The same four fail on unmodified `16916ca` on this GPU (`4 failed, 4 passed in 16.11s`): NVFP4 W4A16 cases on sm_121. All four
new tests pass (`test_gpu_draft_vocab.py`: masked equality with the full head for `head_dtype` None and fp32, `get_top_tokens`,
refresh after a target weight update with the same storage, out-of-range ids rejected).

AI assistance (Claude) was used to write this change. [Submitter: only keep the next sentence once it's true] I have reviewed every changed line and re-run the tests above myself.
