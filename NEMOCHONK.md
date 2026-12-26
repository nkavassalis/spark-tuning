# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on the dual DGX Spark

**Question (2026-12-18):** put [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
("Mistral 5 Nano", revision `734979ee`, uploaded 2026-12-17) through the usual tests at TP=2 across both Sparks, or with expert
parallelism if that works and is faster, at its full 1M context. How much KV does that leave? No re-quantization (user's call):
the checkpoint's own weights only.

**Status 2026-12-19:** serving at TP=2 on both nodes, `VARIANT=S2` with 2 MTP drafts over the pruned 32K draft vocabulary since the 2026-12-19 speed work (below: ~53–54 tok/s;
stock with 3 drafts and the full draft head before that, ~37), 1,048,576 context, open to pi (`LIVE=1`, provider `mistral` in `pi/models.json.example`, a 384K window since the evening of 2026-12-19: see "Retrieval and prefill at 128K–768K"). The user's call
(2026-12-19) is to keep Mistral running rather than return to Qwen. Current state lives in AGENTS.md Purpose.

**Verdict (2026-12-19):** the best hard-problem coder on the cluster other than DeepSeek, and a statistical tie with it: LiveCodeBench
73.8%, post-cutoff AtCoder 69.4%, both beating Qwen FP4-Local at p<0.0001. It ties Qwen on HumanEval+, MBPP+ and GSM8K and leads on long
context. The cost is speed: 36–38 tok/s decode on the 2026-12-18 setup, ~53–54 after the 2026-12-19 speed work (S2, 2 drafts, pruned
draft head, quality unchanged), against Qwen FP4-Local's ~50–63, with reasoning that can't be switched off. ([Quality](#quality))

## Summary

| | TP=2 | TP=2 + EP |
|---|---|---|
| Starts on GB10 | yes, with `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` (below) | yes (Mistral: EP not validated) |
| Weights per node | 31.25 GiB | 31.25 GiB (256 of 512 experts each) |
| **KV pool (GMU 0.75)** | **9,504,542 / 9,444,128 tokens** (two boots) = **9.0× a full 1M request** | 9,459,405 tokens (9.0×) |
| Decode, mean of 6 cells, effort `low` / `high` (tok/s) | **35.6 / 37.6** | 34.0 / 35.4 |
| Engine steps/s (decode ÷ MTP acceptance) | **17.5 / 17.6** | 17.2 / 17.2 |
| Cold prefill 28,275 / 56,590 tokens (tok/s) | 3,716 / 3,651 | 3,711 / 3,665 |
| Warm prefix hit (same prompt again) | 0.51–0.54 s, 115–270 tokens recomputed | same |
| Lowest MemAvailable during boot | 20.9 GiB head, 22.5 GiB worker | — |

**TP=2 wins, narrowly**: prefill is a tie and the engine runs ~2% more steps per second than with EP. Since EP is also the path
Mistral hasn't validated, `nemochonk/up.sh` defaults to plain TP=2 (`EP=1` keeps the other one a flag away).

**KV for 1M context.** Only 8 of the 72 sublayers are attention (sparse MQA with one KV head, FP8), plus the MTP layer and the
top-2048 indexers; the 32 GDP linear-attention layers keep a fixed-size state per request. vLLM gave the KV cache 56.2 / 55.7 GiB
per node (head / worker), i.e. about **6.2 KB per token: one full 1,048,576-token request is ~6 GiB**, and the pool holds
**9.4–9.5M tokens**, nine full-context requests at once (`--max-num-seqs` 16). With one KV head, TP cannot split the cache: each
node keeps the whole KV of every request, so the pool is what fits on one node, not the sum of both. TP=2 still helps because each
node holds half the weights (31.25 instead of the ~60 GiB a single Spark loads, which gave 4.26M tokens in the recipe's TP=1
measurement).

## Setup

Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) supports H100/H200 and B200/GB300 only: its Blackwell
MoE kernel (CuTe-DSL W4A8) needs tcgen05, which GB10 (sm_121) lacks. tonyd2wild's
[GB10 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (pinned at `340d87d6`, used unmodified) sends sm_121
down the Hopper route (Humming SM12x MXFP4 MoE, Triton sparse MQA) in the vllm-omni nightly image, with the fork at `16916ca8` on
precompiled kernels; nothing is compiled. The recipe is single-node; `nemochonk/` adds the second node:

| Step | What |
|---|---|
| `nemochonk/setup_nodes.sh` | recipe checkout on both nodes; weights (63.3 GB) downloaded on the worker in a 2 GB-capped container, sha256-checked against the HF tree, then rsynced to the head over CX7 (417 MB/s, 2.4 min) and re-checked; the recipe's `install.sh` on both |
| `nemochonk/up.sh` | stops every other model; recreates the recipe's `nemochonk` container with the RDMA device and the NCCL/CX7 env (`make_container` in `lib.sh`); runs the recipe's `start.sh` on the head (rank 0) and the worker (headless rank 1) with the multi-node flags as extra `vllm serve` arguments. Knobs `VARIANT` (`stock`/`S2`), `EP`, `MTP`, `MTP_TOKENS`, `MAXLEN`, `MAXSEQS`, `MAXBATCHED`, `GMU`, `LIVE`; `API_KEY` lock-out |
| `nemochonk/down.sh [--fp4local\|--qwen]` | the recipe's `stop.sh` on both, container stopped; optionally back to Qwen |
| `nemochonk/run_suite.sh` | the quality suite, run from the worker (below) |

**Request metrics (2026-12-26):** `nemochonk/up.sh` passes `--enable-prompt-tokens-details` and
`--enable-per-request-metrics` through the shared launch arguments on every launch, so the recipe-managed path retains final per-request
usage/cache details. This is a launcher change only; it does not claim live per-request prefill throughput.

Variants: the recipe's fastest configurations (`E32` 71.5 tok/s, `E`, `B`, `A`, `C`, `D` on one Spark) re-quantize the BF16 and
MXFP8 trunk to INT4/MXFP8/NVFP4 at load time (the recipe measured KL 0.01–0.03 against stock). `up.sh` refuses them. Allowed:
`stock`, and `S2` (same weights, MXFP8 trunk on b12x instead of FlashInfer CUTLASS; the recipe measured KL at the noise floor).
The recipe's bit-exact Triton MoE activation and fused MTP draft graph change no weights.

### What it took (2026-12-18)

- **Fused all-reduce across two machines.** The first TP=2 boot died in model init with `RuntimeError: Failed to send fd`: for
  TP 2–8 the fork wires a fused CuTe-DSL all-reduce + wide-residual kernel whose workspace is torch symmetric memory, shared
  between processes by passing file descriptors, so within one machine only. `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` is the fork's
  own switch to the unfused NCCL all-reduce (its fallback when the fused path is unavailable); `make_container` sets it. vLLM's
  generic symmetric-memory all-reduce disables itself on GB10 by itself ("Device capability 12.1 not supported") and runs PyNCCL.
- **A stalled Docker Hub pull.** The worker's pull of the 22.7 GiB (compressed) image sat for over an hour with one layer at
  "Pulling fs layer" and the rest waiting to extract behind it; nothing to do with bandwidth or the (expired) HF token. Fixed by
  copying the image from the head over CX7 (`docker save | ssh <worker-link> docker load`, 52 GB in 8 min).
- **No HF token.** The head's token had expired; sending it turns even public repos into 401, so the download sends none (the
  repo is public). Single-connection HF throughput was 53 MiB/s (sequential shards; a parallel fetch would be faster, not done).
- **Request format.** `reasoning_effort` is a top-level field (`low`/`high`/`max`; omitted = `high`); `chat_template_kwargs`
  returns HTTP 400 and reasoning cannot be switched off. `scripts/bench_decode.py --extra '{"reasoning_effort":"low"}'` (new) and
  the quality harness's `THINK_KWARGS`/`NOTHINK_KWARGS` (merged at the top level already) carry it. Functional check: chat at
  `low`/`high` (reasoning in `message.reasoning`), one `get_weather` tool call parsed by the `mistral` parser.

## Speed

`scripts/bench_decode.py`: 500 tokens (`ignore_eos`), T=0.6, median of 3, code / code_ts / edit at 1K and 128K characters of
context (102K–127K tokens in Mistral's tokenizer), `VARIANT=stock`, MTP 3, API key locked, `num_requests_running` 0 after each run.

| Config | effort | 1K code / code_ts / edit | 128K code / code_ts / edit | mean | MTP accepted length |
|---|---|---|---|---|---|
| TP=2 | low | 35.5 / 36.2 / 39.2 | 34.2 / 32.3 / 36.2 | **35.6** | 1.88–2.19 |
| TP=2 | high | 36.4 / 37.0 / 43.1 | 34.4 / 35.4 / 39.1 | **37.6** | 2.02–2.40 |
| TP=2 + EP | low | 33.3 / 32.8 / 36.7 | 31.3 / 31.5 / 38.1 | 34.0 | 1.86–2.30 |
| TP=2 + EP | high | 34.1 / 33.5 / 43.3 | 30.9 / 32.2 / 38.4 | 35.4 | 1.83–2.45 |

Decode is flat from 1K to 128K (the GDP layers' state doesn't grow; sparse attention reads top-2048 positions). Effort doesn't
change the per-token rate; the `high`/`low` gap is within the sampling noise of MTP acceptance at T=0.6, which is why the
TP-vs-EP comparison uses engine steps/s (17.5–17.6 vs 17.2).

Against the other models here (COMPARISON.md speed table, same cells): Qwen FP4-Local K=2 63.3 / 49.5 tok/s thinking off / on,
GLM FP4-Local K=3 41.0 / 36.8. Mistral 5 Nano at TP=2 decodes at about GLM FP4-Local's speed and ~60% of Qwen FP4-Local's, and
prefills faster than both (3,650–3,716 vs 2,728 / 2,170 tok/s at 32K). For reference, the recipe's own single-Spark `stock`
measurement is 29.3 tok/s (temperature 0, its own prompts, not comparable cell for cell).

Cold prefill (`scripts/prefix_probe.py --steps cold,warm`, unique nonce per seed): TP=2 7.61 s for 28,275 tokens (twice) and
15.50 s for 56,590; EP 7.62 s and 15.44 s. The first request after a boot is slower (10.10 s for 28,275 tokens on TP=2): warm-up,
discarded. Warm re-sends recompute 115 / 270 tokens and return in ~0.5 s on both, so pi-style re-sent histories hit the cache.

Files: `results/nemochonk/nemochonk-{tp2,ep2}-stock-mtp3-bench_decode-{low,high}-2026-12-18.json`,
`results/nemochonk/nemochonk-{tp2,ep2}-stock-prefix-*-2026-12-18.json`.

### MTP draft length (2026-12-19)

`nemochonk/sweep_mtp.sh`: one relaunch per draft length (`MTP_TOKENS`), `VARIANT=stock`, TP=2, API key locked, effort `high`,
the six cells above at T=0 and T=0.6, median of 3, `num_requests_running` 0 before and after every bench. Engine steps/s =
tok/s ÷ mean accepted length (accepted drafts + 1); ms per step is its inverse (mean over the six cells).

| Drafts | tok/s T=0 | tok/s T=0.6 | accepted length (T=0 / 0.6) | engine steps/s | ms per step | KV pool |
|---|---|---|---|---|---|---|
| 1 | **39.7** | **38.8** | 1.66 / 1.62 | 24.0 | 41.7 | 9.68M |
| 2 | **39.8** | **38.7** | 1.99 / 1.94 | 20.0 | 50.1 | 9.56M |
| 3 (recipe default) | 38.2 | 36.4 | 2.19 / 2.08 | 17.4 | 57.4 | 9.49M |
| 4 | 34.3 | 33.2 | 2.21 / 2.13 | 15.6 | 64.3 | 9.32M |

- **1 and 2 drafts tie and beat 3 by 4–6%; 4 is 10% slower.** Per cell, 2 drafts wins the high-acceptance `edit` cells
  (45.3 vs 41.9 tok/s at 1K, T=0), and 1 draft wins the others by a little. `nemochonk/up.sh` now defaults to `MTP_TOKENS=2`.
  Speculative decoding verifies every draft against the full model, so the draft length doesn't change outputs beyond the usual sampling noise.
- **Each extra draft costs ~7.5 ms of step time** (41.7 → 50.1 → 57.4 → 64.3 ms), on a base of ~34 ms for the full model's
  verify pass. Drafts 3 and 4 add little: draft 3 is accepted ~15% of the time and draft 4 adds 0.02 tokens per step. A draft is one MTP layer plus
  the 262,144-entry output head, so 7.5 ms per draft is a lot for one layer: the profile below shows ~4.6 ms of it is the output head.
- The step-time pattern sets the ceiling for draft tuning: at 34 ms the verify pass alone allows at most ~29 steps/s.
- One run per length. The K=3 rerun came in at 36.4 tok/s at T=0.6, against 37.6 on 2026-12-18 in the same cells, which gives the noise
  (~3%). T=1.0, the card's sampling and what pi sends, was not swept; lower acceptance there would favour fewer drafts.

Files: `results/nemochonk/nemochonk-tp2-stock-mtp{1,2,3,4}-sweep-2026-12-19.json`.

### Where a decode step goes (profile, 2026-12-19)

`PROFILE=1 nemochonk/up.sh` (vLLM's torch profiler on both ranks), `VARIANT=stock`, 2 drafts, effort `high`, T=0, one request
decoding 400 tokens, nothing else running. 30 engine steps were profiled after 10 warm-up steps, with CUDA graphs on as in
normal serving. Kernel time per step, rank 0 (rank 1 within 0.2 ms on every line):

| Kernel group | ms per step | share | estimated floor at 273 GB/s |
|---|---|---|---|
| Checkpoint's FP8-scaled layers (shared experts, dense FFN, ...) on FlashInfer CUTLASS, ~103 GEMMs | **10.3** | 20% | ~1.9 ms for ~0.5 GB per node (estimate) |
| Output head (262,144 × 3,072, BF16, half per node), 2 draft passes as cuBLAS GEMV | **9.6** | 19% | 2 × 2.95 ms |
| Output head, verify pass (CUTLASS sm80 GEMM) | 3.6 | 7% | 2.95 ms |
| BF16 GEMMs over 80 µs (mostly the GDP linear-attention projections), ~33 | 8.5 | 17% | near the floor (~8 ms for ~2.2 GB of BF16 per node) |
| MoE experts, MXFP4 on Humming, plus routing | 8.2 | 16% | not estimated |
| NCCL all-reduce / all-gather, ~118 per step at ~30 µs | 3.6 | 7% | |
| Other BF16 GEMMs, cuBLAS, norms, elementwise, GDP recurrence, sparse MQA | 7.5 | 15% | |
| **Total** | **51.3** | | the sweep measured 50.1 ms per step at 2 drafts |

What this says about decode speed (the floors are byte counts ÷ GB10's 273 GB/s, not measurements):
- **The cross-node all-reduce is not the bottleneck**: 3.6 ms, 7% of the step. NCCL tuning can win at most ~3 ms, so it drops to
  the bottom of the list. The fused all-reduce that only works within one machine would save part of that 3.6 ms, not more.
- **The biggest waste is the FP8 trunk kernel**: ~10 ms for weights that should stream in ~2 ms. The recipe's `VARIANT=S2` moves exactly
  these GEMMs from FlashInfer CUTLASS to b12x. It keeps the same weights (the recipe measured KL at the noise floor: 0.0047 vs 0.0047), and it
  measured +12% on one Spark. Next step.
- **The output head is a quarter of the step** (13.2 ms): it's read three times per step, once per pass, in BF16, and the draft passes use a
  GEMV that runs at ~64% of the bandwidth floor. Each extra draft costs ~7.5 ms (sweep above), and about 4.6 ms of that is this one
  matrix. Two levers that keep the weights: a faster kernel for the M=1 draft GEMV (up to ~3 ms per step), or drafting over a
  reduced vocabulary (the full model still verifies every token, so outputs are unchanged; it needs a patch to the fork, and acceptance would have to be
  re-measured). Quantizing the head (the recipe's variant B) is out under the no-re-quant rule.
- **The BF16 GDP projections are already at the floor**: only quantizing them (recipe variant A) would help, and that's out under the same rule.

Files: `results/nemochonk/nemochonk-tp2-stock-mtp2-profile-2026-12-19.json` (both ranks, grouped) and
`results/nemochonk/nemochonk-tp2-stock-mtp2-profile-rank0-2026-12-19.txt` (the profiler's kernel table).

### `VARIANT=S2`: same weights, faster FP8 kernel (2026-12-19)

The recipe's S2 runs the checkpoint as shipped but sends its FP8-scaled layers to b12x instead of FlashInfer CUTLASS (the recipe
measured KL against stock at the noise floor, 0.0047 vs 0.0047). It is not a re-quantization. Same bench as the draft sweep, 2 drafts:

| Variant | tok/s T=0 | tok/s T=0.6 | accepted length | ms per step | FP8 trunk GEMMs in the profile | KV pool |
|---|---|---|---|---|---|---|
| stock | 39.8 | 38.7 | 1.99 / 1.94 | 50.1 | 10.3 ms per step (FlashInfer CUTLASS) | 9.56M |
| **S2** | **44.8** | **44.1** | 1.98 / 1.95 | **44.1** | **4.1 ms** (b12x) | 9.53M |

**+13–14% decode, and every cell is faster** (1K and 128K, all three tasks). The profile accounts for it: the FP8 GEMMs drop by
6.2 ms per step and nothing else moves (kernel total 44.9 ms per step against 44.1 measured). Against the 2026-12-18 setup (stock,
3 drafts: 37.6 tok/s at T=0.6, effort `high`), S2 with 2 drafts is +17%.

**Quality on S2 (2026-12-19, `STEPS="1 2 3"` of `run_suite.sh`, labels `NC-high-S2` / `NC-low-S2`): no difference.** Same
settings as the stock suite. Paired against stock (problems only S2 solved / problems only stock solved):

| Test | S2 | stock | paired |
|---|---|---|---|
| LiveCodeBench (80), `high` | 73.8 | 73.8 | 3 / 3, p=1.0 |
| HumanEval+ (164), `high` | 94.5 | 94.5 | 2 / 2, p=1.0 |
| HumanEval+ (164), `low` | 93.3 | 93.9 | 2 / 3, p=1.0 |
| MBPP+ (378), `low` | 79.1 | 78.3 | 11 / 8, p=0.65 |
| Long context (144), `low` | 99.3 | 99.3 | the same single miss |

**`nemochonk/up.sh` defaults to `VARIANT=S2` since 2026-12-19** (`VARIANT=stock` goes back). AtCoder, time to solve and GSM8K were not
rerun on S2.

Files: `results/nemochonk/nemochonk-tp2-S2-mtp2-sweep-2026-12-19.json`, `results/nemochonk/nemochonk-tp2-S2-mtp2-profile-2026-12-19.json`.

### Pruned-vocabulary draft head (2026-12-19)

The profile put ~4.6 ms of every draft pass in the BF16 output head: all 262,144 rows read for one argmax. The drafts only *propose*
tokens; the full model verifies each with its own untouched head. So the draft can score a short list of likely tokens instead of all of them.
The output distribution stays exactly the target's (standard speculative decoding with greedy drafts, the recipe's setting); a token
missing from the list just can't be drafted at that position.

- **The list** (`nemochonk/draft_vocab.py`): the model's own generations first (72 prompts at effort `high`, card sampling: AtCoder
  statements, GSM8K, code edits over Python stdlib snippets, agent-style tasks; 285K tokens; even prompts train, odd prompts test),
  then fill-up by frequency in 80 MB of code and prose (vLLM source and docs, Python stdlib, LiveCodeBench-80 statements), plus every
  control and byte token. Share of held-out generated tokens the list contains:

  | Tokens kept | 16K | 24K | **32K** | 48K | 64K |
  |---|---|---|---|---|---|
  | generations + generic fill | 95.9% | 98.1% | **99.0%** | 99.5% | 99.6% |
  | generations only (fill by id order) | 92.7% | | 94.8% | | 96.8% |
  | first N ids (no data) | 76.3% | 81.6% | 84.7% | 89.6% | 92.4% |

  The vocabulary rows are split between the nodes by id, and only ~9.9K of the upper half (the worker's) ever appear in this
  English/code text, so the 32K list leaves 25,758 rows on the head and 7,010 on the worker. A per-node balanced list was tried and
  loses coverage (97.9% at 32K): the upper half has nothing more to give.
- **The patch** (`nemochonk/patch_draft_vocab.py`, applied by `DRAFT_VOCAB=<list> nemochonk/up.sh`): one new module and one hook line
  in the fork's speculator. After the drafter loads, its `compute_logits` is replaced on that module instance: each rank multiplies
  by a contiguous copy of its kept rows, writes them into a -inf logits shard, and runs the normal TP gather. It's CUDA-graph safe,
  costs ~160 MB per node, and is a no-op without the variable. A CPU unit test checked that the argmax equals the full head's argmax masked to the list,
  on both shards. The recipe's own patches to the fork are untouched (`--revert` removes only ours).

Speed (same bench as above, `VARIANT=S2`, API key locked):

| Draft head | drafts | tok/s T=0 | tok/s T=0.6 | accepted length | ms per step |
|---|---|---|---|---|---|
| full (262,144) | 2 | 44.8 | 44.1 | 1.98 / 1.95 | 44.1 |
| **pruned, 32K** | **2** | **54.0** | **52.8** | 1.99 / 1.95 | **36.8** |
| pruned, 32K | 3 | 52.7 | 51.8 | 2.12 / 2.07 | 40.3 |

**+20% decode with acceptance unchanged**: the step loses 7.3 ms, which is the two draft head passes minus the small list.
Against the 2026-12-18 setup (stock, 3 drafts, full head: 37.6 tok/s at T=0.6) it is +40%. 2 drafts stay best.

**Output check.** Greedy (T=0) outputs on 24 held-out prompts can't show bit-identity here: two runs of the *same* unpatched server
agree on only 4 of 24 (first divergence at a median of ~270 characters), stock 3 drafts vs 2 also 4 of 24, and the pruned head
vs full 3 of 24 (~300). Different drafts change which tokens share the verify batch, and with it MoE routing and kernel
tiling, so near-tied argmaxes flip. That noise is the same size with and without the patch. Quality is therefore checked like
S2's, with the partial suite:

Quality (2026-12-19, `nemochonk/run_suite.sh` steps 1–3, labels `NC-high-dv32k` / `NC-low-dv32k`, same settings as the S2 rerun).
Pairs are problems only the pruned head solved / only the full head solved, two-sided sign test:

| Test | **pruned 32K** | S2, full head | stock, full head | pruned vs S2 | pruned vs stock |
|---|---|---|---|---|---|
| LiveCodeBench 80, `high` | **72.5** | 73.8 | 73.8 | 1 / 2, p=1.0 | 2 / 3, p=1.0 |
| HumanEval+, `high` | **95.1** | 94.5 | 94.5 | 1 / 0, p=1.0 | 2 / 1, p=1.0 |
| HumanEval+, `low` | **92.7** | 93.3 | 93.9 | 3 / 4, p=1.0 | 2 / 4, p=0.69 |
| MBPP+, `low` | **78.6** | 79.1 | 78.3 | 10 / 12, p=0.83 | 15 / 14, p=1.0 |
| Long context 64K/128K, `low` | **98.6** (142/144) | 99.3 | 99.3 | 0 / 1, p=1.0 | 0 / 1, p=1.0 |

**No measurable quality change**: every difference is a problem or two each way, the size of the run-to-run noise above.
That is what the mechanism predicts (the target still verifies every token against its full head), so
**`nemochonk/up.sh` uses the 32K list by default since 2026-12-19** (`DRAFT_VOCAB=` serves the full head).

Files: `results/nemochonk/draft-vocab-32k.json` (the list), `draft-vocab-coverage-2026-12-19.json`,
`draft-vocab-tp2-coverage-2026-12-19.json`, `draft-vocab-corpus-2026-12-19.jsonl` (the generations),
`nemochonk-tp2-S2-mtp{2,3}-dv32k-sweep-2026-12-19.json`, `nemochonk-greedy-identity-2026-12-19.json`,
`results/quality/NC-{high,low}-dv32k/`. The same change as an upstream option (`draft_vocab_file` in the speculative config) is
open as [mistral/Mistral5-NemoChonk-Preview#33](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/33) (2026-12-19, submitted by the user; body: `nemochonk/upstream-draft-vocab-PR.md`).

### Prefill and aggregate throughput, S2 + pruned head (2026-12-19)

Measured on the default setup of 2026-12-19 (S2, 2 drafts, pruned 32K draft head), API key on, `num_requests_running` 0 before
and after each run.

Cold prefill (`scripts/prefix_probe.py --steps cold,warm`, same prompts as on 2026-12-18, fresh seeds 31–34):

| Prompt | 2026-12-19, S2 + pruned | 2026-12-18, stock |
|---|---|---|
| 28,275 tokens, cold | 7.07 / 7.06 s = **~4,000 tok/s** | 7.61 s = 3,716 tok/s |
| 56,590 tokens, cold | 14.54 / 14.56 s = **~3,890 tok/s** | 15.50 s = 3,651 tok/s |
| same prompt again (warm) | 0.41 s (32K), 0.49 s (64K); 115 / 270 tokens recomputed | 0.51–0.54 s |

+7% cold prefill. The pruned head plays no part in prefill, so this is S2's faster FP8 GEMMs.

Concurrency (the MiMo recipe's `bench/mimobench.py`, as for every model in COMPARISON.md: 9 short prompts, 150–200 tokens out,
T=0, run on the head; Mistral can't switch reasoning off, so requests send `reasoning_effort: low` instead of thinking off, and
reasoning tokens count as output):

| Streams | aggregate tok/s | per stream | mean TTFT | Qwen FP4-Local live (K=2), aggregate / per stream |
|---|---|---|---|---|
| 1 | 50.3 | 55.7 | 0.37 s | 57.6 / 63.9 |
| 2 | 87.1 | 50.4 | 0.56 s | 87.9 / 51.2 |
| 3 | 114.3 | 46.4 | 0.78 s | 115.6 / 45.4 |
| 4 | 136.0 | 42.5 | 0.98 s | 141.2 / 41.4 |
| 5 | 152.3 | 38.5 | 1.15 s | 158.0 / 36.8 |
| 6 | **170.1** | 36.8 | 1.33 s | **187.5** / 36.6 |

From 2 streams on Mistral is within 1–9% of Qwen FP4-Local's aggregate; Qwen's single-stream lead is the decode gap. The same
script's own prefill check reads 4,036 / 4,047 tok/s at 18,866 / 37,693 tokens (its filler is sized for MiMo's tokenizer).

Files: `results/nemochonk/nemochonk-tp2-S2-dv32k-prefix-32000-seed{31,32}-2026-12-19.json` and `-64000-seed{33,34}-`,
`results/nemochonk/bench-nemochonk-tp2-S2-dv32k.{json,md}`. The Qwen column is DEEPSEEK.md's FP4-Local live run.

### Retrieval and prefill at 128K–768K (2026-12-19)

The suite's long-context test (24 planted look-alike functions in Python stdlib code; three questions each: direct lookup, two-hop,
reverse lookup) stops at 128K. Same builder, longer prompts (`quality/run_deep.sh` with `LONGCTX_LENGTHS="128000 256000 512000 768000
960000" LONGCTX_PER=8 LONGCTX_CONC=1`), effort `low`, greedy, 32K token budget, S2 + pruned head, one request at a time, label
`NC-low-1m-dv32k`. Stopped by the user after 768K samples 0–1 to free the cluster: 960K not run, 768K is two samples.

| Target length | prompt tokens | fully correct | questions right | answer never written (32K cap) | cold prefill |
|---|---|---|---|---|---|
| 128K | 116–133K | 8/8 | 24/24 | 0 | (cache hits: the suite had just sent these prompts) |
| 256K | 237–313K | **8/8** | **24/24** | 0 | ~3,080 tok/s (~80 s) |
| 384K (run separately 2026-12-19, `NC-low-384k-dv32k`) | 363–382K | **7/8** | **23/24** (one two-hop miss) | 0 | ~2,630 tok/s (~2.3 min) |
| 512K | 478–520K | **3/8** | 13/24 | **3** | ~2,290 tok/s (~3.6 min) |
| 768K | 737–742K | 2/2 | 6/6 | 0 | ~1,740 tok/s (~7 min) |

- **Clean to 256K, unreliable by 512K.** At 512K three answers never arrived: two spent the whole 32K budget reasoning with no
  output, one began a correct-looking answer and then copied source code back out until the cap. Two more answered the direct and
  reverse lookups but missed the two-hop. The two 768K samples were both right, so above 256K failures look intermittent rather than
  a steady slide; 2–8 samples can't tell those apart. 257K–477K is untested.
- **Prefill slows with length** (measured before the 4-head indexer patch, which takes 500K from ~2,250 to ~2,670 tok/s; prefill = wall time minus answer tokens at ~50 tok/s): ~4,000 tok/s at 28K, ~3,080 at 250K, ~2,290 at
  500K, ~1,740 at 740K, so doubling 250K to 500K costs ~2.7× the time. Extrapolated, not measured: a cold 1M prompt takes ~10–11 min.
  Qwen config C stayed flat to 182K (3,640 tok/s, QWEN.md). Cause (profiled 2026-12-19, "Where long-prompt prefill time goes"): the sparse-attention indexer scores every
  earlier position for every new token and takes a top-2048 over them, which is all-against-all during prefill.
  Decode is unaffected (it reads only the top-2048).
- **pi's window (`contextWindow` in `pi/models.json.example`):** 262144 from 2026-12-19 (compacts above ~222K, the highest length
  measured clean at the time), raised to **393216 (384K) the same evening** (user's call) after the 384K run came back 7/8 with no
  runaway answers. pi compacts above ~353K. A cold miss near the top costs ~2.3 min of prefill, against ~80 s at 256K. The server
  still accepts 1M.

Files: `results/quality/NC-low-1m-dv32k/` (`longctx.jsonl` has `prompt_tokens`, `completion_tokens` and `e2e_s` per request).

### Time to solve on the 2026-12-19 setup

Same subsets and settings as the 2026-12-18 run in [Quality](#quality) (every 4th HumanEval+ and every 8th LiveCodeBench problem,
one at a time, effort `high`, card sampling, 32K budget), on S2 + 2 drafts + pruned draft head. Label `TTS32-nc-high-dv32k`.

| | 2026-12-18 (stock, 3 drafts, full head) | **2026-12-19 (S2, 2 drafts, pruned head)** |
|---|---|---|
| HE+ solved / 41 | 39 | 39 |
| HE+ seconds per problem | 32.0 (1,309 tokens mean) | **28.2** (1,618 tokens mean) |
| LCB solved / 10 | 5 | **7** (2 more, none lost; p=0.5) |
| LCB seconds per problem | 591 | **377** (−36%) |
| LCB mean tokens / at the 32K cap | 22,218 / 4 | 20,471 / 2 |
| Tokens per second of wall time (LCB) | 37.6 | **54.4** (+45%) |

The per-token speed-up carries straight into time to solve: a hard problem now takes ~6.3 min instead of ~9.9. The HE+ gain looks
smaller only because this run happened to write 24% more tokens (sampling at temperature 1.0); per token it is +40%. The two extra LCB
solves are within the noise of one sampled run. Against Qwen FP4-Local `medium` (14.3 s per HE+ problem, 564 s and 1/10 per LCB
problem, COMPARISON.md): Mistral now solves the hard problems in about two thirds of Qwen's time and still takes ~2× on easy ones.

Files: `results/quality/TTS32-nc-high-dv32k/`, `results/quality/NC-low-384k-dv32k/`.

### Where long-prompt prefill time goes (profile, 2026-12-19)

Why prefill slows past ~64K (previous section). One cold 249,245-token prefill (`longctx/256000/1`) under vLLM's torch profiler
(`PROFILE=1 PROF_WARMUP=0 PROF_ACTIVE=40 nemochonk/up.sh`, S2 + 2 drafts + pruned head, nothing else running): 90.7 s end to end
with the profiler, 81.2 s of kernel time on rank 0, in 33 steps of 7,744 tokens.

| Kernel time per step | first step (context 7.7K) | step 15 (124K) | step 30 (240K) | whole prefill |
|---|---|---|---|---|
| Indexer scoring, `deep_gemm::sm120_fp8_mqa_logits<32,…>` | 12 ms | 369 ms | **722 ms** | **13.3 s** |
| Indexer top-2048, `topKPerRowPrefill` | 7 ms | 253 ms | **495 ms** | **8.3 s** |
| NCCL all-reduce (`RING_LL`) | 397 ms | 363 ms | 353 ms | 11.4 s |
| Everything else (MoE, GDP, GEMMs, norms, sparse attention itself) | ~1.5 s | ~1.5 s | ~1.5 s | ~48 s |
| **Step total** | **1.93 s** (4,011 tok/s) | 2.49 s | **3.06 s** (2,528 tok/s) | 81.2 s |

- **The whole slowdown is the indexer** (the part of DSA-style sparse attention that picks the top 2,048 earlier positions for
  each token): its scoring and top-k grow with context, and everything else stays flat. At 250K they are 21.6 s, 27% of
  the prefill. Extrapolated (not measured): ~42% at 500K, ~59% at 1M.
- **Scoring does 8× the needed math.** Mistral 5's indexer has 4 heads, but DeepGEMM's MQA-logits kernel only takes 32 or 64
  (`csrc/apis/attention.hpp`), so the fork pads 4 to 32 (`_padded_indexer_num_heads` in
  `models/mistral/mistral_large5/nvidia/indexer.py`). The other 28 heads are computed and multiplied by zero weights. Both ranks run the full indexer (it isn't split by TP).
- **Top-k reads a full FP32 score table.** The fork's fused scoring + top-k kernel (`fused_mqa_topk_prefill`, which never writes
  the table) requires 32 real heads *and* SM100, so GB10 takes the unfused path. At 250K that table is ~1.1 TB written and read
  again across the 9 indexer layers, which is about the 8.3 s of top-k at GB10's 273 GB/s.
- **Estimated headroom** (arithmetic on this profile, not measured): a 4-head scoring path at the same efficiency would save ~11.6 s
  at 250K, ~47 s at 500K and ~186 s at 1M. A fused path for SM120 would save most of the top-k on top (~8 / ~33 / ~133 s).
  Together: a cold 500K prompt from ~3.5 min to ~2 min, 1M from ~10 min to ~4.5 min. The scoring half was then done here
  (next section: measured −16% at 500K); the fused top-k is not done (see "What we didn't do" there).
- **The all-reduce isn't link-bound.** NCCL picks its low-latency `LL` protocol even for these ~48 MB messages (~3.1 ms each).
  Forcing `NCCL_PROTO=Simple` (new pass-through knob in `nemochonk/lib.sh`) changed nothing: cold prefill 7.13 / 7.04 s at 28K and
  14.41 s at 57K (one outlier at 16.91 s), vs 7.07 / 7.06 and 14.54 / 14.56 with the default; decode at 1K, T=0 50.5 / 49.3 / 58.0
  vs 52.2 / 57.5 / 57.4 tok/s (noise). Most of that time is one rank waiting for the other. The default stays.

Files: `results/nemochonk/nemochonk-tp2-S2-dv32k-prefill256k-profile-2026-12-19.json` (per step),
`results/nemochonk/nemochonk-tp2-S2-dv32k-prefill256k-profile-rank0-2026-12-19.txt` (kernel table),
`results/nemochonk/nemochonk-tp2-S2-dv32k-nccl-simple-2026-12-19.json`.

### Indexer scoring over the 4 real heads (2026-12-19)

`nemochonk/patch_indexer_heads.py` (applied by `up.sh`, **on by default since 2026-12-19**; `INDEXER_HEADS=` turns it off) is a
runtime patch in the same style as the draft-head one: one new module and one marked hook line in
`model_executor/layers/sparse_attn_indexer.py`, `--revert` removes only those, and it does nothing without `NEMO_INDEXER_HEADS`.
It replaces the prefill call to DeepGEMM's `fp8_fp4_mqa_logits` with a Triton kernel that computes the same thing over the
first 4 heads only: score(i, j) = Σ_h w[i,h] · ReLU(q[i,h]·k[j] · k_scale[j]), written to the same compressed table. Any call it
doesn't recognise (MX scales on SM100, FP4, other head sizes) and decode's paged path still go to DeepGEMM.

Checks:
- **Unit test against DeepGEMM and a PyTorch reference** (512 rows × 4,096 keys; causal, packed-requests and offset layouts; FP32
  and BF16 output): relative difference ≤ 1.9e-15 (FP32) and ≤ 1.3e-10 (BF16), against DeepGEMM's own test bound of 1e-3.
- **Live on a real 249K prompt** (`INDEXER_CHECK=60`: both kernels on the first 60 calls with ≥ 16K keys, per rank): worst
  relative difference 9.3e-15, and the 28 dropped heads' weights were exactly 0 on every call.
- **Retrieval at 64K/128K** (`NC-low-idx4`): 142/144, same as without the patch (one question changed each way).
- **Decode at 1K, T=0**: 54.4 / 51.1 / 62.4 tok/s vs 52.2 / 57.5 / 57.4 (noise; the patch only touches prefill).

Kernel, one indexer call at 250K context (536 rows × 250K keys): DeepGEMM over 32 heads 6.79 ms, Triton over 4 heads 3.27 ms
after a tile sweep (32 × 128 tiles, 4 warps). Not 8× faster, because writing the FP32 score table takes 1.96 ms at
GB10's 273 GB/s whatever computes it.

Cold prefill, same prompts, one request at a time after a warm-up request:

| Prompt | DeepGEMM (32 padded heads) | **Triton (4 heads)** | change |
|---|---|---|---|
| 28,275 tokens | 7.07 / 7.06 / 7.18 s | 7.16 / 7.11 s | none |
| 56,590 tokens | 14.54 / 14.56 s | 14.48 / 14.37 s | none |
| 249,248 tokens | 82.7 s (3,014 tok/s) | **75.3 s** (3,312 tok/s) | **−9%** |
| 499,647 tokens | 222.1 s (2,250 tok/s) | **187.1 s** (2,671 tok/s) | **−16%** |

One run per cell. The gain grows with length because the indexer's share does. Extrapolated (not measured): ~−20–25% at 1M.

**What we didn't do** (2026-12-19):
- **Fused scoring + top-k for SM120.** The bigger remaining cost: at 250K the FP32 score table (~1.1 TB across the indexer
  layers) is still written and read back, ~8 s of top-k plus the table write inside the 3.27 ms above. A kernel that keeps a running
  top-2048 per row and never writes the table (what the fork's SM100-only `fused_mqa_topk_prefill` does) would remove most of it.
  That's several days of CUDA work with an uncertain win, so it stays in the issue draft for Mistral.
- **BF16 scores or the fork's `deep_select` top-k.** They would halve the table traffic, but BF16 can reorder near-tied scores
  and so change which positions get attended. That's a quality-affecting change that would need the suite. Not tried.
- **Splitting the indexer across the two GPUs.** Both ranks compute the whole indexer, so TP=2 doesn't speed it up. Splitting
  it means gathering a huge score table over the link, so it's probably not worth it. Not tried.
- **Decode's indexer** (`fp8_fp4_paged_mqa_logits`) still pads to 32 heads. In decode it's a small share of the step. Not measured.
- **Not upstream yet.** The clean fix belongs in the fork's `indexer.py` (skip the padding when a small-head path exists) and is
  more than our runtime wrapper. Reported with these numbers as [mistral/Mistral5-NemoChonk-Preview#35](https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/35) (2026-12-19; body in `nemochonk/upstream-indexer-issue.md`).

Files: `results/nemochonk/nemochonk-tp2-indexer-heads-2026-12-19.json`, `results/quality/NC-low-idx4/`.

## Quality

Measured 2026-12-18/19 (`nemochonk/run_suite.sh` from the worker, labels `NC-*`). Sampling as on the card (temperature 1.0, top_p 1.0,
`min_p` 0.005), 32K token budget, concurrency 8 (1 for time to solve). Data, seeds and sandbox are the same as for every other model here.
The server ran with the API key: on 2026-12-18 a LAN client's 427 requests (421 model listings, 6 chats) all got 401.
Mistral can't switch reasoning off, so the rows other models ran with thinking off ran here at effort `low`.
Result folders: `results/quality/{NC-high,NC-low,NC-atc-high,TTS32-nc-high}`.

| Test | Mistral 5 Nano | Qwen FP4-Local | best other model on the cluster |
|---|---|---|---|
| **LiveCodeBench (80)**, `high` | **73.8** (14 at the 32K cap) | 51.2 `medium` / 48.8 `xhigh` (32K) | DeepSeek 76.2 / 78.8 (T=0.6 / 1.0) |
| **post-cutoff AtCoder (147)**, `high`, sample tests | **69.4** (42 at the cap) | 53.7 / 53.1 | DeepSeek 70.1, Flint NVFP4 68.7 |
| HumanEval+ (164), `high` / `low` | 94.5 / 93.9 (base 98.2 / 97.6) | 95.7 `medium`, 94.5 off | |
| MBPP+ (378), `low` | 78.3 (base 96.3) | 79.9 off | Flint NVFP4 80.7 |
| GSM8K (1319), `low` | 96.8 | 96.4 off (1,024 tokens) | |
| Long context 64K/128K (144), `low` | **99.3** (143/144; mean prompt 96,290 tokens) | 97.2 off | |

Paired on the same problems (problems only Mistral solved / problems only the other model solved, two-sided sign test):

| | LCB 80 | AtCoder 147 |
|---|---|---|
| vs Qwen FP4-Local `medium` | 18 / 0, **p<0.0001** | 24 / 1, **p<0.0001** |
| vs Qwen FP4-Local `xhigh` | 20 / 0, **p<0.0001** | 26 / 2, **p<0.0001** |
| vs MiMo, thinking on, T=1.0 | 12 / 0, p=0.0005 | not run |
| vs GLM FP4-Local `high`, T=1.0 | 14 / 2, p=0.004 | not run |
| vs Flint NVFP4 | 11 / 3, p=0.057 | 11 / 10, p=1.0 |
| vs DeepSeek, T=0.6 / T=1.0 | 4 / 6, p=0.75 / 0 / 4, p=0.13 | 5 / 6, p=1.0 |

Time to solve at 32K, concurrency 1 (`TTS32-nc-high`, effort `high`, card sampling; the other rows are T=0.6, from COMPARISON.md):

| Model | HE+ solved / 41 | s per problem | LCB solved / 10 | s per problem | at the cap / 10 | mean tokens (LCB) |
|---|---|---|---|---|---|---|
| **Mistral 5 Nano** `high` | **39** | 32.0 | **5** | 591 | 4 | 22,218 |
| Qwen FP4-Local `medium` | 36 | 14.3 | 1 | 564 | 9 | 30,471 |
| GLM FP4-Local `high` | 37 | 9.0 | 3 | 628 | 6 | 21,925 |
| MiMo, thinking on | 37 | 22.1 | 1 | 717 | 8 | 27,173 |
| DeepSeek `high` | 39 | 18.7 | 6 | 287 | — | 22,806 |

What it means:
- **On hard problems it ties DeepSeek and Flint and beats everything else.** On the post-cutoff AtCoder set, which is newer than every
  model here, it is 16 points above Qwen FP4-Local. That gap can't come from memorised problems.
- **On easy code, math and long context it ties Qwen.** It leads on long context (99.3 vs 97.2, not tested for significance).
- **The cost is time.** At about 37 tok/s with reasoning that can't be switched off, an easy HumanEval+ problem takes 32 s against
  14 s for Qwen `medium` and 19 s for DeepSeek. On hard problems it spends about the same time as Qwen but solves 5 of 10 instead of 1.
  Retimed 2026-12-19 on S2 + pruned head: 28.2 s per HE+ problem, 377 s and 7/10 per LCB problem ("Time to solve on the 2026-12-19 setup").
- **The 32K cap still binds:** 14/80 LCB and 42/147 AtCoder answers stopped at it, so a larger budget may add more.
- One run per cell, at the card's temperature 1.0. Temperature 0.6 and effort `max` were not tried.

## Not measured / caveats

- One run per speed cell (median of 3 inside); TP vs EP decode differs by ~2%, near the noise.
- `VARIANT=S2` decode measured on two nodes 2026-12-19 (above). MTP draft lengths: swept 2026-12-19 (above);
  concurrency / aggregate throughput measured 2026-12-19 (above). GMU other than the recipe's 0.75 (it leaves ~19–20 GiB of the node outside vLLM), vision,
  and a real 1M-token request at TP=2: not run yet (the 2026-12-19 retrieval sweep reached 742K tokens; 960K was stopped). The recipe passed a 1,048,085-token needle on one Spark.
- The fork is a reference implementation ("not max brrrr") and the GB10 route is a two-day-old community patch.
