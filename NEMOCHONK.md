# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on the dual DGX Spark

**Question (2026-12-18):** put [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
("Mistral 5 Nano", revision `734979ee`, uploaded 2026-12-17) through the usual tests at TP=2 across both Sparks, or with expert
parallelism if that works and is faster, at its full 1M context. How much KV does that leave? No re-quantization (user's call):
the checkpoint's own weights only.

**Status 2026-12-18:** serving at TP=2 (`VARIANT=stock`, MTP 3, 1,048,576 context) with the benchmark API key while the quality
suite runs on the worker. Not the live model for pi; current state lives in AGENTS.md Purpose.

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

## Quality

Running (2026-12-18, `nemochonk/run_suite.sh`, labels `NC-*`): HumanEval+ and LiveCodeBench-80 at effort `high`; HumanEval+,
MBPP+, GSM8K and long context at effort `low`; post-cutoff AtCoder 147 at `high`; time to solve at C=1. Card sampling
(1.0 / 1.0 / `min_p` 0.005), 32K budget, concurrency 8, same data and sandbox as every model here. Results go here when done.

## Not measured / caveats

- One run per speed cell (median of 3 inside); TP vs EP decode differs by ~2%, near the noise.
- `VARIANT=S2` not measured on two nodes (recipe, one Spark, MTP 3: 32.7 vs 29.3 tok/s, +12%, same weights). MTP draft lengths other than 3,
  GMU other than the recipe's 0.75 (it leaves ~19–20 GiB of the node outside vLLM), concurrency / aggregate throughput, vision,
  and a real 1M-token request at TP=2: not run yet. The recipe passed a 1,048,085-token needle on one Spark.
- The fork is a reference implementation ("not max brrrr") and the GB10 route is a two-day-old community patch.
