# Every model and every reasoning setting we ran, side by side

All on this cluster: 2× DGX Spark, TP=2, same harness, data and sandbox. This page only collects numbers; each one comes from the
model's own doc, which has the method, the result file and the caveats: [FP8DENSE.md](FP8DENSE.md) / [QWEN.md](QWEN.md) (Qwen
A/B/C), [FP4LOCAL.md](FP4LOCAL.md) (Qwen FP4-Local), [MIMO.md](MIMO.md) / [QWEN_VS_MIMO.md](QWEN_VS_MIMO.md), [GLM.md](GLM.md)
(E192/E224), [GLMFP4.md](GLMFP4.md) (GLM FP4-Local), [DEEPSEEK.md](DEEPSEEK.md), [FLINT.md](FLINT.md). Collected 2026-10-18; temperature and timing rows added 2026-10-23 (MiMo) and 2026-10-24 (GLM FP4-Local). **"—" = not measured.** One run per cell unless noted;
the noise floor (Qwen A run twice) is 2–3 problems each way on HumanEval+/MBPP+.

> [!NOTE]
> **The server's default temperature is 1.0; every Qwen thinking score here is at 0.6, and pi sends 0.6 (since 2026-10-19).**
> A request that sends no `temperature` gets the checkpoint's `generation_config.json`: **1.0 / top_p 0.95 / top_k 20**. Every Qwen
> thinking-on score in this repo was measured at **0.6** / 0.95 / 20 (thinking off: greedy). Until 2026-10-19 pi sent no temperature,
> so it ran at 1.0. Measured at the server default on 2026-10-19 (FP4-Local, `medium`, 1.0):
> HumanEval+ is unchanged (95.1 vs 95.7), but **LiveCodeBench drops to 37.5% from 43.8%**. All 6 lost problems are hard ones
> (hard: 4/46 vs 9/46) and 49 vs 43 of 80 hit the 16K cap. Paired: vs `medium` at 0.6, 6 lost / 1 gained, p=0.125; vs `xhigh` at 0.6
> p=0.016, vs `low` at 0.6 p=0.021. One run each. **The repo's 0.6 scores are what pi gets now; 1.0 is what any client gets that
> sends nothing.** Client-side fix (2026-10-19): pi sends 0.6 via `"samplingParams": {"temperature": 0.6}` on the model
> ([pi/models.json.example](pi/models.json.example)). A top-level `"temperature"` key on the model is **silently ignored** by pi.
> The server default is still 1.0 for any other client (server fix, not applied: `--override-generation-config '{"temperature":0.6}'`).
> Details: [FP4LOCAL.md](FP4LOCAL.md) "Sampling temperature".

## The reasoning controls, per model

| Model | Control | Levels | Default when the request sends nothing | What pi sends |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (A/B/C, FP4-Local) | `enable_thinking` + `reasoning_effort` (thinking on only) | off; `low`, `medium`, `xhigh` (`high` = HTTP 400) | thinking on, **`xhigh`** | `medium`, temperature 0.6 (`samplingParams`, since 2026-10-19) |
| MiMo-V2.6-Flash-RL | `enable_thinking` only (no effort control in the template or model card) | off; on | template: on. **Our server: off** (recipe default, tool-call-storm mitigation) | — (not on the head, 2026-10-25) |
| GLM-5.3-Flash (E192, E224, FP4-Local) | `reasoning_effort` only (always thinks) | `low` (≈ no reasoning on easy prompts, long on hard ones), `high`, anything else = `max` | **`max`** | `medium`, which GLM treats as `max` (inferred, see GLMFP4.md) |

Before 2026-10-18 no Qwen run sent `reasoning_effort`, so every older Qwen "thinking on" number is at `xhigh`.

## Quality

Thinking off: greedy unless the row states a temperature, `max_tokens` 1536 (GSM8K 1024; GLM 4096). Thinking on: seeded, 16K budget; sampling Qwen 0.6 / 0.95 / 20,
MiMo and GLM 1.0 / 0.95. HumanEval+ and MBPP+ are "plus" (base + extra tests). LiveCodeBench: 80 stdin problems; about half of
every model's runs hit the 16K cap, so it measures "solves it within 16K tokens". At 32K the order changes (MiMo first): see "Thinking budget 32K instead of 16K" below.

| Model | Setting | HumanEval+ (164) | MBPP+ (378) | GSM8K (1319) | **LiveCodeBench** (80) | Long context 64K/128K (144) |
|---|---|---|---|---|---|---|
| Qwen A (nvidia NVFP4) | thinking off | 95.1 | 79.9 | 96.5 | — | — |
| Qwen B (RadixArk BF16-dense) | thinking off | 93.9 | 79.4 | 96.4 | — | 96.5% |
| | thinking on, `xhigh` | 92.7 | — | — | 43.8 | |
| Qwen C (FP8-dense) | thinking off | 93.3 | 79.9 | 96.4 | — | 95.1% |
| | thinking on, `xhigh` | 92.7 | — | — | 41.2 | |
| **Qwen FP4-Local** (live) | thinking off | 94.5 | 79.9 | 96.4 | — | 97.2% |
| | thinking on, `low` | 94.5 | — | — | 47.5 | |
| | thinking on, `medium`, T=0.6 | **95.7** | — | — | 43.8 | |
| | thinking on, `medium`, **T=1.0 (server default)** | 95.1 | — | — | **37.5** | |
| | thinking on, `xhigh` | 92.7 | — | — | 46.2 | |
| MiMo | thinking off (server rep-pen 1.05) | 88.4 | 74.3 | 96.4 | — | 90.3% |
| | thinking off, T=0.6 (2026-10-23) | 84.8 | **75.4** | — | — | |
| | thinking off, **T=1.0 (server default)** | 86.0 | 70.6 | — | — | |
| | thinking on | 89.0 | — | — | 46.2 | |
| | thinking on, T=0.6 (2026-10-23) | 92.1 | — | — | 48.8 | |
| | thinking on, T=1.0 rerun (2026-10-23) | 92.1 | — | — | 45.0 | |
| GLM E192 | `low` | 92.1 | 79.9 | 96.3 | — | 97.9% |
| | `high` | 92.7 | — | — | 47.5 | |
| GLM E224 | `low` | 92.1 | **82.0** | — | — | **100%** |
| **GLM FP4-Local** | `low` | 91.5 | 81.7 | **96.5** | — | 99.3% |
| | `high` | 92.1 | — | — | **55.0** | |
| | `low`, T=0.6 / T=1.0 (2026-10-24) | 92.1 / 91.5 | **83.6** / 83.1 | — | — | |
| | `high`, T=0.6 / T=1.0 rerun (2026-10-24) | 90.2 / 91.5 | — | — | **57.5** / 53.8 | |

Not run anywhere: `max` on the full sets for any GLM; thinking-on MBPP+/GSM8K; GLM E224 thinking on. Long context is thinking off
(GLM: `low`) for everyone.

Significant differences (paired McNemar, p < 0.05): MBPP+ Qwen C over MiMo (p=0.001) and GLM E192/E224 over MiMo; long context GLM
E192 over MiMo (p=0.007) and E224 over Qwen C (p=0.016); **LiveCodeBench GLM FP4-Local `high` over Qwen C (p=0.003) and over Qwen
FP4-Local `medium` (p=0.012)**; MiMo thinking off MBPP+ 0.6 over 1.0 (p=0.011, [MIMO.md](MIMO.md) "Sampling temperature").
GLM FP4-Local showed no temperature effect (every p ≥ 0.45, [GLMFP4.md](GLMFP4.md) "Sampling temperature"). Against Qwen FP4-Local `xhigh` / `low` that LCB gap is p=0.065 / 0.15. Nothing else is
significant, including every Qwen effort level against every other.

Thinking-mode length (mean completion tokens, HumanEval+ / LiveCodeBench): Qwen B 1,942 / 10,990; Qwen C 1,877 / 10,929;
Qwen FP4-Local `xhigh` 1,826 / 10,443, `medium` 1,004 / 10,593, `low` 840 / 10,196; MiMo 833 / — (2026-10-23: 742 / 9,331 at 0.6, 792 / 9,855 at 1.0); GLM E192 `high` 485 / 8,380;
GLM FP4-Local `high` 429 / 7,918.

## Time to solve (one problem at a time, wall clock per request, 16K budget)

Every 4th HumanEval+ problem (41) and every 8th LiveCodeBench problem (10), nothing else on the server. The two FP4-Local
models were timed on 10-18/19, MiMo (DFlash 7) on 2026-10-23 and GLM FP4-Local again on 2026-10-24 (temperature study, GLMFP4.md).

| Model | Setting | HE+ solved / 41 | s per problem | s per solved | mean tokens | LCB solved / 10 | s per problem | mean tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen FP4-Local (K=2) | thinking off (greedy) | 38 | **4.8** | **5.2** | 304 | **3** | **173** | 10,508 |
| | `low` | **39** | 13.4 | 14.1 | 854 | 1 | 291 | 15,340 |
| | `medium`, T=0.6 | 36 | 14.7 | 16.7 | 945 | 1 | 301.5 | 15,726 |
| | `medium`, **T=1.0 (server default)** | 38 | 15.8 | 17.0 | 1,010 | 1 | 332.5 | 15,789 |
| | `xhigh` | 37 | 40.4 | 44.8 | 2,168 | 1 | 292 | 15,313 |
| GLM FP4-Local (K=3) | `high` | 36 | 18.5 | 21.1 | 728 | 2 | 323 | 10,680 |
| | `max` | 35 | 99.3 | 116.4 | 3,875 | 1 | 438 | 15,043 |
| | `low`, T=0.6 (2026-10-24) | 35 | **4.2** | **4.9** | 166 | 1 | 266 | 8,758 |
| | `low`, T=1.0 | 35 | 15.3 | 17.9 | 541 | 2 | 272 | 8,503 |
| | `high`, T=0.6 (2026-10-24) | 38 | 16.2 | 17.5 | 703 | 2 | 344 | 11,788 |
| | `high`, T=1.0 rerun | 37 | 23.7 | 26.3 | 874 | 2 | 378 | 12,618 |
| MiMo (DFlash 7) | thinking off, T=0.6 | 34 | 7.2 | 8.7 | 356 | 1 | 110 | 4,069 |
| | thinking off, **T=1.0 (server default)** | 35 | 9.5 | 11.1 | 411 | 0 | 160 | 4,327 |
| | thinking on, T=0.6 | 37 | 21.8 | 24.1 | 904 | 1 | 414 | 14,199 |
| | thinking on, T=1.0 | 37 | 37.4 | 41.4 | 1,205 | 2 | 467 | 13,134 |

GLM `low` was first timed on 2026-10-24 (the earlier estimate of 3.5–4 s held). Its 1.0 row is slow because of one answer that
reasoned into the 16K cap (502 s); without it both temperatures run ~3 s per problem. GLM `high` at 1.0 differs from 0.6 only in
the tail too (median 5.9 vs 7.0 s). On hard problems `low` still thinks: LCB at `low` costs nearly as much time as at `high`. The Qwen thinking-off row is greedy and the rest sample, so its LCB 3/10 is a hint, not a like-for-like win. With thinking off
Qwen reasons in the visible answer on hard problems (10.5K tokens). n=10 can't separate LCB solve counts. MiMo at 1.0 takes
1.3× (off) / 1.7× (on) as long as at 0.6 for the same HumanEval+ solve count; even at 0.6 it is 1.5× Qwen's thinking-off time
and about Qwen `medium`'s with thinking on, at a lower pass rate.

## Thinking budget 32K instead of 16K (2026-10-24/25)

Every thinking-on LiveCodeBench run above stopped at 16,384 tokens, and 35–54% of every model's answers hit that cap. We reran
LCB and the time-to-solve subsets at **32,768** (`THINK_MAX_TOKENS=32768`, the knob added to `quality/run_deep.sh` /
`quality/run_tts.sh` for this) on the same 80 problems, seeds and sandbox. Qwen FP4-Local ran on the live server (K=2, PLE in GPU memory),
MiMo with the recipe settings (DFlash 7, raw :8888), GLM FP4-Local with `DEFAULT_EFFORT=high SPEC_TOKENS=3` and the API key. Concurrency 8 for LCB, 1 for time to
solve. One run per cell. Result folders `results/quality/{F4-deep32-xhigh,F4-deep32-medium,M-deep32-t10,M-deep32-t06,GF4-deep32-t06,GF4-deep32-t10}`
and `results/quality/TTS32-*`.

| Model | Setting | LCB at 16K | **LCB at 32K** | paired vs 16K | at the cap, 16K → 32K | mean tokens, 16K → 32K |
|---|---|---|---|---|---|---|
| Qwen FP4-Local | `xhigh`, T=0.6 | 46.2 | 48.8 | 0 lost / 2 gained, p=0.50 | 40 → 36 | 10,443 → 18,667 |
| | `medium`, T=0.6 | 43.8 | 51.2 | 1 / 7, p=0.070 | 43 → 36 | 10,592 → 18,536 |
| MiMo | thinking on, T=1.0 | 45.0 | **58.8** | 0 / 11, **p=0.001** | 40 → 29 | 9,854 → 16,032 |
| | thinking on, T=0.6 | 48.8 | 57.5 | 2 / 9, p=0.065 | 38 → 29 | 9,331 → 14,971 |
| GLM FP4-Local | `high`, T=1.0 | 53.8 | **58.8** | 3 / 7, p=0.34 | 28 → 28 | 7,259 → 13,800 |
| | `high`, T=0.6 | 57.5 | 48.8 | 9 / 2, p=0.065 | 31 → 30 | 7,846 → 14,367 |

Averaged over the two settings per model: **MiMo 58.1%, GLM 53.8%, Qwen 50.0%** at 32K, against 46.7 / 55.4 / 45.8% over each
model's 16K runs. At 32K, MiMo (1.0) and GLM (1.0) each beat Qwen `xhigh` (p=0.021 both) and Qwen `medium` at p=0.070; MiMo and GLM
tie (4 / 4, p=1.0). GLM 1.0 over GLM 0.6 at 32K is p=0.039, but at 16K the order was the other way round, so read it as noise
(two runs, many comparisons). What it means:
- **The 16K budget understated MiMo most**, which gained 9–14 points and moved from last to first. Qwen gained 3–7 points (not
  significant). GLM gained nothing: it already finished more answers under 16K, and at 32K it still hits the cap on ~29/80, the same
  count as at 16K, so its unfinished problems don't finish with more room.
- **The 16K and 32K runs are independent samples, not one answer continued.** Of the answers that finished under 16K, only 0–6 per
  model came back token-identical at 32K, although the seeds are the same. vLLM with speculative decoding and 8 concurrent requests
  doesn't reproduce a seeded sample (inferred; the cause wasn't isolated). That's why GLM can lose 9 problems: they were redrawn, not
  cut short. (Flint under `rec` on the Mac does reproduce: same answer, extended; see
  [mac-tuning](https://github.com/nkavassalis/mac-tuning).)
- Qwen still hits even the 32K cap on 36/80 LCB problems.
- **Contamination check (2026-10-26):** on 147 AtCoder problems newer than every model here, scored on sample tests only, Qwen
  FP4-Local held its lcb80 level (53.7 / 53.1% `medium` / `xhigh` vs 53.8 / 53.8%). MiMo and GLM were not run (not on the head).
  FP4LOCAL.md "Problems newer than the training data"; Flint's side is in mac-tuning.

Time to solve at 32K (T=0.6, concurrency 1, `results/quality/TTS32-*`):

| Model | Setting | HE+ solved / 41 | s per problem | LCB solved / 10 | s per problem | at the cap / 10 | mean tokens |
|---|---|---|---|---|---|---|---|
| Qwen FP4-Local (K=2, live server) | `medium` | 36 (16K: 36) | 14.3 (14.7) | 1 (1) | **564** (302) | 9 (9) | 30,471 |
| MiMo (DFlash 7) | thinking on | 37 (37) | 22.1 (21.8) | 1 (1) | 717 (414) | 8 (8) | 27,173 |
| GLM FP4-Local (K=3) | `high` | 37 (38) | **9.0** (16.2) | **3** (2) | 628 (344) | 6 (6) | 21,925 |

HumanEval+ is unaffected by the budget (one answer in all six runs reached 16K). On the LCB subset the extra budget roughly doubles the time per
problem and buys at most one more solve on 10: the hard problems that hit 16K mostly hit 32K too. GLM's faster HE+ (9.0 vs 16.2 s)
is a redraw: its 16K run had one answer reasoning into the cap. The Qwen run shared the live server with pi: 5 of 620 load samples
showed a second request, so its times are an upper bound.

## DeepSeek and Flint (2026-10-28/29)

Two more models ran the same harness after this page was collected. Each was then removed from both nodes (2026-10-29).
Details, result folders and every paired test: [DEEPSEEK.md](DEEPSEEK.md) and [FLINT.md](FLINT.md).
- **DeepSeek-V4.1-Flash-1017** (EXL3 2.9 bpw, TensorFold, TP=2).
- **Recursive Flint**: NVFP4 GGUF on one Spark, BF16 on the other, vLLM nightly, TP=1. The Mac int4 build is in
  [mac-tuning](https://github.com/nkavassalis/mac-tuning).

All at a 32K budget, T=0.6 unless noted, with Qwen FP4-Local `medium` for reference:

| Model | LCB (80) | post-cutoff AtCoder (147) | HE+ | MBPP+ | long context | decode 1K / 128K, thinking on | C6 aggregate | cold prefill 32K, tok/s |
|---|---|---|---|---|---|---|---|---|
| Qwen FP4-Local `medium` | 51.2 | 53.7 | 95.7 (16K) | 79.9 (off) | 97.2 | 51 / 49 (`xhigh`) | 187 | 2,728 |
| DeepSeek `high` | **76.2** (78.8 at T=1.0) | **70.1** | 94.5 | 78.0 (off) | 94.4 | 61–82 / 61–71 | 122 (4 streams max) | 2,060 |
| Flint NVFP4 (one Spark) | 63.8 | 68.7 | 92.1 | 80.7 | 92.4 | 82 / 39 | **340** | **6,866** |
| Flint BF16 (one Spark) | 68.8 | 80.0 on the first 55 only | 93.3 | — | — | 34 / 23 | 135 | 3,940 |
| Flint int4 (Mac mini, `rec`) | 71.2 | 68.0 | 91.5 | 79.1 | — | 114–120 / 26–31 | 1 stream | ~600 |
| Mistral 5 Nano `high`, T=1.0 (TP=2, 2026-12-18/19; [NEMOCHONK.md](NEMOCHONK.md#quality)) | 73.8 | 69.4 | 94.5 | 78.3 (`low`) | **99.3** (`low`) | 36–38 (1K/32K; 53–54 with S2 + pruned draft head, 2026-12-19) | 170 (S2 + pruned, 2026-12-19) | ~3,700 (~4,000 with S2) |

- **On hard problems DeepSeek and Flint both beat Qwen**, and tie each other on the post-cutoff set (DeepSeek vs Flint NVFP4
  6 / 4, p=0.75). Every Qwen gap is p ≤ 0.013.
- **Part of the old-LCB lead is contamination.** On sample-test scoring, DeepSeek drops 14 points from lcb80 to the newer
  problems, Flint int4 8, Flint NVFP4 4, and Qwen ~0.
- **The Flint builds tie each other** on every test (p ≥ 0.11). BF16 doesn't pay for its 2.4× slower decode.
- **Neither stayed on the cluster** (user's call, 2026-10-29).
  - DeepSeek: 900 GB across the nodes, 4 streams, and worse long context than GLM.
  - Flint: the user plans to serve it from the Mac mini instead.

## Speed

`scripts/bench_decode.py`: 500 tokens, T=0.6, median of 3, mean of 6 cells (code / code_ts / edit at 1K and 128K). Recipe bench:
`bench/mimobench.py`, T=0, thinking off (GLM `low`), aggregate tok/s. "Thinking on" decode was measured with nothing sent, so Qwen
= `xhigh`, GLM = `max`; decode speed per token doesn't depend on the effort level, only on how many tokens get written.

| Model (MTP) | Decode, thinking off / on, tok/s | Recipe bench C1 / C4 / C6 | Cold prefill 32K / 64K, tok/s | KV pool | Free per node |
|---|---|---|---|---|---|
| Qwen C (K=2) | 67.0 / 52.1 | 58.3 / 174.5 / 228.2 | 3,031 / 2,989 | 4.25–4.48M | ~4–7 GiB |
| **Qwen FP4-Local (K=2)** | 63.3 / 49.5 | 56.5 / 137.9 / 186.9 | 2,728 / 2,672 | **5.49M** benchmark mode; 4.54M live (PLE in GPU memory, 2026-10-21) | **14–18 GiB**; 8.5–12.2 live |
| Qwen FP4-Local TP=1, head only (K=2; optional, measured 2026-11-16 / 2026-12-18) | ~49.3 (T=0, 1K/32K, not the same cells) / — | — | ~4,740 / — | 0.97M | 19 GiB head, worker free |
| MiMo (DFlash 7) | 35.8 (our mean of the 6 cells) / — | 42.8 / 101.0 / 139.6 | 1,486 / 1,271 | 2.05M | ~6–9 GiB |
| GLM E192 (K=2) | 26.8 / 27.7 (our means of the 6 cells) | 21.0 / 73.1 / 88.0 | 1,954 / 2,009 | 2.11M | 19 GiB |
| GLM E224 (K=2) | 30.0 / 27.9 | 26.6 / 70.6 / 86.7 | 1,950 / 1,987 | 2.11M | 11–13 GiB |
| GLM FP4-Local (K=3) | 41.0 / 36.8 | 35.3 / 75.3 / 93.7 | 2,170 / 2,164 | 2.02M | 7–8 GiB |
| Mistral 5 Nano TP=2 (MTP 3, 2026-12-18) | 35.6 (effort `low`) / 37.6 (`high`); always reasons | — | ~3,716 (28K) / 3,651 (57K) | **9.44–9.50M** (1M context) | 21–22 GiB |
| Mistral 5 Nano TP=2, `VARIANT=S2`, 2 drafts (2026-12-19) | 44.1 (T=0.6) / 44.8 (T=0), effort `high`; always reasons | — | not re-measured | 9.53M (1M context) | 21–22 GiB |
| Mistral 5 Nano TP=2, S2, 2 drafts, **pruned 32K draft head** (2026-12-19, default since) | 52.8 (T=0.6) / 54.0 (T=0), effort `high`; always reasons | 50.3 / 136.0 / 170.1 (effort `low`) | ~4,000 (28K) / ~3,890 (57K) | ~9.5M (1M context) | 21–22 GiB |

Qwen A and B thinking-on decode (2026-09-27, nothing sent): 44.4 and 39.0 tok/s. Warm prefix hits recompute 0 tokens on both
FP4-Local builds and ~2.5K on Qwen C. Speed numbers are single runs with 6–15% spread on the recipe bench, and were valid only with
nothing else on the server.

## How to use it (from the above)

- **Send temperature 0.6 from the client** (pi: `samplingParams`, see [pi/models.json.example](pi/models.json.example)). The server default 1.0 measured worse on hard problems (warning above).
- **Default: Qwen FP4-Local, thinking on at `medium` (pi's default) or `low`.** Same quality as `xhigh`, ~3× faster on easy
  problems, and faster than GLM `high` there too. Don't pick `xhigh`.
- **Mechanical edits and small functions: Qwen with thinking off**, ~3× faster again at the same HumanEval+ pass rate.
- **A run of hard algorithmic problems: GLM FP4-Local at `high`** (temperature makes no measurable difference for GLM; 0.6 is fine) (LiveCodeBench 55.0, the only significant coding-quality win over Qwen; GLM E224 also beat Qwen C on long context, p=0.016).
  It's a model switch, not a per-request choice, and GLM is on neither node (as of 2026-11-03; `glmfp4/setup_nodes.sh`, 166 GiB). Never run GLM at
  `max` for interactive work: 99 s per easy problem.
- **Give hard problems a 32K budget, not 16K** (2026-10-25, above): MiMo gains significantly, Qwen a little, GLM nothing; easy
  problems never come near either cap, so the larger cap only costs time on the hard ones (about 2× per problem).
- **Hard, self-contained problems are where DeepSeek and Flint help** (above). Neither is on the cluster (2026-10-29). The
  planned route is Flint on a Mac mini as an escalation target for pi.
- Keep one thinking level per session: changing it re-prefills the whole history ([PI.md](PI.md)).
- MiMo lost to Qwen on speed everywhere and on MBPP+ significantly; it is not on the head (2026-10-25). If it comes back, 0.6 beats the
  server's 1.0 on MBPP+ (thinking off) and on time to solve, but the recipe found 0.6 makes tool-call storms more frequent (MIMO.md).
