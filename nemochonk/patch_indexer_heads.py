#!/usr/bin/env python3
"""patch_indexer_heads.py: score Mistral 5 Nano's sparse-attention indexer with its real 4 heads instead of 32 padded ones.

Run inside the `nemochonk` container (the fork's checkout is /work/src):
  docker exec -i nemochonk /work/venv/bin/python3 - [--revert] < nemochonk/patch_indexer_heads.py

Why: the fork pads the indexer's 4 query heads to 32 because DeepGEMM's MQA-logits kernel only takes 32 or 64
(models/mistral/mistral_large5/nvidia/indexer.py, _padded_indexer_num_heads). The padded heads carry zero weights,
so 28/32 of the prefill scoring is wasted: 13.3 s of an 81 s cold 250K prefill on two GB10s (NEMOCHONK.md).

What it changes:
  - adds vllm/_indexer_small_heads.py (below): a Triton kernel with DeepGEMM fp8_fp4_mqa_logits's contract
    (compressed logits, row i holds keys [ks[i], ke[i]) from column 0, tail not written) over the first H heads;
  - appends one hook line to model_executor/layers/sparse_attn_indexer.py that swaps that module's
    fp8_fp4_mqa_logits for a wrapper.
Both carry the marker "spark-tuning indexer-heads", so --revert removes exactly them. Idempotent.

At serve time nothing changes unless NEMO_INDEXER_HEADS=<H> is set. Then prefill logits calls with FP8 Q (no Q scale),
FP32 per-key K scales, head_dim 128 and at least H heads go to the Triton kernel over heads [0, H); anything else
(decode's paged path is a different function, SM100's MX inputs, FP4) goes to DeepGEMM as before.
NEMO_INDEXER_CHECK=<n> additionally runs DeepGEMM on the first n calls per process with at least 16K keys, logs the relative difference
(DeepGEMM's own test bound is 1e-3) and the largest weight of the dropped heads (must be 0), and returns DeepGEMM's result.
"""
import pathlib, sys

MARK = "spark-tuning indexer-heads"
SRC = pathlib.Path("/work/src/vllm")
TARGET = SRC / "model_executor/layers/sparse_attn_indexer.py"
MOD = SRC / "_indexer_small_heads.py"
HOOK = f"__import__('vllm._indexer_small_heads', fromlist=['x']).install(globals())  # {MARK}\n"

MODULE = f'''# {MARK}: small-head indexer logits (github.com/nkavassalis/spark-tuning, nemochonk/patch_indexer_heads.py)
import os

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)


@triton.jit
def _small_head_logits_kernel(Q, K, KSC, W, CKS, CKE, OUT, M, N,
                              s_qm, s_qh, s_km, s_wm, s_om,
                              H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                              OUT_BF16: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < M
    ks = tl.load(CKS + rm, mask=mmask, other=2147483647)
    ke = tl.load(CKE + rm, mask=mmask, other=0)
    # Skip key tiles no row of this block reads (the upper triangle of causal prefill).
    if pid_n * BN >= tl.max(ke, axis=0):
        return
    if pid_n * BN + BN <= tl.min(ks, axis=0):
        return
    rd = tl.arange(0, D)
    nmask = rn < N
    k = tl.load(K + rn[:, None] * s_km + rd[None, :], mask=nmask[:, None], other=0.0)
    ksc = tl.load(KSC + rn, mask=nmask, other=0.0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(H):
        q = tl.load(Q + rm[:, None] * s_qm + h * s_qh + rd[None, :], mask=mmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k))
        s = tl.maximum(s * ksc[None, :], 0.0)
        w = tl.load(W + rm * s_wm + h, mask=mmask, other=0.0)
        acc += s * w[:, None]
    valid = (rn[None, :] >= ks[:, None]) & (rn[None, :] < ke[:, None]) & mmask[:, None]
    ptr = OUT + rm[:, None] * s_om + (rn[None, :] - ks[:, None])
    if OUT_BF16:
        tl.store(ptr, acc.to(tl.bfloat16), mask=valid)
    else:
        tl.store(ptr, acc, mask=valid)


def small_head_mqa_logits(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, heads,
                          logits_dtype=torch.float32, bm=32, bn=128):
    """q [M, >=heads, 128] fp8, k [N, 128] fp8, k_scale [N] fp32, weights [M, >=heads] fp32 -> [M, max_seqlen_k]."""
    m, n = q.shape[0], k.shape[0]
    out = torch.empty((m, max_seqlen_k), dtype=logits_dtype, device=q.device)
    if m == 0 or n == 0 or max_seqlen_k == 0:
        return out
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and weights.stride(-1) == 1
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _small_head_logits_kernel[grid](
        q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke, out, m, n,
        q.stride(0), q.stride(1), k.stride(0), weights.stride(0), out.stride(0),
        H=heads, D=q.shape[-1], BM=bm, BN=bn, OUT_BF16=logits_dtype == torch.bfloat16,
        num_warps=4, num_stages=2)  # swept on GB10: 3.27 ms vs DeepGEMM's 6.79 for 536 rows x 250K keys
    return out


def _rel_diff(a, b):
    a, b = a.double(), b.double()
    den = (a * a + b * b).sum()
    return float(1 - 2 * (a * b).sum() / den) if den > 0 else 0.0


def install(g):
    heads = int(os.environ.get("NEMO_INDEXER_HEADS", "0") or 0)
    if heads <= 0:
        return
    orig = g["fp8_fp4_mqa_logits"]
    checks = [int(os.environ.get("NEMO_INDEXER_CHECK", "0") or 0)]

    def fp8_fp4_mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=torch.float32):
        qv, qs = q
        kv_, ksc = kv
        if (qs is not None or qv.dtype != torch.float8_e4m3fn or qv.dim() != 3 or qv.shape[1] < heads
                or qv.shape[-1] != 128 or kv_.dtype != torch.float8_e4m3fn or ksc.dtype != torch.float32
                or weights.dtype != torch.float32 or logits_dtype not in (torch.float32, torch.bfloat16)):
            return orig(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=logits_dtype)
        out = small_head_mqa_logits(qv, kv_, ksc, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, heads,
                                    logits_dtype)
        if checks[0] > 0 and kv_.shape[0] >= 16384:   # skip start-up warm-up/profile passes
            checks[0] -= 1
            ref = orig(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=logits_dtype)
            span = (cu_seqlen_ke - cu_seqlen_ks).long()
            valid = torch.arange(max_seqlen_k, device=out.device)[None, :] < span[:, None]
            d = _rel_diff(out.float().masked_fill(~valid, 0), ref.float().masked_fill(~valid, 0))
            dropped = float(weights[:, heads:].abs().max()) if weights.shape[1] > heads else 0.0
            logger.info("indexer-heads check: rows %d keys %d rel diff %.2e, max |weight| of dropped heads %.3g",
                        qv.shape[0], kv_.shape[0], d, dropped)
            return ref
        return out

    g["fp8_fp4_mqa_logits"] = fp8_fp4_mqa_logits
    logger.info("indexer-heads: prefill MQA logits over the first %d heads (Triton)", heads)
'''


def main():
    revert = "--revert" in sys.argv
    s = TARGET.read_text()
    if revert:
        TARGET.write_text("".join(l for l in s.splitlines(keepends=True) if MARK not in l))
        MOD.unlink(missing_ok=True)
        print("indexer-heads patch reverted")
        return
    MOD.write_text(MODULE)
    if MARK not in s:
        TARGET.write_text(s + ("" if s.endswith("\n") else "\n") + HOOK)
    print("indexer-heads patch applied")


if __name__ == "__main__":
    main()
