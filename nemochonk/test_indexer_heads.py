#!/usr/bin/env python3
"""test_indexer_heads.py: check patch_indexer_heads.py's Triton kernel against DeepGEMM and a PyTorch reference, and time both.

Run in the nemochonk container after the patch is applied (up.sh does that by default):
  docker exec -i nemochonk /work/venv/bin/python3 - < nemochonk/test_indexer_heads.py
Prints one line per layout/dtype and ALL OK; 2026-12-19 on GB10: rel diff <= 1.9e-15 (FP32), 3.27 vs 6.79 ms at 536 x 250K.
"""
import time, torch
from vllm.utils.deep_gemm import fp8_fp4_mqa_logits
from vllm._indexer_small_heads import small_head_mqa_logits, _rel_diff
torch.manual_seed(0); dev="cuda"
H_REAL, H_PAD, D = 4, 32, 128
def make(M, N, layout):
    q = torch.randn(M, H_PAD, D, device=dev).to(torch.float8_e4m3fn)
    kb = torch.randn(N, D, device=dev)
    amax = kb.abs().amax(-1).clamp(min=1e-4); ksc = (amax/448.0).float()
    k = (kb / ksc[:, None]).to(torch.float8_e4m3fn)
    w = torch.randn(M, H_PAD, device=dev); w[:, H_REAL:] = 0
    r = torch.arange(M, device=dev, dtype=torch.int32)
    if layout == "causal":
        ks = torch.zeros(M, dtype=torch.int32, device=dev); ke = (N - M + 1 + r).int()
    elif layout == "packed":
        half, hk = M//2, N//2
        ks = torch.where(r < half, 0, hk).int(); ke = (ks + hk - half + 1 + r % half).int()
    else:  # offset start
        ks = (r // 3).int(); ke = (N - M + 1 + r).int()
    return q, k, ksc, w, ks, ke
def ref(q, k, ksc, w, ks, ke, msk):
    s = torch.einsum("mhd,nd->hmn", q[:, :H_REAL].float(), k.float()) * ksc[None, None, :]
    lg = (s.relu() * w[:, :H_REAL].T[:, :, None]).sum(0)
    cols = ks[:, None].long() + torch.arange(msk, device=dev)[None, :]
    return lg.gather(1, cols.clamp(max=k.shape[0]-1))
def masked(x, ks, ke, msk):
    v = torch.arange(msk, device=dev)[None, :] < (ke - ks)[:, None]
    return x.float().masked_fill(~v, 0)
ok = True
import sys
for layout in ("causal", "packed", "offset"):
    for dt in (torch.float32, torch.bfloat16):
        q, k, ksc, w, ks, ke = make(512, 4096, layout); msk = int((ke - ks).max())
        mine = small_head_mqa_logits(q, k, ksc, w, ks, ke, msk, H_REAL, dt)
        dg = fp8_fp4_mqa_logits((q, None), (k, ksc), w, ks, ke, msk, logits_dtype=dt)
        rf = ref(q, k, ksc, w, ks, ke, msk)
        d1 = _rel_diff(masked(mine, ks, ke, msk), masked(dg, ks, ke, msk)); d2 = _rel_diff(masked(mine, ks, ke, msk), masked(rf, ks, ke, msk))
        d3 = _rel_diff(masked(dg, ks, ke, msk), masked(rf, ks, ke, msk))
        good = d1 < 1e-3 and d2 < 1e-3
        ok &= good
        print(f"{layout:7s} {str(dt)[6:]:9s} vs DeepGEMM {d1:.1e}  vs torch {d2:.1e}  (DeepGEMM vs torch {d3:.1e})  {'ok' if good else 'FAIL'}")
# timing: one budgeted call near 250K context (536 rows x 250K keys, causal tail)
M, N = 536, 250000
q, k, ksc, w, ks, ke = make(M, N, "causal"); msk = int((ke - ks).max())
def bench(f, n=10):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
t_dg = bench(lambda: fp8_fp4_mqa_logits((q, None), (k, ksc), w, ks, ke, msk))
t_me = bench(lambda: small_head_mqa_logits(q, k, ksc, w, ks, ke, msk, H_REAL))
gb = M * msk * 4 / 1e9
print(f"536 x 250K: DeepGEMM 32 heads {t_dg:.2f} ms, Triton 4 heads {t_me:.2f} ms ({t_dg/t_me:.1f}x); output {gb:.2f} GB -> floor {gb/273*1e3:.2f} ms at 273 GB/s")
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
