#!/usr/bin/env python3
"""patch_draft_vocab.py: pruned-vocabulary MTP draft head for Mistral 5 Nano on the NemoChonk vLLM fork.

Run inside the `nemochonk` container (the fork's checkout is /work/src):
  docker exec -i nemochonk python3 - [--revert] < nemochonk/patch_draft_vocab.py

What it changes:
  - adds vllm/_draft_vocab.py (below);
  - adds one hook line to v1/worker/gpu/spec_decode/speculator.py, right after the drafter is loaded.
Both carry the marker "spark-tuning draft-vocab", so --revert removes exactly them (the recipe's own patches to the fork are
left alone). Idempotent.

At serve time the hook does nothing unless NEMO_DRAFT_VOCAB names a JSON file {"token_ids": [...]}. If set, the drafter's
compute_logits is replaced on that one module instance: each TP rank multiplies the draft hidden state by its rows of the
kept tokens only (a contiguous copy made at load), writes them into a -inf logits shard and runs the normal TP gather. The
drafts are argmax (greedy, the recipe's setting), so a pruned draft can only propose tokens from the list. The target
model verifies with its own, untouched head, so outputs are unchanged and only the acceptance length can move. The
lm_head object itself is shared with the target and is not modified.
"""
import pathlib, sys

MARK = "spark-tuning draft-vocab"
SRC = pathlib.Path("/work/src/vllm")
SPEC = SRC / "v1/worker/gpu/spec_decode/speculator.py"
MOD = SRC / "_draft_vocab.py"
ANCHOR = "        self.model = self.load_draft_model(target_model, target_attn_layer_names)\n"
HOOK = f"        __import__('vllm._draft_vocab', fromlist=['x']).maybe_install(self.model, self)  # {MARK}\n"

MODULE = f'''# {MARK}: pruned-vocabulary draft head (github.com/nkavassalis/spark-tuning, nemochonk/patch_draft_vocab.py)
import json, os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def maybe_install(model, speculator=None):
    path = os.environ.get("NEMO_DRAFT_VOCAB")
    if not path:
        return
    if speculator is not None and (getattr(speculator, "use_draft_logits", False)
                                   or getattr(speculator, "use_local_argmax_reduction", False)):
        logger.warning("draft-vocab: probabilistic drafts or local argmax reduction in use; not installing")
        return
    lm_head, lp = getattr(model, "lm_head", None), getattr(model, "logits_processor", None)
    if lm_head is None or lp is None or getattr(lm_head, "_mxfp8_head", None) is not None \\
            or not hasattr(lm_head, "weight") or lm_head.weight.dim() != 2:
        logger.warning("draft-vocab: drafter has no plain lm_head/logits_processor; not installing")
        return
    if getattr(lp, "logits_as_input", False):
        logger.warning("draft-vocab: logits_as_input drafter; not installing")
        return
    ids = torch.tensor(sorted(set(json.load(open(path))["token_ids"])), dtype=torch.long)
    si = lm_head.shard_indices
    w = lm_head.weight
    lo, hi = si.org_vocab_start_index, si.org_vocab_end_index
    local = ids[(ids >= lo) & (ids < hi)] - lo
    local = local.to(w.device)
    w_sub = w.detach().index_select(0, local).contiguous()
    rows = w.shape[0]
    tp = getattr(lm_head, "tp_size", 1)
    head_dtype = getattr(lp, "head_dtype", None)
    soft_cap, scale = getattr(lp, "soft_cap", None), getattr(lp, "scale", 1.0)

    def compute_logits(hidden_states):
        if head_dtype == torch.float32 and hidden_states.dtype != torch.float32:
            sub = torch.mm(hidden_states.reshape(-1, hidden_states.shape[-1]), w_sub.t(), out_dtype=torch.float32)
        else:
            sub = torch.nn.functional.linear(hidden_states, w_sub)
        out = torch.full((sub.shape[0], rows), float("-inf"), dtype=sub.dtype, device=sub.device)
        out.index_copy_(1, local, sub)
        if tp > 1:
            out = lp._gather_logits(out)
        if out is None:
            return None
        out = out[..., : lp.org_vocab_size]
        if soft_cap is not None:
            out = torch.tanh(out / soft_cap) * soft_cap
        if scale != 1.0:
            out = out * scale
        return out

    model.compute_logits = compute_logits
    model._draft_vocab_size = int(ids.numel())
    logger.info("draft-vocab: %s, %d tokens kept (%d on this rank of %d rows), head_dtype %s",
                os.path.basename(path), ids.numel(), local.numel(), rows, head_dtype)
'''


def main():
    revert = "--revert" in sys.argv
    s = SPEC.read_text()
    if revert:
        s2 = "".join(l for l in s.splitlines(keepends=True) if MARK not in l)
        if s2 != s:
            SPEC.write_text(s2)
        if MOD.exists():
            MOD.unlink()
        print("draft-vocab patch removed")
        return
    if MARK not in s:
        if s.count(ANCHOR) != 1:
            sys.exit("anchor not found once in speculator.py; fork changed?")
        SPEC.write_text(s.replace(ANCHOR, ANCHOR + HOOK))
    MOD.write_text(MODULE)
    print("draft-vocab patch applied")


if __name__ == "__main__":
    main()
