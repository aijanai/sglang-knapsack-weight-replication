# SPDX-License-Identifier: Apache-2.0
"""SGLANG_KNAPSACK_CHECK_RANKS=1 (debugging): compare every replicated attention's
input and output (and once its weights) across the TP ranks; log what differs.
The startup warmup decodes over an uninitialized KV cache and differs by design.

One small all-gather per replicated layer and step, so only for checks, and with
--disable-cuda-graph (a captured graph would skip the comparison).
"""

import logging

TARGET = "sglang.srt.models.deepseek_v4.MQALayer.forward"
logger = logging.getLogger("sglang.knapsack")
mismatches: dict[tuple[int, str, str], int] = {}
checked_weights: set[int] = set()


def _differs(group, name: str, layer_id: int, value, mode=None) -> bool:
    """Compare `value` across the ranks of `group`; log the first ten and every
    100th difference per (layer, name, forward mode)."""
    import torch

    flat = value.detach().float()
    mine = torch.stack([flat.sum(), flat.abs().sum(), flat.square().sum()])
    # Bit patterns, so that NaN equals NaN.
    every = group.all_gather(mine.view(torch.int32)[None], dim=0)
    if torch.equal(every, every[:1].expand_as(every)):
        return False
    # Every rank saw the same summaries, so all of them gather here alike.
    full = group.all_gather(flat.reshape(1, -1), dim=0)
    diff = (full - full[:1]).abs().nan_to_num(float("inf")).max().item()
    key = (layer_id, name, str(mode))
    count = mismatches[key] = mismatches.get(key, 0) + 1
    if count <= 10 or count % 100 == 0:
        logger.warning(
            "knapsack rank check: layer %d %s differs across TP ranks (%s, %d rows, "
            "%d times; max abs difference %.3g, max abs %.3g, non-finite %d)",
            layer_id,
            name,
            mode,
            flat.shape[0] if flat.dim() else 1,
            count,
            diff,
            flat.abs().nan_to_num(0).max().item(),
            (~flat.isfinite()).sum().item(),
        )
    return True


def after_attention_forward(result, layer, *args, **kwargs):
    import torch

    if not getattr(layer, "knapsack_replicated", False):
        return result
    if not isinstance(result, torch.Tensor) or torch.cuda.is_current_stream_capturing():
        return result
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if group.world_size == 1:
        return result
    if layer.layer_id not in checked_weights:
        checked_weights.add(layer.layer_id)
        for name, param in layer.named_parameters():
            _differs(group, f"weight {name}", layer.layer_id, param)
    x = kwargs.get("x", args[0] if args else None)
    batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
    mode = getattr(batch, "forward_mode", None)
    if isinstance(x, torch.Tensor):
        _differs(group, "input", layer.layer_id, x, mode)
    _differs(group, "output", layer.layer_id, result, mode)
    return result
