# SPDX-License-Identifier: Apache-2.0
"""SGLANG_KNAPSACK_SORT_TOPK (off; superseded by the canonical top-k, kept to
compare): sort each row's sparse attention indices before FlashMLA reads them.

The indexer top-k emits its indices in atomic arrival order, which differs between
ranks, and the attention accumulates in index order: replicated ranks would differ
in the last bits with no all-reduce to resync them. Same approach as the
`SGLANG_NVIDIA_MEGAKERNEL_PARITY_SORT_TOPK` hook of sgl-nvidia-mega; decode and
target-verify steps only (README, Rank consistency).
"""

TARGET = "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend.forward"


def sort_rows(table, lengths) -> None:
    """Sort the first lengths[i] entries of every row of `table`, in place."""
    import torch

    rows = table.view(-1, table.shape[-1])
    n = lengths.view(-1)[: rows.shape[0]].to(torch.int64)
    col = torch.arange(rows.shape[1], device=rows.device)
    valid = col[None, :] < n[:, None]
    key = torch.where(valid, rows, torch.iinfo(rows.dtype).max)
    rows.copy_(torch.where(valid, key.sort(dim=-1).values, rows))


def around_attention_forward(original, backend, *args, **kwargs):
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

    batch = kwargs.get("forward_batch", args[4] if len(args) > 4 else None)
    ratio = kwargs.get("compress_ratio", 0)
    core = getattr(backend.forward_metadata, "core_attn_metadata", None)
    mode = getattr(batch, "forward_mode", None)
    if (
        ratio
        and isinstance(core, DSV4AttnMetadata)
        and mode is not None
        and (mode.is_decode() or mode.is_target_verify())
    ):
        table = core.sparse_page_indices(ratio)
        lengths = core.sparse_topk_lengths(ratio)
        if table is not None and lengths is not None:
            sort_rows(table, lengths)
    return original(backend, *args, **kwargs)
