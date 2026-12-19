# SPDX-License-Identifier: Apache-2.0
"""SGLANG_KNAPSACK_CANONICAL_TOPK: every DeepSeek-V4.1 indexer top-k in canonical form.

The V4.1 indexer reaches its top-k kernels through a few module-level functions,
imported by name into the indexer modules. This swaps those names, in the modules
that call them, for wrappers that keep the signature and run `canonical_topk_`
instead (same set and ascending order on every rank, see canonical_topk.py):

- `topk_transform_paged_bf16` (DeepSelect, bf16 logits): the full top-k on
  decode and verify (layers 2, 8, 14 of V4.1-Flash) and the candidate source's
  own top-k (layer 20), on SM100.
- `topk_transform_paged_v2`, `topk_transform_paged` (top-k v2 / v1): the same
  with fp32 logits (off SM100), and the candidate source's block top-k.
- `topk_transform_sparse` (`topk_bf16_small`): the candidate consumers (layers
  24, 28, 32, 36) on decode, verify and prefill.
- `topk_ragged`, `topk_transform_ragged_v2` (DeepSelect / top-k v2): the prefill
  full top-k and the candidate source's prefill blocks.
- `topk_page_transform` (DeepSelect): the decode full top-k without DeepGEMM
  (Hopper).

The output is written in ascending column order, so the per-layer index sort
(sorted_topk.py) is not needed with it.
"""

import functools
from types import ModuleType

from sglang_knapsack_weight_replication import _transplant
from sglang_knapsack_weight_replication._patching import HookPointMissing
from sglang_knapsack_weight_replication.canonical_topk import canonical_topk_

FLAG = "SGLANG_KNAPSACK_CANONICAL_TOPK"
_INDEXER = "sglang.srt.layers.attention.dsv4"
_V41 = f"{_INDEXER}.v41_indexer"

# Set when the model is built: replication on at TP > 1. Until then (and at TP1)
# every wrapper calls the kernel it replaced.
enabled = False


def _supported(scores) -> bool:
    if not (enabled and scores.is_cuda):
        return False
    import torch

    return scores.dtype in (torch.bfloat16, torch.float16, torch.float32)


def _wrap(name: str, orig):
    """The canonical wrapper of `orig` (falls back to it off CUDA)."""

    def paged(scores, seq_lens, page_tables, out_page_indices, page_size, *args, **kw):
        # (scores, seq_lens, page_tables, out, page_size[, metadata], out_raw=None)
        if not _supported(scores):
            return orig(
                scores, seq_lens, page_tables, out_page_indices, page_size, *args, **kw
            )
        raw = kw.get("out_raw_indices")
        if raw is None and len(args) > int(name == "topk_transform_paged_v2"):
            raw = args[int(name == "topk_transform_paged_v2")]
        canonical_topk_(
            scores,
            seq_lens,
            out_page_indices,
            table=page_tables,
            page_size=page_size if page_tables is not None else 1,
            out_raw=raw,
        )

    def paged_bf16(logits, seq_lens, page_table, out_page_indices, page_size):
        if not _supported(logits):
            return orig(logits, seq_lens, page_table, out_page_indices, page_size)
        canonical_topk_(
            logits, seq_lens, out_page_indices, table=page_table, page_size=page_size
        )

    def sparse(logits, valid_lens, blocks, out_indices):
        if not _supported(logits):
            return orig(logits, valid_lens, blocks, out_indices)
        canonical_topk_(logits, valid_lens, out_indices, table=blocks, page_size=8)

    def ragged(logits, lens, *, out, offsets):
        if not _supported(logits):
            return orig(logits, lens, out=out, offsets=offsets)
        canonical_topk_(logits, lens, out, offsets=offsets)

    def ragged_v2(scores, seq_lens, *, out_offsets, out_indices, row_starts=None, **kw):
        if not _supported(scores):
            return orig(
                scores,
                seq_lens,
                out_offsets=out_offsets,
                out_indices=out_indices,
                row_starts=row_starts,
                **kw,
            )
        canonical_topk_(
            scores, seq_lens, out_indices, offsets=out_offsets, starts=row_starts
        )

    def page_transform(input, topk, *, page_table, page_size, end=None, **kw):
        import torch

        output_idx = kw.get("output_idx")
        if not _supported(input) or kw.get("idx_oob_fill_value", -1) != -1:
            return orig(
                input, topk, page_table=page_table, page_size=page_size, end=end, **kw
            )
        rows = input.shape[0]
        if output_idx is None:
            output_idx = torch.empty(rows, topk, dtype=torch.int32, device=input.device)
        if end is None:
            end = torch.full(
                (rows,), input.shape[1], dtype=torch.int32, device=input.device
            )
        canonical_topk_(
            input, end, output_idx[:, :topk], table=page_table, page_size=page_size
        )
        return output_idx

    wrapper = {
        "topk_transform_paged_v2": paged,
        "topk_transform_paged": paged,
        "topk_transform_paged_bf16": paged_bf16,
        "topk_transform_sparse": sparse,
        "topk_ragged": ragged,
        "topk_transform_ragged_v2": ragged_v2,
        "topk_page_transform": page_transform,
    }[name]
    functools.update_wrapper(wrapper, orig)
    wrapper.knapsack_canonical = True
    return wrapper


# Module -> (names swapped where present, names it must have). Every name is
# looked up in the module that calls it, where it was imported.
SITES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    f"{_INDEXER}.indexer": (
        (
            "topk_transform_paged_bf16",
            "topk_transform_paged_v2",
            "topk_transform_paged",
        ),
        ("topk_transform_paged_bf16", "topk_transform_paged_v2"),
    ),
    f"{_V41}.sparse_table": (
        (
            "topk_transform_paged_bf16",
            "topk_transform_paged_v2",
            "topk_transform_sparse",
            "topk_ragged",
            "topk_transform_ragged_v2",
        ),
        ("topk_transform_paged_bf16", "topk_transform_sparse", "topk_ragged"),
    ),
    f"{_V41}.scoring": (
        ("topk_ragged", "topk_transform_paged_v2"),
        ("topk_ragged",),
    ),
    f"{_V41}.full_topk": (("topk_page_transform",), ()),
    f"{_V41}.dense_blocks": (("topk_ragged",), ()),
    "sglang.kernels.ops.attention.dsv4.candidate_blocks": (
        ("topk_transform_paged_v2",),
        ("topk_transform_paged_v2", "amax_topk_blocks"),
    ),
}


def patch_module(mod: ModuleType) -> list[str]:
    """Swap the top-k names of one module; return the names swapped."""
    names, required = SITES[mod.__name__]
    missing = [n for n in required if not callable(getattr(mod, n, None))]
    if missing:
        raise HookPointMissing(
            f"sglang-knapsack-weight-replication ({FLAG}): {mod.__name__} has no "
            f"{', '.join(missing)}; this SGLang version is not supported."
        )
    swapped = []
    for name in names:
        orig = getattr(mod, name, None)
        if orig is None or getattr(orig, "knapsack_canonical", False):
            continue
        setattr(mod, name, _wrap(name, orig))
        swapped.append(name)
    return swapped


def install() -> None:
    for module in SITES:
        _transplant.after_import(module, patch_module)
