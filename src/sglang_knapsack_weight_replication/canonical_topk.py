# SPDX-License-Identifier: Apache-2.0
"""Canonical top-k: the same set, in the same order, on every TP rank.

SGLang's sparse-indexer top-k kernels (DeepSelect, top-k v1/v2, the bf16 kernel of
the candidate consumers) reserve their output slots with atomics, so the order of
the selected indices follows thread scheduling, and so does the set when several
scores tie with the k-th one. Replicated ranks then attend over the same keys in a
different order, or over different keys, and drift apart with nothing to resync
them. This top-k depends only on the scores: every column scoring above the k-th
score, then the lowest columns that tie with it, written in ascending column order.

Scores compare by value, as in the vLLM package's canonical top-k (vLLM #67044):
-0.0 equals +0.0 and every NaN ranks above +inf. One Triton launch, one program per
row: an exact radix select of the k-th key (8-bit digits, two passes for bf16, four
for fp32), then one pass that writes the kept columns through the caller's
transform (page table, offset or none). No host synchronization, so it is CUDA-graph
capturable. Rows of up to 2048 columns are read once; longer ones are read in
chunks on every pass, so the cost follows each row's length.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_kernel = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def _keys(x, KEY_BITS: tl.constexpr):
        # Ordered key (larger key = larger score), unsigned: -0.0 is +0.0, a NaN is
        # above +inf. bf16 scores keep the top 16 bits (their fp32 low half is 0).
        u = x.to(tl.float32).to(tl.uint32, bitcast=True)
        u = tl.where(u == 0x80000000, 0, u)
        u = tl.where((u & 0x7FFFFFFF) > 0x7F800000, 0x7FFFFFFF, u)
        u = tl.where((u >> 31) != 0, ~u, u | 0x80000000)
        if KEY_BITS == 16:
            u = u >> 16
        return u

    @triton.jit
    def _pick_digit(h, need):
        # The digit v holding the need-th largest key of a 256-bin histogram, and
        # the count of keys above it.
        bins = tl.arange(0, 256)
        ge = tl.sum(h, 0) - tl.cumsum(h, 0) + h  # keys with digit >= bin
        v = tl.max(tl.where(ge >= need, bins, -1), 0)
        gt = tl.sum(tl.where(bins > v, h, 0), 0)
        return v, gt

    @triton.jit
    def _select(k, m, t, quota, take_all):
        # Kept columns of one chunk: those above the k-th key `t`, and the first
        # `quota` equal to it. One packed scan counts both, the ties in the high half.
        above = m & ((k > t) | take_all)
        tied = m & (k == t) & ~take_all
        packed = above.to(tl.int32) | (tied.to(tl.int32) << 16)
        inc = tl.cumsum(packed, 0)
        q = tl.maximum(quota, 0)
        tied_inc = inc >> 16
        keep = above | (tied & (tied_inc <= q))
        pos = (inc & 0xFFFF) + tl.minimum(tied_inc, q) - keep.to(tl.int32)
        total = tl.sum(packed, 0)
        n_tied = total >> 16
        return keep, pos, (total & 0xFFFF) + tl.minimum(n_tied, q), n_tied

    @triton.jit
    def _emit(
        col,
        keep,
        pos,
        row,
        out_ptr,
        stride_out,
        raw_ptr,
        stride_raw,
        table_ptr,
        stride_table,
        offsets_ptr,
        HAS_TABLE: tl.constexpr,
        PAGE_SHIFT: tl.constexpr,
        HAS_OFFSETS: tl.constexpr,
        HAS_RAW: tl.constexpr,
    ):
        if HAS_TABLE:
            page = tl.load(
                table_ptr + row * stride_table + (col >> PAGE_SHIFT), mask=keep
            )
            val = (page << PAGE_SHIFT) | (col & ((1 << PAGE_SHIFT) - 1))
        elif HAS_OFFSETS:
            val = col + tl.load(offsets_ptr + row).to(tl.int32)
        else:
            val = col
        tl.store(out_ptr + row * stride_out + pos, val, mask=keep)
        if HAS_RAW:
            tl.store(raw_ptr + row * stride_raw + pos, col, mask=keep)

    @triton.jit
    def canonical_topk_kernel(
        scores_ptr,
        stride_scores,
        width,
        lens_ptr,
        starts_ptr,
        out_ptr,
        stride_out,
        raw_ptr,
        stride_raw,
        table_ptr,
        stride_table,
        offsets_ptr,
        K: tl.constexpr,
        K_POW2: tl.constexpr,
        KEY_BITS: tl.constexpr,
        BLOCK: tl.constexpr,
        ONE_CHUNK: tl.constexpr,
        HAS_STARTS: tl.constexpr,
        HAS_TABLE: tl.constexpr,
        PAGE_SHIFT: tl.constexpr,
        HAS_OFFSETS: tl.constexpr,
        HAS_RAW: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        start = 0
        if HAS_STARTS:
            start = tl.load(starts_ptr + row).to(tl.int32)
        n = tl.minimum(tl.load(lens_ptr + row).to(tl.int32), width - start)
        n = tl.maximum(n, 0)
        base = scores_ptr + row * stride_scores + start
        take_all = n <= K
        offs = tl.arange(0, BLOCK)

        # Radix select of the k-th key: `prefix` its leading digits, `need` how many
        # keys sharing them are still to take.
        prefix = tl.zeros((), tl.uint32)
        need = tl.minimum(n, K)
        if ONE_CHUNK:
            in_row = offs < n
            key = _keys(tl.load(base + offs, mask=in_row, other=0.0), KEY_BITS)
        if not take_all:
            for p in tl.static_range(KEY_BITS // 8):
                shift = KEY_BITS - 8 * (p + 1)
                if ONE_CHUNK:
                    active = in_row
                    if p > 0:
                        active = active & ((key >> (shift + 8)) == prefix)
                    digit = ((key >> shift) & 0xFF).to(tl.int32)
                    hist = tl.histogram(digit, 256, mask=active)
                else:
                    hist = tl.zeros((256,), tl.int32)
                    for c in range(0, n, BLOCK):
                        cols = c + offs
                        m = cols < n
                        k = _keys(tl.load(base + cols, mask=m, other=0.0), KEY_BITS)
                        if p > 0:
                            m = m & ((k >> (shift + 8)) == prefix)
                        digit = ((k >> shift) & 0xFF).to(tl.int32)
                        hist += tl.histogram(digit, 256, mask=m)
                v, gt = _pick_digit(hist, need)
                need -= gt
                prefix = (prefix << 8) | v.to(tl.uint32)

        # Above the k-th key, then the first `need` keys equal to it, ascending.
        if ONE_CHUNK:
            keep, pos, written, _ = _select(key, in_row, prefix, need, take_all)
            _emit(
                offs,
                keep,
                pos,
                row,
                out_ptr,
                stride_out,
                raw_ptr,
                stride_raw,
                table_ptr,
                stride_table,
                offsets_ptr,
                HAS_TABLE,
                PAGE_SHIFT,
                HAS_OFFSETS,
                HAS_RAW,
            )
        else:
            written = 0
            tie_seen = 0
            for c in range(0, n, BLOCK):
                cols = c + offs
                m = cols < n
                k = _keys(tl.load(base + cols, mask=m, other=0.0), KEY_BITS)
                keep, pos, kept, tied = _select(k, m, prefix, need - tie_seen, take_all)
                _emit(
                    cols,
                    keep,
                    written + pos,
                    row,
                    out_ptr,
                    stride_out,
                    raw_ptr,
                    stride_raw,
                    table_ptr,
                    stride_table,
                    offsets_ptr,
                    HAS_TABLE,
                    PAGE_SHIFT,
                    HAS_OFFSETS,
                    HAS_RAW,
                )
                written += kept
                tie_seen += tied

        slots = tl.arange(0, K_POW2)
        pad = (slots >= written) & (slots < K)
        tl.store(out_ptr + row * stride_out + slots, -1, mask=pad)
        if HAS_RAW:
            tl.store(raw_ptr + row * stride_raw + slots, -1, mask=pad)

    return canonical_topk_kernel, triton.next_power_of_2


def canonical_topk_(
    scores: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    *,
    table: torch.Tensor | None = None,
    page_size: int = 1,
    offsets: torch.Tensor | None = None,
    starts: torch.Tensor | None = None,
    out_raw: torch.Tensor | None = None,
    _config: tuple[str, int, int] | None = None,
) -> None:
    """Top-k (k = out.shape[1]) of each row of `scores` in canonical form, in place.

    scores: [rows, width] bf16/fp16/fp32 with unit column stride; row r's candidates
        are columns starts[r] + [0, lens[r]) (starts 0 when not given).
    out: int32 [>= rows, k]; row r gets its kept columns c in ascending order, as
        table[r, c // page_size] * page_size + c % page_size with `table`, else
        c + offsets[r] with `offsets`, else c; -1 fills the slots past min(k, n).
    out_raw: optional int32 [>= rows, k], the kept columns themselves.
    """
    import torch

    global _kernel
    rows = scores.shape[0]
    k = out.shape[1]
    if rows == 0 or k == 0:
        return
    assert scores.stride(-1) == 1 and out.stride(-1) == 1 and out.dtype == torch.int32
    assert page_size & (page_size - 1) == 0, "page_size must be a power of two"
    lens = lens.reshape(-1)
    if _kernel is None:
        _kernel = _build()
    kernel, next_pow2 = _kernel
    width = scores.shape[1]
    mode, block, warps = _config or _choose(rows, width)
    dummy = out
    key_bits = 32 if scores.dtype == torch.float32 else 16
    common = dict(K=k, KEY_BITS=key_bits, HAS_STARTS=starts is not None)
    emit = (
        out,
        out.stride(0),
        dummy if out_raw is None else out_raw,
        0 if out_raw is None else out_raw.stride(0),
        dummy if table is None else table,
        0 if table is None else table.stride(0),
        dummy if offsets is None else offsets,
    )
    emit_flags = dict(
        HAS_TABLE=table is not None,
        PAGE_SHIFT=page_size.bit_length() - 1,
        HAS_OFFSETS=offsets is not None,
        HAS_RAW=out_raw is not None,
    )
    head = (scores, scores.stride(0), width, lens, dummy if starts is None else starts)
    kernel[(rows,)](
        *head,
        *emit,
        K_POW2=next_pow2(k),
        BLOCK=block,
        ONE_CHUNK=mode == "one",
        num_warps=warps,
        **common,
        **emit_flags,
    )


def _choose(rows: int, width: int) -> tuple[str, int, int]:
    """(path, block, warps): a short row held whole in one program, a longer one
    read in chunks of 2048 (the cost follows the row's length, not the width of
    the buffer, which CUDA graphs size for the longest context)."""
    if width <= 2048:
        block = max(1 << (width - 1).bit_length(), 128)
        return "one", block, 8 if block >= 2048 else 4
    return "chunks", 2048, 8


def reference_topk(
    scores: torch.Tensor, lens: torch.Tensor, k: int, starts=None
) -> list[list[int]]:
    """The canonical selection, as ascending column lists (tests)."""
    import torch

    result = []
    for r in range(scores.shape[0]):
        s = 0 if starts is None else int(starts[r])
        n = max(min(int(lens.reshape(-1)[r]), scores.shape[1] - s), 0)
        x = scores[r, s : s + n].float().cpu()
        x = torch.where(x == 0, torch.zeros_like(x), x)  # -0.0 is +0.0
        x = torch.where(x.isnan(), torch.full_like(x, float("inf")), x)
        nan = scores[r, s : s + n].float().cpu().isnan()
        # NaN above +inf: order by (is NaN, value), ties by lower column.
        order = sorted(range(n), key=lambda i: (-int(nan[i]), -x[i].item(), i))
        result.append(sorted(order[:k]))
    return result
