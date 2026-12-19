# SPDX-License-Identifier: Apache-2.0
"""The canonical top-k on a GPU: the reference selection (lowest columns win ties,
ascending order) for every output transform, the same bits on every run, under
contention and replayed from a CUDA graph; and, inside an SGLang image, the kernels
it replaces select the same set where no score ties the k-th one. Skipped without
CUDA and Triton."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from sglang_knapsack_weight_replication.canonical_topk import (  # noqa: E402
    canonical_topk_,
    reference_topk,
)

DEV = "cuda"


def _scores(rows, width, dtype, coarse, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, width, device=DEV, generator=g)
    if coarse:  # few distinct values: many ties with the k-th score
        x = (x * 4).round() / 4
    return x.to(dtype)


def _pages(rows, width, page_size, seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    npages = -(-width // page_size)
    perm = [
        torch.randperm(4 * npages, device=DEV, generator=g)[:npages]
        for _ in range(rows)
    ]
    return torch.stack(perm).to(torch.int32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize(
    "rows,width,k", [(6, 1024, 512), (96, 2300, 512), (4, 16384, 512), (2, 40000, 2048)]
)
def test_reference_selection_through_a_page_table(dtype, coarse, rows, width, k):
    x = _scores(rows, width, dtype, coarse)
    lens = torch.randint(1, width + 1, (rows,), device=DEV, dtype=torch.int32)
    lens[0] = width
    table = _pages(rows, width, 64)
    out = torch.full((rows, k), 7, dtype=torch.int32, device=DEV)
    raw = torch.full_like(out, 7)
    canonical_topk_(x, lens, out, table=table, page_size=64, out_raw=raw)
    for r, cols in enumerate(reference_topk(x, lens, k)):
        pad = [-1] * (k - len(cols))
        assert raw[r].tolist() == cols + pad
        slots = [int(table[r, c // 64]) * 64 + c % 64 for c in cols]
        assert out[r].tolist() == slots + pad


def test_ragged_rows_with_starts_and_offsets():
    x = _scores(5, 3000, torch.bfloat16, coarse=True)
    lens = torch.tensor([3000, 10, 0, 2000, 2990], device=DEV, dtype=torch.int32)
    starts = torch.tensor([0, 5, 7, 900, 10], device=DEV, dtype=torch.int32)
    offsets = torch.tensor([0, 100, 200, 300, 400], device=DEV, dtype=torch.int32)
    out = torch.empty(5, 128, dtype=torch.int32, device=DEV)
    canonical_topk_(x, lens, out, offsets=offsets, starts=starts)
    for r, cols in enumerate(reference_topk(x, lens, 128, starts)):
        want = [c + int(offsets[r]) for c in cols] + [-1] * (128 - len(cols))
        assert out[r].tolist() == want


def test_special_values():
    nan, inf = float("nan"), float("inf")
    x = torch.tensor([[0.0, -0.0, nan, inf, -inf, 1.0, -0.0, 0.0, -1.0]], device=DEV)
    out = torch.empty(1, 4, dtype=torch.int32, device=DEV)
    canonical_topk_(x, torch.tensor([9], device=DEV), out)
    # NaN, +inf, 1.0, then the lowest column of the zeros (-0.0 == +0.0).
    assert out.tolist() == [[0, 2, 3, 5]]


def test_same_bits_under_contention_and_in_a_cuda_graph():
    rows, width, k = 96, 16384, 512
    x = _scores(rows, width, torch.bfloat16, coarse=True)
    lens = torch.full((rows,), width, device=DEV, dtype=torch.int32)
    blocks = _pages(rows, width, 8)
    first = torch.empty(rows, k, dtype=torch.int32, device=DEV)
    canonical_topk_(x, lens, first, table=blocks, page_size=8)
    busy = torch.cuda.Stream()
    a = torch.randn(4096, 4096, device=DEV)
    out = torch.empty_like(first)
    for i in range(20):
        with torch.cuda.stream(busy):  # other work competing for the SMs
            for _ in range(i % 3):
                a = a @ a.T / 4096
        out.fill_(i)
        canonical_topk_(x, lens, out, table=blocks, page_size=8)
        assert torch.equal(out, first)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    out.fill_(-5)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        canonical_topk_(x, lens, out, table=blocks, page_size=8)  # warm-up
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        canonical_topk_(x, lens, out, table=blocks, page_size=8)
    out.fill_(-5)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)


def _sglang_kernels():
    try:
        from sglang.kernels.ops.attention.deep_select import topk_page_transform
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_bf16_small
    except ImportError:
        pytest.skip("SGLang kernels not installed")
    return topk_page_transform, topk_transform_bf16_small


@pytest.mark.parametrize("which", ["deep_select", "bf16_small"])
def test_same_set_as_the_replaced_kernel_without_ties(which):
    deep_select, bf16_small = _sglang_kernels()
    rows, width, k = 16, 8192, 512
    # Distinct bf16 scores: 8192 consecutive positive bit patterns, shuffled per row.
    bits = torch.arange(0x3000, 0x3000 + width, device=DEV, dtype=torch.int16)
    base = bits.view(torch.bfloat16)
    x = torch.stack([base[torch.randperm(width, device=DEV)] for _ in range(rows)])
    lens = torch.full((rows,), width, device=DEV, dtype=torch.int32)
    ident = torch.arange(width, device=DEV, dtype=torch.int32)[None].repeat(rows, 1)
    theirs = torch.empty(rows, k, dtype=torch.int32, device=DEV)
    if which == "deep_select":
        deep_select(x, k, page_table=ident, page_size=1, end=lens, output_idx=theirs)
    else:
        bf16_small(x, lens, ident, theirs, 1)
    ours = torch.empty_like(theirs)
    canonical_topk_(x, lens, ours)
    assert torch.equal(theirs.sort(dim=1).values, ours)
