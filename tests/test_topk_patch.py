# SPDX-License-Identifier: Apache-2.0
"""The top-k wrappers: which names they swap, the refusal of a module that lacks
one, the fallback to the replaced kernel, and how each signature maps onto the
canonical top-k. Fake modules and a recorder, no SGLang or GPU needed."""

from types import ModuleType, SimpleNamespace

import pytest

from sglang_knapsack_weight_replication import topk_patch
from sglang_knapsack_weight_replication._patching import HookPointMissing

# Scores as the wrappers see them: only `is_cuda` is read before the dispatch.
SCORES = SimpleNamespace(is_cuda=False, shape=(2, 16))

SPARSE = "sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table"
INDEXER = "sglang.srt.layers.attention.dsv4.indexer"


def _module(name, **funcs):
    mod = ModuleType(name)
    for attr, fn in funcs.items():
        setattr(mod, attr, fn)
    return mod


def _original(name, calls):
    def fn(*args, **kwargs):
        calls.append((name, args, kwargs))

    fn.__name__ = name
    return fn


@pytest.fixture
def record(monkeypatch):
    """Canonical calls recorded instead of run, every input treated as supported."""
    calls = []
    monkeypatch.setattr(
        topk_patch, "canonical_topk_", lambda *a, **kw: calls.append((a, kw))
    )
    monkeypatch.setattr(topk_patch, "_supported", lambda scores: True)
    return calls


def _sparse_module(calls):
    names = (
        "topk_transform_paged_bf16",
        "topk_transform_paged_v2",
        "topk_transform_sparse",
        "topk_ragged",
        "topk_transform_ragged_v2",
    )
    mod = _module(SPARSE, **{n: _original(n, calls) for n in names})
    mod.select_prefill_table = object()  # not listed: left alone
    return mod


def test_swaps_the_listed_names_once():
    calls = []
    mod = _sparse_module(calls)
    other = mod.select_prefill_table
    first = topk_patch.patch_module(mod)
    assert sorted(first) == sorted(topk_patch.SITES[SPARSE][0])
    assert all(getattr(mod, n).knapsack_canonical for n in first)
    assert mod.select_prefill_table is other
    assert topk_patch.patch_module(mod) == []


def test_refuses_a_module_without_a_required_name():
    mod = _module(SPARSE, topk_ragged=lambda *a, **k: None)
    with pytest.raises(HookPointMissing, match="topk_transform_sparse"):
        topk_patch.patch_module(mod)


def test_disabled_or_off_cuda_runs_the_replaced_kernel(monkeypatch):
    calls = []
    mod = _sparse_module(calls)
    topk_patch.patch_module(mod)
    x = SCORES
    for enabled in (False, True):  # True: still a CPU tensor
        monkeypatch.setattr(topk_patch, "enabled", enabled)
        mod.topk_transform_sparse(x, "lens", "blocks", "out")
    assert [c[0] for c in calls] == ["topk_transform_sparse"] * 2


def test_signature_mapping(record):
    calls = []
    mod = _sparse_module(calls)
    topk_patch.patch_module(mod)
    x = SCORES
    mod.topk_transform_sparse(x, "vl", "blocks", "out")
    mod.topk_transform_paged_bf16(x, "lens", "table", "out", 64)
    mod.topk_transform_paged_v2(x, "lens", "table", "out", 64, "plan", "raw")
    mod.topk_transform_paged_v2(x, "lens", None, "out", 1, "plan")
    mod.topk_ragged(x, "lens", out="out", offsets="off")
    mod.topk_transform_ragged_v2(
        x, "lens", out_offsets="off", out_indices="out", row_starts="st"
    )
    indexer = _module(
        INDEXER,
        topk_transform_paged_bf16=_original("bf16", calls),
        topk_transform_paged_v2=_original("v2", calls),
        topk_transform_paged=_original("v1", calls),
    )
    topk_patch.patch_module(indexer)
    indexer.topk_transform_paged(x, "lens", "table", "out", 64, "raw")
    assert calls == []  # every call went to the canonical top-k
    got = [(a[1:], kw) for a, kw in record]
    assert got == [
        (("vl", "out"), {"table": "blocks", "page_size": 8}),
        (("lens", "out"), {"table": "table", "page_size": 64}),
        (("lens", "out"), {"table": "table", "page_size": 64, "out_raw": "raw"}),
        (("lens", "out"), {"table": None, "page_size": 1, "out_raw": None}),
        (("lens", "out"), {"offsets": "off"}),
        (("lens", "out"), {"offsets": "off", "starts": "st"}),
        (("lens", "out"), {"table": "table", "page_size": 64, "out_raw": "raw"}),
    ]


def test_page_transform_allocates_like_deep_select(record):
    torch = pytest.importorskip("torch")
    calls = []
    mod = _module(
        "sglang.srt.layers.attention.dsv4.v41_indexer.full_topk",
        topk_page_transform=_original("topk_page_transform", calls),
    )
    topk_patch.patch_module(mod)
    x = torch.zeros(3, 40)
    out = mod.topk_page_transform(x, 8, page_table="t", page_size=4)
    assert out.shape == (3, 8) and out.dtype == torch.int32
    ((args, kw),) = record
    assert args[1].tolist() == [40, 40, 40] and kw == {"table": "t", "page_size": 4}
    # A fill value other than -1 is not the canonical layout: the original runs.
    mod.topk_page_transform(x, 8, page_table="t", page_size=4, idx_oob_fill_value=0)
    assert [c[0] for c in calls] == ["topk_page_transform"]


def test_reference_ties_take_the_lowest_columns():
    torch = pytest.importorskip("torch")
    from sglang_knapsack_weight_replication.canonical_topk import reference_topk

    x = torch.tensor([[1.0, 3.0, 2.0, 2.0, -0.0, 2.0, 0.0]])
    assert reference_topk(x, torch.tensor([7]), 3) == [[1, 2, 3]]
    assert reference_topk(x, torch.tensor([7]), 6) == [[0, 1, 2, 3, 4, 5]]
    assert reference_topk(x, torch.tensor([2]), 6) == [[0, 1]]
