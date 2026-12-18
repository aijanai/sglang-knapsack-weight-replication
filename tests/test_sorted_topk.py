# SPDX-License-Identifier: Apache-2.0
"""The index sort keeps each row's valid prefix as a sorted set and leaves the rest."""

import pytest

torch = pytest.importorskip("torch")

from sglang_knapsack_weight_replication.sorted_topk import sort_rows  # noqa: E402


def test_sorts_only_the_valid_prefix():
    table = torch.tensor([[[7, 3, 5, -1]], [[2, 9, 4, 1]]], dtype=torch.int32)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    sort_rows(table, lengths)
    assert table.tolist() == [[[3, 5, 7, -1]], [[2, 9, 4, 1]]]


def test_two_orders_of_one_set_agree():
    g = torch.Generator().manual_seed(0)
    row = torch.randperm(1000, generator=g)[:64].to(torch.int32)
    a = row[torch.randperm(64, generator=g)].clone()[None]
    b = row[torch.randperm(64, generator=g)].clone()[None]
    n = torch.tensor([64])
    sort_rows(a, n)
    sort_rows(b, n)
    assert torch.equal(a, b)
