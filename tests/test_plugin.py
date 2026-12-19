# SPDX-License-Identifier: Apache-2.0
"""The entry point does nothing without a switch. No SGLang needed."""

import sys

from sglang_knapsack_weight_replication import _envs, plugin


def test_no_switch_no_patch(monkeypatch):
    monkeypatch.delenv("SGLANG_KNAPSACK_DSV41_ATTN", raising=False)
    monkeypatch.setattr(plugin, "_applied", False)
    before = set(sys.modules)
    plugin.register()
    assert not plugin._applied
    assert not any(m.startswith("sglang.") for m in set(sys.modules) - before)


def test_switch_applies_its_patch_once(monkeypatch):
    calls = []
    monkeypatch.setenv("SGLANG_KNAPSACK_DSV41_ATTN", "1")
    monkeypatch.setattr(plugin, "_applied", False)
    monkeypatch.setattr(
        plugin.importlib,
        "import_module",
        lambda name: type("M", (), {"apply": staticmethod(lambda: calls.append(name))}),
    )
    plugin.register()
    plugin.register()
    assert calls == ["sglang_knapsack_weight_replication.models.deepseek_v4"]


def test_switch_values(monkeypatch):
    for value, on in (("1", True), ("true", True), ("0", False), ("", False)):
        monkeypatch.setenv("SGLANG_KNAPSACK_DSV41_ATTN", value)
        assert _envs.get("SGLANG_KNAPSACK_DSV41_ATTN") is on


def test_canonical_topk_on_and_sort_off_by_default(monkeypatch):
    monkeypatch.delenv("SGLANG_KNAPSACK_CANONICAL_TOPK", raising=False)
    monkeypatch.delenv("SGLANG_KNAPSACK_SORT_TOPK", raising=False)
    assert _envs.get("SGLANG_KNAPSACK_CANONICAL_TOPK") is True
    assert _envs.get("SGLANG_KNAPSACK_SORT_TOPK") is False
    monkeypatch.setenv("SGLANG_KNAPSACK_CANONICAL_TOPK", "0")
    assert _envs.get("SGLANG_KNAPSACK_CANONICAL_TOPK") is False
