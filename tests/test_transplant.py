# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-knapsack-weight-replication (tests/test_transplant.py).
"""The transplant installs edited symbols only on the SGLang base they were written
for. These tests need no SGLang."""

import importlib
import sys
import types

import pytest

from sglang_knapsack_weight_replication import _transplant
from sglang_knapsack_weight_replication._patching import HookPointMissing


def test_mismatched_sglang_is_refused(tmp_path, monkeypatch):
    """A module whose source differs from the PR base is left untouched."""
    src = tmp_path / "fake_sglang_mod.py"
    src.write_text("def f():\n    return 'installed'\n")
    pr = tmp_path / "pr.py"
    pr.write_text("def f():\n    return 'pr'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("fake_sglang_mod")
    entry = {"module": "fake_sglang_mod", "file": str(pr), "symbols": {"f": "0" * 16}}
    with pytest.raises(HookPointMissing, match="differs from the supported base"):
        _transplant.transplant(mod, entry, "TEST")
    assert mod.f() == "installed"
    base_hash = _transplant.symbol_sources(src.read_text())["f"][1]
    entry["symbols"]["f"] = base_hash
    _transplant.transplant(mod, entry, "TEST")
    assert mod.f() == "pr"
    sys.modules.pop("fake_sglang_mod", None)


def test_super_and_methods(tmp_path, monkeypatch):
    src = tmp_path / "fake_cls_mod.py"
    src.write_text(
        "class A:\n    def g(self):\n        return 1\n"
        "class B(A):\n    def g(self):\n        return super().g()\n"
    )
    pr = tmp_path / "pr_cls.py"
    pr.write_text(
        "class A:\n    def g(self):\n        return 1\n"
        "class B(A):\n    def g(self):\n        return super().g() + 10\n"
        "    flag = True\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("fake_cls_mod")
    base = _transplant.symbol_sources(src.read_text())
    entry = {
        "module": "fake_cls_mod",
        "file": str(pr),
        "symbols": {"B.g": base["B.g"][1], "B.flag": None},
    }
    _transplant.transplant(mod, entry, "TEST")
    assert mod.B().g() == 11 and mod.B.flag is True
    sys.modules.pop("fake_cls_mod", None)


def test_after_import_hook(tmp_path, monkeypatch):
    (tmp_path / "late_mod.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = []
    _transplant.after_import("late_mod", lambda m: seen.append(m.X))
    assert seen == []
    importlib.import_module("late_mod")
    assert seen == [1]
    sys.modules.pop("late_mod", None)
    _transplant._finder.after.pop("late_mod")


def test_pick_takes_the_manifest_of_the_installed_base(tmp_path, monkeypatch):
    (tmp_path / "picked_pkg").mkdir()
    (tmp_path / "picked_pkg" / "__init__.py").write_text("")
    src = "def f():\n    return 'installed'\n"
    (tmp_path / "picked_pkg" / "mod.py").write_text(src)
    monkeypatch.syspath_prepend(str(tmp_path))

    def manifest(base_hash):
        m = types.ModuleType("m")
        m.ENTRIES = [{"module": "picked_pkg.mod", "symbols": {"f": base_hash}}]
        return m

    other, installed = (
        manifest("0" * 16),
        manifest(_transplant.symbol_sources(src)["f"][1]),
    )
    assert _transplant.pick((other, installed), "TEST") is installed
    assert _transplant.pick((installed, other), "TEST") is installed
    assert _transplant.pick((other, manifest("1" * 16)), "TEST") is other
    sys.modules.pop("picked_pkg", None)


def test_future_annotations_and_new_helpers(tmp_path, monkeypatch):
    """A new top-level helper and a changed method that uses it, in a module with
    `from __future__ import annotations` (as SGLang's deepseek_v4.py)."""
    base = (
        "from __future__ import annotations\n\n"
        "class A:\n    def f(self) -> X:\n        return 1\n"
    )
    edited = (
        "from __future__ import annotations\nimport os\n\n"
        "def helper() -> Y:\n    return os.sep\n\n"
        "class A:\n    def f(self) -> X:\n        return helper()\n"
    )
    (tmp_path / "fut_mod.py").write_text(base)
    pr = tmp_path / "fut_pr.py"
    pr.write_text(edited)
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("fut_mod")
    entry = {
        "module": "fut_mod",
        "file": str(pr),
        "symbols": {
            "helper": None,
            "A.f": _transplant.symbol_sources(base)["A.f"][1],
        },
    }
    _transplant.transplant(mod, entry, "TEST")
    import os

    assert mod.A().f() == os.sep
    sys.modules.pop("fut_mod", None)
