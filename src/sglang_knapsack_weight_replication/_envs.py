# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-knapsack-weight-replication (_envs.py), same author.
"""The switches, read from the environment when SGLang starts."""

import os
from collections.abc import Callable
from typing import Any


def _flag(name: str) -> Callable[[], bool]:
    return lambda: os.getenv(name, "0").strip().lower() in ("1", "true")


FLAGS: dict[str, Callable[[], Any]] = {
    # DeepSeek-V4.x keeps every decoder attention whole on each TP rank (all heads,
    # no all-reduce after it); the MoE stays tensor-parallel.
    "SGLANG_KNAPSACK_DSV41_ATTN": _flag("SGLANG_KNAPSACK_DSV41_ATTN"),
    # With a replication switch: sort the sparse attention indices so replicated
    # ranks accumulate in the same order (on by default; 0 to measure its cost).
    "SGLANG_KNAPSACK_SORT_TOPK": lambda: (
        os.getenv("SGLANG_KNAPSACK_SORT_TOPK", "1").strip().lower() in ("1", "true")
    ),
    # Debugging: log replicated layers whose output differs across TP ranks.
    "SGLANG_KNAPSACK_CHECK_RANKS": _flag("SGLANG_KNAPSACK_CHECK_RANKS"),
}


def get(name: str) -> Any:
    return FLAGS[name]()
