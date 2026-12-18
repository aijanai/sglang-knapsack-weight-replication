# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-knapsack-weight-replication (plugin.py), same author.
"""SGLang general plugin: TP block replication ("knapsack").

SGLang runs general plugins in every process (server, scheduler/TP workers,
detokenizer), so the patches reach the TP workers. The plugin does nothing unless
one of its switches is set.
"""

import importlib
import logging

from sglang_knapsack_weight_replication import _envs

logger = logging.getLogger("sglang.knapsack")
_applied = False

# Switch -> patch module (under models/).
_FEATURES = (("SGLANG_KNAPSACK_DSV41_ATTN", "models.deepseek_v4"),)


def register() -> None:
    global _applied
    if _applied:
        return
    wanted = [patch for flag, patch in _FEATURES if _envs.get(flag)]
    if not wanted:
        return
    _applied = True
    for patch in wanted:
        importlib.import_module(f"sglang_knapsack_weight_replication.{patch}").apply()
    logger.info("sglang-knapsack-weight-replication applied: %s", ", ".join(wanted))
