# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-knapsack-weight-replication (_patching.py), same author.
"""Small helpers shared by the patches: fail loudly when a hook point moved."""


class HookPointMissing(RuntimeError):
    """The installed SGLang lacks, or changed, a symbol this package patches."""
