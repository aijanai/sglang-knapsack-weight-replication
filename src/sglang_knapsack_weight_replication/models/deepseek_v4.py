# SPDX-License-Identifier: Apache-2.0
"""SGLANG_KNAPSACK_DSV41_ATTN: DeepSeek-V4.x keeps every decoder attention whole.

Each TP rank builds the attention with all heads and unsharded wq_b/wo_a/wo_b, so
its output is complete and the layer boundary owes no all-reduce after it; the MoE
stays tensor-parallel. The edits sit in constructors (`upstream/dsv41*/`), so they
are transplanted with a source-hash guard; checks of the serving layout are
HookRegistry hooks on the model constructor.
"""

import logging

from sglang_knapsack_weight_replication import (
    _envs,
    _transplant,
    rank_check,
    sorted_topk,
    topk_patch,
)
from sglang_knapsack_weight_replication._patching import HookPointMissing
from sglang_knapsack_weight_replication.upstream.dsv41 import manifest as v1_0_0
from sglang_knapsack_weight_replication.upstream.dsv41_v0523 import (
    manifest as v0_5_23,
)

FLAG = "SGLANG_KNAPSACK_DSV41_ATTN"
# One manifest per supported SGLang base, newest first.
MANIFESTS = (v1_0_0, v0_5_23)
MODEL = "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__"

logger = logging.getLogger("sglang.knapsack")


def unsupported_reasons() -> list[str]:
    """Serving layouts the replicated attention is not written for."""
    from sglang.srt.layers.moe import get_moe_a2a_backend, is_tbo_enabled
    from sglang.srt.runtime_context import get_exec, get_parallel, get_platform
    from sglang.srt.utils import is_cuda

    parallel = get_parallel()
    cuda = is_cuda()
    checks = {
        "a GPU other than CUDA": not cuda,
        # Its Triton FlashMLA and sparse decode autotune per rank (see README).
        "SM120 (Triton attention kernels autotune per rank)": cuda
        and get_platform().is_sm120,
        "attention data parallelism (--attn-dp-size, 0.5.x: --enable-dp-attention)": (
            parallel.attn_dp_size > 1
        ),
        "attention context parallelism": parallel.attn_cp_size > 1,
        "pipeline parallelism": parallel.pp_size > 1,
        "attention-TP input scattering": bool(
            getattr(parallel, "enable_attn_tp_input_scattered", False)
        ),
        "an all-to-all MoE backend (--moe-a2a-backend)": (
            not get_moe_a2a_backend().is_none()
        ),
        "two-batch overlap": is_tbo_enabled(),
        "the NVIDIA megakernel (--enable-nvidia-megakernel)": bool(
            getattr(get_exec(), "enable_nvidia_megakernel", False)
        ),
    }
    return [name for name, bad in checks.items() if bad]


def _check_layout(base: str, canonical: bool):
    def check(*args, **kwargs):
        reasons = unsupported_reasons()
        if reasons:
            raise NotImplementedError(
                f"{FLAG} is not supported with: {', '.join(reasons)}. "
                "Unset it, or serve with plain tensor parallelism."
            )
        from sglang.srt.runtime_context import get_parallel

        # The canonical top-k costs something, so only where ranks must agree.
        topk_patch.enabled = canonical and get_parallel().tp_size > 1
        # Here, not in apply(): SGLang sets up logging after loading plugins.
        logger.info(
            "%s: every decoder attention whole on each TP rank (SGLang base %s)%s",
            FLAG,
            base,
            "; canonical indexer top-k" if topk_patch.enabled else "",
        )

    return check


def _refuse(err: HookPointMissing):
    def refuse(*args, **kwargs):
        raise err

    return refuse


def apply() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    try:
        # From the installed files: SGLang swallows a plugin's exceptions, so a
        # mismatch here must also stop the model constructor (below).
        manifest = _transplant.pick(MANIFESTS, FLAG)
        _transplant.check_manifest(manifest, FLAG, imported=True)
    except HookPointMissing as err:
        HookRegistry.register(MODEL, _refuse(err), HookType.BEFORE)
        raise
    _transplant.apply_manifest(manifest, FLAG)
    canonical = _envs.get("SGLANG_KNAPSACK_CANONICAL_TOPK")
    HookRegistry.register(
        MODEL, _check_layout(manifest.BASE, canonical), HookType.BEFORE
    )
    if canonical:
        topk_patch.install()
    if _envs.get("SGLANG_KNAPSACK_SORT_TOPK"):
        HookRegistry.register(
            sorted_topk.TARGET, sorted_topk.around_attention_forward, HookType.AROUND
        )
    if _envs.get("SGLANG_KNAPSACK_CHECK_RANKS"):
        HookRegistry.register(
            rank_check.TARGET, rank_check.after_attention_forward, HookType.AFTER
        )
