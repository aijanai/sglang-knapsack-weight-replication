# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.x attention under SGLANG_KNAPSACK_DSV41_ATTN, built as TP rank 1 of 2
without a process group (SGLang's logical groups): every head, whole checkpoint
tensors, no all-reduce, and a layer boundary that owes no sum. Needs SGLang at a
supported base (skipped otherwise); runs on CPU."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

sglang = pytest.importorskip("sglang.srt.models.deepseek_v4")

import torch  # noqa: E402
from torch import nn  # noqa: E402

from sglang_knapsack_weight_replication import _transplant  # noqa: E402
from sglang_knapsack_weight_replication._patching import HookPointMissing  # noqa: E402
from sglang_knapsack_weight_replication.models import deepseek_v4 as patch_dsv4  # noqa: E402

try:
    _MANIFEST = _transplant.pick(patch_dsv4.MANIFESTS, patch_dsv4.FLAG)
    _transplant.check_manifest(_MANIFEST, patch_dsv4.FLAG, imported=True)
    _transplant.apply_manifest(_MANIFEST, patch_dsv4.FLAG)
except HookPointMissing as err:  # pragma: no cover - other SGLang versions
    pytest.skip(str(err), allow_module_level=True)

import sglang.srt.layers.linear as linear  # noqa: E402
import sglang.srt.models.deepseek_v4 as dsv4  # noqa: E402
import sglang.srt.models.deepseek_v4_boundary as boundary  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402

HEADS, GROUPS, HEAD_DIM, Q_LORA, O_LORA, HIDDEN = 8, 4, 128, 32, 16, 64
TP = SimpleNamespace(
    tp_size=2,
    tp_rank=1,
    attn_tp_size=2,
    attn_tp_rank=1,
    attn_tp_group=None,
    tp_group=None,
    attn_cp_size=1,
    attn_dp_size=1,
)


class _Stub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


def _config():
    return SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=HIDDEN,
        qk_rope_head_dim=64,
        head_dim=HEAD_DIM,
        num_attention_heads=HEADS,
        num_key_value_heads=1,
        o_groups=GROUPS,
        q_lora_rank=Q_LORA,
        o_lora_rank=O_LORA,
        rms_norm_eps=1e-6,
        compress_ratios=[0, 0],
        q_head_norm=True,
        rope_theta=10_000,
        compress_rope_theta=160_000,
        max_position_embeddings=128,
        rope_scaling=None,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
    )


def _build(monkeypatch, replicate: bool):
    monkeypatch.setenv("SGLANG_KNAPSACK_DSV41_ATTN", "1" if replicate else "0")
    device = SimpleNamespace(device=torch.device("cpu"))
    exec_ = SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend="flashmla"))
    with (
        envs.SGLANG_OPT_FUSE_WQA_WKV.override(False),
        envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
        patch.object(dsv4, "_is_hip", False),
        patch.object(dsv4, "_is_npu", False),
        patch.object(dsv4, "get_parallel", return_value=TP),
        patch.object(linear, "get_parallel", return_value=TP),
        patch.object(dsv4, "get_device", return_value=device),
        patch.object(dsv4, "get_exec", return_value=exec_),
        patch.object(dsv4, "get_rope_wrapper", side_effect=lambda *a, **k: _Stub()),
        patch.object(dsv4, "RadixAttention", _Stub),
    ):
        return dsv4.DeepseekV4DecoderLayerBase._build_self_attn(
            None,
            config=_config(),
            layer_id=0,
            quant_config=None,
            prefix="model.layers.0.self_attn",
            alt_streams=None,
            compress_ratio_override=None,
        )


def test_sharded_without_the_switch(monkeypatch):
    attn = _build(monkeypatch, replicate=False)
    assert not attn.knapsack_replicated
    assert (attn.attn_tp_rank, attn.attn_tp_size) == (1, 2)
    assert attn.n_local_heads == HEADS // 2
    assert attn.wq_b.weight.shape == (HEADS // 2 * HEAD_DIM, Q_LORA)
    assert attn.wo_b.weight.shape == (HIDDEN, GROUPS // 2 * O_LORA)


def test_replicated_attention_holds_every_head(monkeypatch):
    attn = _build(monkeypatch, replicate=True)
    assert attn.knapsack_replicated
    assert (attn.attn_tp_rank, attn.attn_tp_size) == (0, 1)
    assert (attn.n_local_heads, attn.n_local_groups) == (HEADS, GROUPS)
    assert attn.wq_b.weight.shape == (HEADS * HEAD_DIM, Q_LORA)
    assert attn.wo_a.weight.shape == (GROUPS * O_LORA, HEADS * HEAD_DIM // GROUPS)
    assert attn.wo_b.weight.shape == (HIDDEN, GROUPS * O_LORA)
    assert not attn.wo_b.reduce_results
    assert attn._local_attn_sink() is attn.attn_sink


def test_replicated_attention_loads_whole_checkpoint_tensors(monkeypatch):
    """Rank 1 of 2 loads the full tensors, not its half."""
    attn = _build(monkeypatch, replicate=True)
    for name in ("wq_b", "wo_a", "wo_b"):
        param = getattr(attn, name).weight
        full = torch.randn(param.shape, dtype=param.dtype)
        param.weight_loader(param, full)
        torch.testing.assert_close(param.data, full, rtol=0, atol=0)


def test_replicated_attention_output_needs_no_all_reduce(monkeypatch):
    attn = _build(monkeypatch, replicate=True)
    with torch.no_grad():
        attn.wo_b.weight.copy_(torch.randn_like(attn.wo_b.weight))

    def collective(*args, **kwargs):
        raise AssertionError("a replicated attention ran a collective")

    o = torch.randn(3, GROUPS * O_LORA, dtype=attn.wo_b.weight.dtype)
    with (
        patch.object(dsv4, "get_parallel", return_value=TP),
        patch.object(linear, "get_parallel", return_value=TP),
        patch.object(dsv4, "attn_tp_all_reduce", collective),
        patch.object(linear, "tensor_model_parallel_all_reduce", collective),
    ):
        out = attn._project_wo_b(o, defer_all_reduce=True)
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, o @ attn.wo_b.weight.T)


def _boundary_layer(replicated: bool):
    attn = SimpleNamespace(knapsack_replicated=replicated, attn_tp_size=1)
    return SimpleNamespace(
        self_attn=attn,
        boundary_pre_from_prev=False,
        boundary_mhc_fusions=False,
        use_fused_mhc_post_pre=False,
        _bind_attention_transport=None,
        _bind_moe_transport=None,
    )


@pytest.mark.parametrize("replicated", [False, True])
def test_boundary_owes_no_sum_after_a_replicated_attention(replicated):
    tp = SimpleNamespace(**{**vars(TP), "attn_dp_size": 1})
    with (
        patch.object(boundary, "get_parallel", return_value=tp),
        patch("sglang.srt.layers.layer_boundary.layout.get_parallel", return_value=tp),
        patch.object(
            boundary,
            "get_moe_a2a_backend",
            return_value=SimpleNamespace(is_none=lambda: True),
        ),
    ):
        layer = _boundary_layer(replicated)
        attn_decl, _ = boundary.stages(_config(), 0, layer=layer)
    rows = attn_decl.row_transport.rows
    owed = {r.group for r in rows.values()}
    assert owed == ({None} if replicated else {boundary.SumGroup.ATTN_TP})
    variant = next(iter(rows))
    hidden = torch.zeros(2, HIDDEN)
    transport = boundary.AttentionTransport(layer, hidden, None, None, rows[variant])
    assert transport.prepare_output(hidden) is hidden


def test_mismatched_sglang_is_refused_at_model_construction(monkeypatch):
    """SGLang swallows plugin exceptions, so the refusal also lands on the model
    constructor."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    bad = SimpleNamespace(
        BASE="0" * 10,
        ENTRIES=[
            {
                "module": "sglang.srt.models.deepseek_v4",
                "symbols": {"MqaAttentionBase.__init__": "0" * 16},
            }
        ],
    )
    registered = []
    monkeypatch.setattr(patch_dsv4, "MANIFESTS", (bad,))
    monkeypatch.setattr(HookRegistry, "register", lambda *a, **k: registered.append(a))
    with pytest.raises(HookPointMissing, match="MqaAttentionBase.__init__"):
        patch_dsv4.apply()
    ((target, hook, kind),) = registered
    assert target == patch_dsv4.MODEL and kind is HookType.BEFORE
    with pytest.raises(HookPointMissing):
        hook()


def test_unsupported_layout_is_refused(monkeypatch):
    monkeypatch.setattr(
        patch_dsv4, "unsupported_reasons", lambda: ["two-batch overlap"]
    )
    with pytest.raises(NotImplementedError, match="two-batch overlap"):
        patch_dsv4._check_layout("base", False)()
    monkeypatch.setattr(patch_dsv4, "unsupported_reasons", lambda: [])
    patch_dsv4._check_layout("base", False)()


def test_canonical_topk_turned_on_at_tp2_only(monkeypatch):
    import sglang.srt.runtime_context as runtime_context

    from sglang_knapsack_weight_replication import topk_patch

    monkeypatch.setattr(patch_dsv4, "unsupported_reasons", lambda: [])
    monkeypatch.setattr(topk_patch, "enabled", False)
    for tp, canonical, on in ((2, True, True), (1, True, False), (2, False, False)):
        layout = SimpleNamespace(tp_size=tp)
        monkeypatch.setattr(runtime_context, "get_parallel", lambda: layout)
        patch_dsv4._check_layout("base", canonical)()
        assert topk_patch.enabled is on
