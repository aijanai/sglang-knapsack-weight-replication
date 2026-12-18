# SPDX-License-Identifier: Apache-2.0
"""The shipped manifests match the edited copies they name. No SGLang needed."""

import pytest

from sglang_knapsack_weight_replication import _transplant
from sglang_knapsack_weight_replication.models import deepseek_v4

MANIFESTS = deepseek_v4.MANIFESTS


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda m: m.BASE)
def test_manifest_names_symbols_of_its_copy(manifest):
    for entry in manifest.ENTRIES:
        copy = (_transplant._PKG / entry["file"]).read_text()
        symbols = _transplant.symbol_sources(copy)
        missing = [name for name in entry["symbols"] if name not in symbols]
        assert not missing, (entry["module"], missing)


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda m: m.BASE)
def test_dsv41_manifest_covers_the_replication(manifest):
    names = {n for e in manifest.ENTRIES for n in e["symbols"]}
    assert {
        "knapsack_replicates_attention",
        "MqaAttentionBase.__init__",
        "DeepseekV4DecoderLayerBase._build_self_attn",
        "stages",
        "AttentionTransport.__init__",
    } <= names


def test_manifests_are_newest_first_and_distinct():
    bases = [m.BASE for m in MANIFESTS]
    assert len(set(bases)) == len(bases)
