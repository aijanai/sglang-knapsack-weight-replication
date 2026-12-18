# sglang-knapsack-weight-replication

TP block replication ("knapsack") for SGLang. Under tensor parallelism (TP), every attention or MLP block is split across the GPUs and ends with an all-reduce, a collective that sums the partial outputs of all ranks. On slow links between GPUs (two DGX Stations joined by one network link, PCIe, Ethernet between nodes) those all-reduces dominate the decode step. Replication keeps chosen blocks whole on every TP rank: each rank holds the block's full weights and computes its full output for the same tokens, so the all-reduce after that block disappears, at the cost of the block's weights on every rank. The rest of the model stays tensor-parallel.

This is the SGLang counterpart of [vllm-knapsack-weight-replication](https://github.com/aijanai/vllm-knapsack-weight-replication) (method and measurements: vllm-project/vllm#66873). It is an SGLang general plugin: installed next to SGLang, it does nothing until one of its switches is set.

## Use

```bash
pip install sglang-knapsack-weight-replication       # inside the SGLang environment or image
export SGLANG_KNAPSACK_DSV41_ATTN=1                  # pick a switch (table below)
sglang serve --model-path deepseek-ai/DeepSeek-V4.1-Flash-1017 --tp 2 ...   # unchanged command
# or: python -m sglang.launch_server --model-path ... --tp 2 ...
```

SGLang discovers the plugin through the `sglang.srt.plugins` entry point and runs it in every process (server, TP workers, detokenizer). If `SGLANG_PLUGINS` is set, it must list `knapsack_weight_replication`. With the switch set, each TP worker logs `SGLANG_KNAPSACK_DSV41_ATTN: every decoder attention whole on each TP rank (SGLang base <commit>)` when it builds the model.

## Switches

All switches are environment variables read when SGLang starts. Write booleans as `0`/`1`.

| Variable | Values (default) | Effect |
| --- | --- | --- |
| `SGLANG_KNAPSACK_DSV41_ATTN` | `0`/`1` (`0`) | DeepSeek-V4 / V4.1 (`sglang/srt/models/deepseek_v4.py`): every decoder attention layer whole on each TP rank, all heads and unsharded `wq_b`, `wo_a`, `wo_b`; no all-reduce after it. The MoE stays tensor-parallel. Also applies to the MTP draft layers built by the same model code; DSpark draft layers stay tensor-parallel. |
| `SGLANG_KNAPSACK_SORT_TOPK` | `0`/`1` (`1`) | With a replication switch: sort each row's sparse attention indices before FlashMLA on decode and verify steps, so replicated ranks accumulate in the same order (see [Rank consistency](#rank-consistency)). `0` to measure what the sort costs. |
| `SGLANG_KNAPSACK_CHECK_RANKS` | `0`/`1` (`0`) | Debugging: after every replicated attention, compare its input and output (and once its weights) across the TP ranks (small all-gathers) and log what differs, per layer and forward mode. The startup warmup decode reads an uninitialized KV cache and differs by design. Use without CUDA graphs (SGLang 1.0: `--disable-decode-cuda-graph --disable-prefill-cuda-graph`). |

DeepSeek-V4 uses multi-query attention (one KV head), so the KV cache per rank is the same with and without replication; the cost is the other half of `wq_b`, `wo_a` and `wo_b` on every rank at TP2: about 59M parameters per layer (0.11 GiB in bf16, half that in FP8) for DeepSeek-V4.1-Flash, 4.4 GiB per rank in bf16 over its 40 layers, which come out of the KV cache budget.

`SGLANG_KNAPSACK_DSV41_ATTN` refuses to start (a `NotImplementedError` from the model constructor, naming the reason) with: attention data parallelism (`--attn-dp-size`, in 0.5.x `--enable-dp-attention`; it already runs the attention with one rank per batch), attention context parallelism, pipeline parallelism, attention-TP input scattering, an all-to-all MoE backend (`--moe-a2a-backend`), two-batch overlap, the NVIDIA megakernel (`--enable-nvidia-megakernel`), SM120 GPUs (their Triton attention kernels autotune per rank, see below) and non-CUDA platforms. Those layouts were not written for; plain TP2 between two GPUs or nodes is the target.

## How it works

- The SGLang changes for a feature are one commit on top of an SGLang release in a local SGLang clone. `tools/sync_pr.py` copies the edited files under `src/sglang_knapsack_weight_replication/upstream/<feature>/` and writes a manifest: each changed symbol (function, method, class attribute) with the hash of its source at the base release.
- When SGLang imports the module, the plugin checks every listed symbol against the installed source and replaces it in memory by the edited version, compiled in the module's own namespace (`_transplant.py`, from the vLLM package). Files on disk are never modified.
- If a symbol's source differs from the base, nothing is patched and `HookPointMissing` names it. SGLang logs and swallows exceptions raised by plugins, so the plugin also hooks the model constructor (`DeepseekV4ForCausalLM.__init__`) to raise that error there: the server stops while loading the model, never serves unpatched.
- Where a wrapper is enough the plugin uses SGLang's `HookRegistry` instead: the layout checks (a `BEFORE` hook on the model constructor), the index sort (an `AROUND` hook on `DeepseekV4AttnBackend.forward`) and the rank check (an `AFTER` hook on `MQALayer.forward`).

For DeepSeek-V4 the edit (`upstream/dsv41/`) changes five symbols:

| Symbol | Change |
| --- | --- |
| `deepseek_v4.knapsack_replicates_attention` (new) | Reads the switch; off at TP1. |
| `DeepseekV4DecoderLayerBase._build_self_attn` | Builds the attention inside a scope (a context variable) that asks for a replicated layer. |
| `MqaAttentionBase.__init__` | In that scope: attention-TP rank 0 of 1, so every head is local, `wq_b`/`wo_a`/`wo_b` use SGLang's `parallel_group="replicated"` (unsharded, loading the whole checkpoint tensor) and `wo_b` does not reduce. Marks the layer `knapsack_replicated`. |
| `deepseek_v4_boundary.stages` | The layer boundary of a replicated layer declares that the attention output owes no sum (`TransportRows.group=None`), so the next stage's input does not all-reduce it. |
| `deepseek_v4_boundary.AttentionTransport.__init__` | Accepts that declaration for a replicated layer. |

The rest of the model code is untouched: with the attention-TP size of the layer at 1, its own branches already skip the all-reduce and the padding of the query heads, as they do under attention data parallelism; the MoE input is already complete on every rank, so nothing is gathered before it.

## Rank consistency

Nothing re-syncs the ranks after a replicated layer, so they must compute the same bits; a difference would grow through the residual stream and could pick different experts on different ranks.

- Sampling: every SGLang TP rank samples on its own (`SGLANG_SYNC_TOKEN_IDS_ACROSS_TP` is off by default), from logits that the vocabulary-parallel LM head all-gathers, so every rank samples from the same logits with the same seed. Replication does not change that. `SGLANG_SYNC_TOKEN_IDS_ACROSS_TP=1` adds an all-reduce of the token ids if one wants a guard.
- Index order: the indexer top-k writes its selected indices in atomic arrival order, which differs between ranks, and the sparse attention accumulates in that order. `SGLANG_KNAPSACK_SORT_TOPK` (on) sorts them on decode and verify steps, the same fix as the parity check of sgl-nvidia-mega. Prefill steps are not sorted yet.
- Ties in the top-k set: which of several equal scores is kept can also depend on arrival order. The vLLM package replaces the top-k with a canonical one (vllm-project/vllm#67044); this package does not yet. SGLang's FlashInfer top-k has a deterministic mode (`--dsa-topk-backend flashinfer`, `SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1`) for the indexer paths that use it.
- Triton autotune: autotune times configs on each GPU and can pick different ones per rank (the vLLM package syncs it, vllm-project/vllm#66526). On SM90/SM100/SM103 the DeepSeek-V4 attention path runs FlashMLA, DeepGEMM and TileLang kernels with fixed configs; the only Triton autotuned kernels on that path are the SM120 Triton FlashMLA and the Triton sparse decode fallback, so SM120 is refused rather than ported now.

`SGLANG_KNAPSACK_CHECK_RANKS=1` measures what is left: it logs every replicated layer whose input, output or weights differ across ranks. On the H100 smoke below (6-layer cut, dummy weights, prefill and 31 decode steps of 4 requests) no layer differed after the startup warmup; that warmup decodes 256 rows over an uninitialized KV cache and differs by design. Real weights, long contexts and ties in the top-k are not covered yet.

## Compatibility

Supported bases: SGLang v1.0.0 (latest stable, `upstream/dsv41/`) and v0.5.23 (the base of the published DeepSeek-V4.1 two-Station recipe, `upstream/dsv41_v0523/`). The hooked symbols differ between them in `MqaAttentionBase.__init__` (the NPU MXFP8 `wo_a` call and comments) and `deepseek_v4_boundary.stages` (an import), so each base has its own copy and manifest, and the plugin picks the one whose base hashes the installed SGLang matches. On SGLang main of 2026-12-18 `MqaAttentionBase.__init__` already differs again: it is refused until a copy for that base is added.

| GPU | SGLang | What ran |
| --- | --- | --- |
| H100 SXM (sm_90), TP2 on one node | v1.0.0 (`lmsysorg/sglang:v1.0.0`) | unit tests; GPU smoke on a 6-layer, 32-expert bf16 cut of DeepSeek-V4.1-Flash-1017 with dummy weights: the replicated server starts, captures its decode CUDA graphs, generates, its ranks agree, and `--attn-dp-size 2` is refused |
| DGX Station GB300 (sm_103), 2 nodes | – | not yet: real weights, accuracy and benchmarks against plain TP2 and attention DP are phase 2 |

Not run yet: v0.5.23 (only its hashes are checked), real (FP8/FP4) checkpoints, MTP speculative decoding.

## Tests

```bash
pip install -e '.[test]'
pytest tests
```

Without SGLang (as in CI) only the SGLang-free tests run: transplant, manifests, switches. In the SGLang image the DeepSeek-V4 tests also run, on CPU: the attention built as TP rank 1 of 2 without a process group has every head, loads whole checkpoint tensors, runs no collective in its output projection, and its layer boundary owes no sum (23 passed in `lmsysorg/sglang:v1.0.0` on an H100 node).

`tests/gpu/smoke_dsv41.py` serves a model twice, plain TP and replicated, with the same greedy requests and compares them; `--tiny` cuts the config to 6 layers and 32 experts with dummy weights (a functional check: startup, CUDA graphs, ranks agree; dummy weights differ between the two layouts, so outputs are compared only with real weights), `--check-ranks` turns the rank check on and fails on any difference after startup.

```bash
python tests/gpu/smoke_dsv41.py --model <dir with config.json and tokenizer> --tiny --tp 2 --check-ranks --only replicated
```

## License

Apache-2.0, like SGLang. `_transplant.py`, `_patching.py`, `_envs.py`, `plugin.py`, `tools/sync_pr.py` and `tools/check_dist.py` are adapted from vllm-knapsack-weight-replication (same author, Apache-2.0); the files under `upstream/*/sglang/` are SGLang's (Apache-2.0) with the changes above.

## Releases

Not on PyPI yet. Pushing a GitHub release whose tag is `v<version>` (the `__version__` in `src/sglang_knapsack_weight_replication/__init__.py`) will publish the wheel through trusted publishing once it is configured on PyPI.
