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
| `SGLANG_KNAPSACK_CANONICAL_TOPK` | `0`/`1` (`1`) | With a replication switch at TP > 1: every DeepSeek-V4.1 sparse-indexer top-k (decode, verify and prefill) is computed in canonical form, the same set in the same order on every rank (see [Rank consistency](#rank-consistency)). `0` to measure what it costs. |
| `SGLANG_KNAPSACK_SORT_TOPK` | `0`/`1` (`0`) | The former fix, kept to compare: sort each row's sparse attention indices before every sparse attention layer on decode and verify steps. It fixes the order but not the ties, and costs a sort per layer. |
| `SGLANG_KNAPSACK_CHECK_RANKS` | `0`/`1` (`0`) | Debugging: after every replicated attention, compare its input and output (and once its weights) across the TP ranks (small all-gathers) and log what differs, per layer and forward mode. The startup warmup decode reads an uninitialized KV cache and differs by design. Use without CUDA graphs (SGLang 1.0: `--disable-decode-cuda-graph --disable-prefill-cuda-graph`). |

DeepSeek-V4 uses multi-query attention (one KV head), so the KV cache per rank is the same with and without replication; the cost is the other half of `wq_b`, `wo_a` and `wo_b` on every rank at TP2: about 59M parameters per layer (0.11 GiB in bf16, half that in FP8) for DeepSeek-V4.1-Flash, 4.4 GiB per rank in bf16 over its 40 layers, which come out of the KV cache budget.

`SGLANG_KNAPSACK_DSV41_ATTN` refuses to start (a `NotImplementedError` from the model constructor, naming the reason) with: attention data parallelism (`--attn-dp-size`, in 0.5.x `--enable-dp-attention`; it already runs the attention with one rank per batch), attention context parallelism, pipeline parallelism, attention-TP input scattering, an all-to-all MoE backend (`--moe-a2a-backend`), two-batch overlap, the NVIDIA megakernel (`--enable-nvidia-megakernel`), SM120 GPUs (their Triton attention kernels autotune per rank, see below) and non-CUDA platforms. Those layouts were not written for; plain TP2 between two GPUs or nodes is the target.

## How it works

- The SGLang changes for a feature are one commit on top of an SGLang release in a local SGLang clone. `tools/sync_pr.py` copies the edited files under `src/sglang_knapsack_weight_replication/upstream/<feature>/` and writes a manifest: each changed symbol (function, method, class attribute) with the hash of its source at the base release.
- When SGLang imports the module, the plugin checks every listed symbol against the installed source and replaces it in memory by the edited version, compiled in the module's own namespace (`_transplant.py`, from the vLLM package). Files on disk are never modified.
- If a symbol's source differs from the base, nothing is patched and `HookPointMissing` names it. SGLang logs and swallows exceptions raised by plugins, so the plugin also hooks the model constructor (`DeepseekV4ForCausalLM.__init__`) to raise that error there: the server stops while loading the model, never serves unpatched.
- Where a wrapper is enough the plugin uses SGLang's `HookRegistry` instead: the layout checks (a `BEFORE` hook on the model constructor), the former index sort (an `AROUND` hook on `DeepseekV4AttnBackend.forward`) and the rank check (an `AFTER` hook on `MQALayer.forward`).
- The canonical top-k swaps the top-k functions that the V4.1 indexer modules import by name (`topk_patch.py`): after each module is imported, its module-level name is replaced by a wrapper with the same signature (see below).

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
- Top-k order and ties: SGLang's indexer top-k kernels (DeepSelect, top-k v1/v2, the `topk_bf16_small` kernel of the candidate consumers) reserve output slots with atomics, so the order of the selected indices follows thread scheduling, and when several scores tie with the k-th one (frequent with the bf16 index logits of SM100) so does the set. The sparse attention accumulates over the indices in that order. With `SGLANG_KNAPSACK_SORT_TOPK=0` and the rank check on, the GB300 pair (v0.5.23, DSPARK verify) showed replicated ranks diverging exactly at the layers that run a top-k: layer 2 (the first ratio-2 index source), layer 20 (the first ratio-1 layer, the candidate source) and layer 24 (the first candidate consumer, which selects among the source's blocks with `topk_bf16_small` on bf16 sparse logits, in decode, verify and prefill alike; its warps take their output slots in arrival order, so the order changes almost every call).
- Run to run on one H100, same bf16 input, 200 calls each (`tools/bench_canonical_topk.py --probe`): `topk_bf16_small` changed its order on every call and its set on 97-100% of them (rows of 2048 and more); DeepSelect was stable on short rows in buffers of their own size, but in a buffer sized for a 1M context with 6 rows (the c1 verify step) it takes its cluster kernel and changed its order on every call, and on 131072-long rows it changed its set too (also with `sorted_index`); top-k v2 (fp32) changed its order on every call. That is consistent with the pair (not checked step by step there): layer 2 on about 43% of the steps, as the cluster kernel would on the c1 steps and not on the c16 ones (96 rows, single-CTA kernel); layer 24, `topk_bf16_small`, on 93%; prefill, whose many rows keep DeepSelect on its single-CTA kernel, only from layer 24.
- `SGLANG_KNAPSACK_CANONICAL_TOPK` (on) replaces every one of those top-k calls with one Triton kernel whose output depends only on the scores: the columns above the k-th score, then the lowest columns tied with it, in ascending column order, written through the caller's page table or offsets. It is the rule of the vLLM package's canonical top-k (vllm-project/vllm#67044): -0.0 equals +0.0, NaN ranks above +inf. One launch per call, one program per row (an exact radix select over the 16-bit bf16 or 32-bit fp32 key, then an ordered write), no host synchronization, so it is captured in the decode CUDA graphs. In V4.1-Flash only the 8 index-source layers (2, 8, 14, 20, 24, 28, 32, 36) run a top-k; the layers in between reuse it, so the former sort before each of the 38 sparse layers is gone.

| Function swapped | Kernel it replaced | Where (V4.1-Flash, SM100 unless noted) |
| --- | --- | --- |
| `topk_transform_paged_bf16` | DeepSelect (bf16) | full top-k on decode and verify: layers 2, 8, 14, and the candidate source 20 |
| `topk_transform_paged_v2`, `topk_transform_paged` | top-k v2 / v1 (fp32) | the same with fp32 logits (not SM100); the candidate source's block top-k |
| `topk_transform_sparse` | `topk_bf16_small` | candidate consumers 24, 28, 32, 36, on decode, verify and prefill |
| `topk_ragged`, `topk_transform_ragged_v2` | DeepSelect / top-k v2 | prefill full top-k and the candidate source's prefill blocks |
| `topk_page_transform` | DeepSelect | decode full top-k without DeepGEMM (Hopper) |

Cost, kernels timed in CUDA graphs on an H100 SXM (`lmsysorg/sglang:v1.0.0`, `tools/bench_canonical_topk.py`), V4.1-Flash shapes (top-512, candidate source 2048 blocks of 8), per 40-layer decode step: 3 ratio-2 full top-k, 1 ratio-1 full top-k plus its block top-k, 4 consumer top-k. Logit buffers sized for a 1M context, as the decode CUDA graphs size them for `--context-length 1048576`:

| Context | Rows (verify 1x6 / 16x6) | Canonical | SGLang's kernels | Difference | Former sort (38 layers) |
| --- | --- | --- | --- | --- | --- |
| 2K | 6 / 96 | 39 / 41 us | 35 / 26 us | +4 / +15 us | 1093 / 1269 us |
| 8K | 6 / 96 | 88 / 89 us | 36 / 31 us | +52 / +59 us | same |
| 16K | 6 / 96 | 156 / 158 us | 40 / 38 us | +116 / +120 us | same |
| 32K (buffers 32K) | 6 / 96 | 213 / 215 us | 41 / 47 us | +171 / +167 us | same |
| 128K (buffers 128K) | 6 / 96 | 552 / 557 us | 47 / 78 us | +504 / +479 us | same |

One program per row reads the row three times (two radix passes and the write), so its cost grows with the context where SGLang's kernels stay flat; it stays far below the former per-layer sort up to about 128K. Prefill (one 2048-row chunk, one call per index-source layer): 11 us against 12 at 2K, 67 against 25 at 16K.

Not covered: the Hopper candidate path (`dense_blocks.py`: `candidate_topk`, `topk_among_blocks`, `torch.topk` in its torch fallbacks), the fused LiteTopK prefill (`SGLANG_OPT_USE_PREFILL_LITE_TOPK`, off by default), and the ratio-4 indexer of DeepSeek-V4 (not V4.1), which goes through `topk_transform_paged_v2` / `topk_transform_paged` in `indexer.py` (swapped) but also through FlashInfer and torch variants (not swapped).
- Triton autotune: autotune times configs on each GPU and can pick different ones per rank (the vLLM package syncs it, vllm-project/vllm#66526). On SM90/SM100/SM103 the DeepSeek-V4 attention path runs FlashMLA, DeepGEMM and TileLang kernels with fixed configs; the only Triton autotuned kernels on that path are the SM120 Triton FlashMLA and the Triton sparse decode fallback, so SM120 is refused rather than ported now.

`SGLANG_KNAPSACK_CHECK_RANKS=1` measures what is left: it logs every replicated layer whose input, output or weights differ across ranks. On the H100 smoke below (6-layer cut, dummy weights, prefill and 31 decode steps of 4 requests) no layer differed after the startup warmup; that warmup decodes 256 rows over an uninitialized KV cache and differs by design. Real weights, long contexts and ties in the top-k are not covered yet.

## Compatibility

Supported bases: SGLang v1.0.0 (latest stable, `upstream/dsv41/`) and v0.5.23 (the base of the published DeepSeek-V4.1 two-Station recipe, `upstream/dsv41_v0523/`). The hooked symbols differ between them in `MqaAttentionBase.__init__` (the NPU MXFP8 `wo_a` call and comments) and `deepseek_v4_boundary.stages` (an import), so each base has its own copy and manifest, and the plugin picks the one whose base hashes the installed SGLang matches. On SGLang main of 2026-12-18 `MqaAttentionBase.__init__` already differs again: it is refused until a copy for that base is added.

| GPU | SGLang | What ran |
| --- | --- | --- |
| H100 SXM (sm_90), TP2 on one node | v1.0.0 (`lmsysorg/sglang:v1.0.0`) | unit tests (with the canonical top-k on the GPU); GPU smoke on a 6-layer, 32-expert bf16 cut of DeepSeek-V4.1-Flash-1017 with dummy weights: the replicated server starts, captures its decode CUDA graphs, generates, its ranks agree, and `--attn-dp-size 2` is refused |
| DGX Station GB300 (sm_103), 2 nodes | v0.5.23 (`lmsysorg/sglang:v0.5.23`) | DeepSeek-V4.1-Flash-1017 FP4+FP8, DSPARK block 5, TP2 across the two nodes (2026-12-18): with the former sort c16 +3.8% over plain TP2 and c1 -7.7% per user, without it c1 +7.8%; the rank check without the sort found the divergence at layers 2, 20 and 24 (Rank consistency). The canonical top-k has not run there yet |

Not run yet on H100: v0.5.23 (only its hashes and the top-k names are checked), real (FP8/FP4) checkpoints, MTP speculative decoding.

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
