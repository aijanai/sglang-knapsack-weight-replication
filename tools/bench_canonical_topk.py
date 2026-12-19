# SPDX-License-Identifier: Apache-2.0
"""Kernel cost of the canonical top-k against the kernels it replaces, in CUDA graphs.

For DeepSeek-V4.1-Flash shapes (index_topk 512, candidate blocks 2048 x 8): one
decode/verify step runs the full top-k at layers 2, 8, 14 (ratio 2) and 20 (ratio
1, the candidate source, plus its block top-k) and the consumer top-k at layers
24, 28, 32, 36; the former per-layer sort ran before every one of the 38 sparse
layers. Prints microseconds per call and per 40-layer step.

    python tools/bench_canonical_topk.py [--rows 6 96] [--ctx 2048 32768 131072]

Run inside an SGLang image to time SGLang's own kernels (DeepSelect, top-k v2,
topk_bf16_small); without SGLang only the canonical top-k and the sorts are timed.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sglang_knapsack_weight_replication.canonical_topk import (  # noqa: E402
    canonical_topk_,
)
from sglang_knapsack_weight_replication.sorted_topk import sort_rows  # noqa: E402

TOPK, BLOCKS, BLOCK, PAGE = 512, 2048, 8, 64


def graph_us(fn, reps=50, iters=20) -> float:
    """Median microseconds of one fn() call, replayed from a CUDA graph of `reps`."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / reps)
    return sorted(times)[len(times) // 2]


def triton_sort_rows():
    """The vLLM package's one-launch sort (sorted_topk.py there), for reference."""
    import triton
    import triton.language as tl

    @triton.jit
    def k(buf, stride, K: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, B)
        x = tl.load(buf + row * stride + offs, mask=offs < K, other=-1)
        x = tl.where(x < 0, 2147483647, x)
        x = tl.sort(x)
        x = tl.where(x == 2147483647, -1, x)
        tl.store(buf + row * stride + offs, x, mask=offs < K)

    return lambda t: k[(t.shape[0],)](t, t.stride(0), K=t.shape[1], B=1024)


def sglang_kernels():
    try:
        from sglang.kernels.ops.attention.deep_select import topk_page_transform
        from sglang.kernels.ops.attention.dsv4.topk import (
            plan_topk_v2,
            topk_transform_bf16_small,
            topk_transform_paged_v2,
        )
    except ImportError:
        return None
    return (
        topk_page_transform,
        topk_transform_bf16_small,
        plan_topk_v2,
        (topk_transform_paged_v2),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=[6, 96])
    p.add_argument("--ctx", type=int, nargs="+", default=[2048, 32768, 131072])
    p.add_argument("--prefill-rows", type=int, nargs="+", default=[2048, 8192])
    p.add_argument(
        "--buffer-ctx",
        type=int,
        default=0,
        help="logits buffers sized for this context (as CUDA graphs size them for "
        "--context-length) while rows hold --ctx; 0: the same as --ctx",
    )
    p.add_argument("--probe", action="store_true", help="run-to-run variation only")
    args = p.parse_args()
    if args.probe:
        probe()
        return
    dev = "cuda"
    torch.manual_seed(0)
    sgl = sglang_kernels()
    tsort = triton_sort_rows()
    print(torch.cuda.get_device_name(), "SGLang kernels:", sgl is not None)
    hdr = f"{'case':44s} {'canon':>8s} {'sglang':>8s} {'delta':>8s}"

    def table(rows, width):
        pages = -(-width // PAGE)
        t = torch.randperm(pages * 4, device=dev)[:pages].to(torch.int32)
        return t[None].expand(rows, pages).contiguous()

    for rows in args.rows:
        sort_tab = torch.randint(0, 1 << 20, (rows, TOPK), device=dev).int()
        slen = torch.full((rows,), TOPK, device=dev)
        old_sort = graph_us(lambda: sort_rows(sort_tab, slen))
        one_sort = graph_us(lambda: tsort(sort_tab))
        print(
            f"\nrows={rows}: former sort (5 launches) {old_sort:.1f} us/layer, "
            f"x38 = {38 * old_sort:.0f} us/step; one-launch sort {one_sort:.1f}"
        )
        print(hdr)
        for ctx in args.ctx:
            step = {}
            # Full top-k, bf16 logits as on SM100: ratio 2 (x3 layers), ratio 1 (x1).
            for ratio, times in ((2, 3), (1, 1)):
                width = max(ctx, args.buffer_ctx) // ratio
                logits = torch.randn(rows, width, device=dev).bfloat16()
                lens = torch.full((rows,), ctx // ratio, device=dev, dtype=torch.int32)
                tab = table(rows, width)
                out = torch.empty(rows, TOPK, device=dev, dtype=torch.int32)
                c = graph_us(
                    lambda: canonical_topk_(
                        logits, lens, out, table=tab, page_size=PAGE
                    )
                )
                o = float("nan")
                if sgl:
                    o = graph_us(
                        lambda: sgl[0](
                            logits,
                            TOPK,
                            page_table=tab,
                            page_size=PAGE,
                            end=lens,
                            output_idx=out,
                        )
                    )
                step[f"full r{ratio}"] = (times, c, o)
            # The source's block top-k: fp32 block maxima, 2048 of ceil(width / 8).
            nb = -(-ctx // BLOCK)
            keys = torch.randn(rows, -(-nb // 4) * 4, device=dev)
            nbl = torch.full((rows,), nb, device=dev, dtype=torch.int32)
            bout = torch.empty(rows, BLOCKS, device=dev, dtype=torch.int32)
            c = graph_us(lambda: canonical_topk_(keys, nbl, bout))
            o = float("nan")
            if sgl:
                plan = sgl[2](nbl)
                o = graph_us(lambda: sgl[3](keys, nbl, None, bout, 1, plan))
            step["blocks"] = (1, c, o)
            # Consumers: bf16 sparse logits [rows, 2048 x 8], the published blocks.
            width = BLOCKS * BLOCK
            valid = min(ctx, width)
            logits = torch.randn(rows, width, device=dev).bfloat16()
            vl = torch.full((rows,), valid, device=dev, dtype=torch.int32)
            blk = torch.randperm(BLOCKS * 4, device=dev)[:BLOCKS].int()
            blk = blk[None].expand(rows, BLOCKS).contiguous()
            out = torch.empty(rows, TOPK, device=dev, dtype=torch.int32)
            c = graph_us(
                lambda: canonical_topk_(logits, vl, out, table=blk, page_size=8)
            )
            o = float("nan")
            if sgl:
                o = graph_us(lambda: sgl[1](logits, vl, blk, out, 8))
            step["consumer"] = (4, c, o)
            total_c = sum(n * c for n, c, _ in step.values())
            total_o = sum(n * o for n, _, o in step.values())
            for name, (n, c, o) in step.items():
                print(
                    f"  ctx={ctx:<7d} {name:10s} x{n}{'':17s} {c:8.1f} {o:8.1f} "
                    f"{c - o:8.1f}"
                )
            print(
                f"  ctx={ctx:<7d} per 40-layer step{'':14s} {total_c:8.1f} "
                f"{total_o:8.1f} {total_c - total_o:8.1f}"
            )

    # Prefill: ragged rows of request-local scores (one request of ctx tokens).
    print("\nprefill (one chunk, one call per source/consumer layer)")
    for rows in args.prefill_rows:
        for ctx in args.ctx:
            width = ctx // 2
            logits = torch.randn(rows, width, device=dev).bfloat16()
            lens = torch.linspace(1, width, rows, device=dev).int()
            off = torch.zeros(rows, device=dev, dtype=torch.int32)
            out = torch.empty(rows, TOPK, device=dev, dtype=torch.int32)
            c = graph_us(lambda: canonical_topk_(logits, lens, out, offsets=off), 5, 5)
            o = float("nan")
            if sgl:
                from sglang.kernels.ops.attention.deep_select import topk

                o = graph_us(
                    lambda: topk(
                        logits,
                        TOPK,
                        end=lens,
                        output_idx=out,
                        output_idx_offset=off,
                        idx_oob_fill_value=-1,
                    ),
                    5,
                    5,
                )
            print(
                f"  rows={rows:<5d} ctx={ctx:<7d} ratio 2 {c:8.1f} {o:8.1f} "
                f"{c - o:8.1f}"
            )


def probe(runs: int = 200):
    """How often SGLang's kernels change their output (order, or set) between runs
    on the same input, with ties at the k-th score (bf16 logits), against the
    canonical top-k. Other work on a second stream varies the scheduling."""
    from sglang.kernels.ops.attention.deep_select import topk_page_transform
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_bf16_small,
        topk_transform_paged_v2,
    )

    dev = "cuda"
    torch.manual_seed(0)
    busy = torch.cuda.Stream()
    a = torch.randn(2048, 2048, device=dev)
    # (rows, row length, buffer width): wide buffers as CUDA graphs size them for
    # a 1M context, where DeepSelect switches to its cluster kernel.
    cases = (
        (6, 1024, 1024),
        (6, 2048, 2048),
        (96, 2048, 2048),
        (6, 16384, 16384),
        (6, 1024, 524288),
        (96, 4096, 524288),
        (6, 131072, 131072),
    )
    for rows, n, width in cases:
        x = torch.randn(rows, width, device=dev).bfloat16()
        lens = torch.full((rows,), n, device=dev, dtype=torch.int32)
        ident = torch.arange(width, device=dev, dtype=torch.int32)[None]
        ident = ident.repeat(rows, 1)
        plan = plan_topk_v2(lens)
        kernels = {
            "deep_select": lambda o: topk_page_transform(
                x, TOPK, page_table=ident, page_size=1, end=lens, output_idx=o
            ),
            "deep_select_sorted": lambda o: topk_page_transform(
                x,
                TOPK,
                page_table=ident,
                page_size=1,
                end=lens,
                output_idx=o,
                sorted_index=True,
            ),
            "topk_v2_fp32": lambda o: topk_transform_paged_v2(
                x.float(), lens, None, o, 1, plan
            ),
            "canonical": lambda o: canonical_topk_(x, lens, o),
        }
        if width <= 16384:  # its limit
            kernels["bf16_small"] = lambda o: topk_transform_bf16_small(
                x, lens, ident, o, 1
            )
        for name, fn in kernels.items():
            outs = []
            for i in range(runs):
                with torch.cuda.stream(busy):
                    for _ in range(i % 3):
                        a = a @ a.T / 2048
                o = torch.empty(rows, TOPK, device=dev, dtype=torch.int32)
                fn(o)
                outs.append(o)
            torch.cuda.synchronize()
            first = outs[0]
            order = sum(not torch.equal(o, first) for o in outs[1:])
            sets = sum(
                not torch.equal(o.sort(1).values, first.sort(1).values) for o in outs
            )
            print(
                f"rows={rows:<3d} n={n:<6d} width={width:<6d} {name:20s} "
                f"order differs {order}/{runs - 1}, set differs {sets}/{runs}"
            )


if __name__ == "__main__":
    main()
