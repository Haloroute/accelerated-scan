import argparse
import gc
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import triton


DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

EXTRA_CUDA_CFLAGS = [
    "-O3",
    "--ptxas-options=-v",
    "-lineinfo",
    "--fmad", "false",
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]


def load_old_cuda(cuh_path: str):
    from torch.utils.cpp_extension import load_inline

    cuda_source = Path(cuh_path).read_text()
    cpp_source = """
    at::Tensor warpscan_forward(const at::Tensor &gates, const at::Tensor &tokens, const at::Tensor &out, const bool reverse);
    void warpscan_backward(const at::Tensor &gates, const at::Tensor &output, const at::Tensor &outGrad, const at::Tensor& gateGradOut, const at::Tensor& valueGradOut);
    """
    mod = load_inline(
        name="warpscan_old",
        cpp_sources=[cpp_source],
        cuda_sources=[cuda_source],
        functions=["warpscan_forward", "warpscan_backward"],
        verbose=False,
        extra_cuda_cflags=EXTRA_CUDA_CFLAGS,
    )
    return mod


def measure_roofline_gbps() -> float:
    n = 64 * 1024 * 1024 // 4  # 64 MB per tensor
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    ms = triton.testing.do_bench(lambda: torch.add(a, b, out=c), warmup=25, rep=100)
    gbps = (3 * n * 4) / (ms * 1e6)
    del a, b, c
    torch.cuda.empty_cache()
    return float(gbps)


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def make_suites():
    suites = {}

    # 1. seqlen sweep (B=8, C=1536, fp32)
    seqlen_fwd = [16, 32, 64, 128, 256, 512, 1024, 2048, 3000, 4096, 4097, 8192, 16384, 32768]
    seqlen_bwd = [16, 32, 64, 128, 256, 512, 1024, 2048, 3000, 4096, 4097, 8192, 16384]
    suites["seqlen"] = (
        [{"B": 8, "C": 1536, "T": t, "dtype": "fp32", "direction": "forward"} for t in seqlen_fwd]
        + [{"B": 8, "C": 1536, "T": t, "dtype": "fp32", "direction": "backward"} for t in seqlen_bwd]
    )

    # 2. dtypes sweep (B=8, C=1536, fp16 & bf16)
    dtype_ts = [128, 512, 1024, 2048, 4096, 4097, 8192, 16384]
    suites["dtypes"] = []
    for dt in ["fp16", "bf16"]:
        for direction in ["forward", "backward"]:
            for t in dtype_ts:
                suites["dtypes"].append(
                    {"B": 8, "C": 1536, "T": t, "dtype": dt, "direction": direction}
                )

    # 3. odd / non-power-of-two seqlens (B=8, C=1536, fp32 forward)
    odd_ts = [16, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097]
    suites["odd"] = [
        {"B": 8, "C": 1536, "T": t, "dtype": "fp32", "direction": "forward"} for t in odd_ts
    ]

    # 4. small B*C / long T and miscellaneous shapes
    small_shapes = (
        [(1, 16, t) for t in [1024, 4096, 16384, 65536, 262144]]
        + [(1, 4, 262144), (1, 1, 1048576), (1, 512, 65536), (1, 512, 131072), (4, 1536, 32768)]
    )
    suites["small_bc"] = []
    for b, c, t in small_shapes:
        suites["small_bc"].append({"B": b, "C": c, "T": t, "dtype": "fp32", "direction": "forward"})
        if b * c * t <= 8 * 1536 * 16384:
            suites["small_bc"].append({"B": b, "C": c, "T": t, "dtype": "fp32", "direction": "backward"})

    return suites


def estimate_ref_vram_bytes(B: int, C: int, T: int, elem_bytes: int, direction: str) -> int:
    # ref.scan allocates padded tensors and a recursive tree of ~2x elements; backward keeps ~12x
    pt = next_pow2(T)
    factor = 14 if direction == "backward" else 8
    return B * C * pt * elem_bytes * factor


def run_single(provider: str, case: dict, old_mod=None):
    B, C, T = case["B"], case["C"], case["T"]
    dtype_str = case["dtype"]
    dtype = DTYPE_MAP[dtype_str]
    direction = case["direction"]
    elem_bytes = 4 if dtype == torch.float32 else 2

    if provider == "pytorch":
        est_bytes = estimate_ref_vram_bytes(B, C, T, elem_bytes, direction)
        if est_bytes > 10 * 1024**3:
            return None, None

    if provider == "new_cuda":
        from accelerated_scan.warp import warp_forward, warp_backward
    elif provider == "triton":
        from accelerated_scan.scalar import scalar_forward, scalar_backward
    elif provider == "pytorch":
        from accelerated_scan.ref import scan as ref_scan
    elif provider == "old_cuda":
        if old_mod is None:
            raise ValueError("--old-cuda path is required for provider 'old_cuda'")
    else:
        raise ValueError(f"Unknown provider: {provider}")

    bytes_io = (3 if direction == "forward" else 5) * B * C * T * elem_bytes

    try:
        if direction == "forward":
            gates = 0.99 + 0.01 * torch.rand(B, C, T, device="cuda", dtype=dtype)
            tokens = torch.rand(B, C, T, device="cuda", dtype=dtype)

            if provider == "old_cuda":
                def fn():
                    out = torch.empty_like(tokens)
                    old_mod.warpscan_forward(gates, tokens, out, False)
                    return out
            elif provider == "new_cuda":
                def fn():
                    return warp_forward(gates, tokens)
            elif provider == "triton":
                def fn():
                    return scalar_forward(gates, tokens)
            elif provider == "pytorch":
                def fn():
                    return ref_scan(gates, tokens)

            with torch.inference_mode():
                # Quick probe to determine warmup/rep budget
                fn()
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(); fn(); e.record(); torch.cuda.synchronize()
                probe_ms = s.elapsed_time(e)
                if provider == "pytorch" and probe_ms > 40.0:
                    ms = triton.testing.do_bench(fn, warmup=10, rep=30)
                elif provider == "pytorch" and probe_ms > 10.0:
                    ms = triton.testing.do_bench(fn, warmup=15, rep=50)
                else:
                    ms = triton.testing.do_bench(fn, warmup=25, rep=100)

            del gates, tokens
        else:
            if provider == "pytorch":
                gates = (0.99 + 0.01 * torch.rand(B, C, T, device="cuda", dtype=dtype)).requires_grad_(True)
                tokens = torch.rand(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
                grad_out = torch.rand(B, C, T, device="cuda", dtype=dtype)
                out = ref_scan(gates, tokens)
                def fn():
                    torch.autograd.grad(out, (gates, tokens), grad_out, retain_graph=True)
                fn()
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(); fn(); e.record(); torch.cuda.synchronize()
                probe_ms = s.elapsed_time(e)
                if probe_ms > 40.0:
                    ms = triton.testing.do_bench(fn, warmup=10, rep=30)
                elif probe_ms > 10.0:
                    ms = triton.testing.do_bench(fn, warmup=15, rep=50)
                else:
                    ms = triton.testing.do_bench(fn, warmup=25, rep=100)
                del gates, tokens, grad_out, out
            else:
                gates = 0.99 + 0.01 * torch.rand(B, C, T, device="cuda", dtype=dtype)
                states = torch.rand(B, C, T, device="cuda", dtype=dtype)
                grad_out = torch.rand(B, C, T, device="cuda", dtype=dtype)

                if provider == "old_cuda":
                    def fn():
                        dg = torch.empty_like(gates)
                        dx = torch.empty_like(states)
                        old_mod.warpscan_backward(gates, states, grad_out, dg, dx)
                        return dg, dx
                elif provider == "new_cuda":
                    def fn():
                        return warp_backward(states, gates, grad_out)
                elif provider == "triton":
                    def fn():
                        return scalar_backward(states, gates, grad_out)

                with torch.inference_mode():
                    ms = triton.testing.do_bench(fn, warmup=25, rep=100)
                del gates, states, grad_out

        gc.collect()
        torch.cuda.empty_cache()
        gbps = bytes_io / (ms * 1e6)
        return float(ms), float(gbps)

    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return None, None


def case_key(case: dict) -> str:
    return f"{case['suite']}|{case['direction']}|{case['dtype']}|{case['B']}x{case['C']}x{case['T']}"


def make_plot(data: dict, plot_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    roofline = data.get("roofline_gbps", 245.0)
    results = data["results"]

    styles = {
        "old_cuda": {"label": "Old CUDA (warp)", "color": "#d62728", "marker": "s", "ls": "--", "lw": 2.0, "ms": 5},
        "new_cuda": {"label": "New CUDA (optimized)", "color": "#1f77b4", "marker": "o", "ls": "-", "lw": 2.4, "ms": 5.5},
        "triton": {"label": "Triton (scalar)", "color": "#2ca02c", "marker": "^", "ls": "-.", "lw": 2.0, "ms": 5.5},
        "pytorch": {"label": "PyTorch (ref)", "color": "#7f7f7f", "marker": "D", "ls": ":", "lw": 1.8, "ms": 4.5},
    }
    provider_order = [p for p in ["old_cuda", "new_cuda", "triton", "pytorch"] if p in data["providers"]]

    def extract_series(suite, direction, dtype, B, C, Ts, metric):
        xs, ys = [], []
        for p in provider_order:
            px, py = [], []
            for t in Ts:
                k = f"{suite}|{direction}|{dtype}|{B}x{C}x{t}"
                entry = results.get(k, {}).get(p)
                if entry is not None and entry.get(metric) is not None:
                    px.append(t)
                    py.append(entry[metric])
            xs.append((p, px, py))
        return xs

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=200)
    fig.suptitle(
        f"Accelerated Scan Benchmark on {data.get('gpu_name', 'GPU')} — Old CUDA vs New CUDA vs Triton vs PyTorch",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: (8, 1536, T) FP32 Forward Latency (ms, log-log)
    ax = axes[0, 0]
    ts_seq = [16, 32, 64, 128, 256, 512, 1024, 2048, 3000, 4096, 4097, 8192, 16384, 32768]
    for p, px, py in extract_series("seqlen", "forward", "fp32", 8, 1536, ts_seq, "ms"):
        if px:
            ax.plot(px, py, **styles[p])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("(8, 1536, T) FP32 Forward Latency")
    ax.set_xlabel("Sequence Length (T)")
    ax.set_ylabel("Latency (ms, lower is better)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left")

    # Panel 2: (8, 1536, T) FP32 Forward Effective Bandwidth (GB/s)
    ax = axes[0, 1]
    for p, px, py in extract_series("seqlen", "forward", "fp32", 8, 1536, ts_seq, "gbps"):
        if px:
            ax.plot(px, py, **styles[p])
    ax.axhline(roofline, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label=f"T4 DRAM Roofline ({roofline:.0f} GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, roofline * 1.15)
    ax.set_title("(8, 1536, T) FP32 Forward Bandwidth (incl. T=3000, 4097)")
    ax.set_xlabel("Sequence Length (T)")
    ax.set_ylabel("Effective Bandwidth (GB/s, higher is better)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")

    # Panel 3: (8, 1536, T) BF16 Forward Effective Bandwidth (GB/s)
    ax = axes[1, 0]
    ts_dt = [128, 512, 1024, 2048, 4096, 4097, 8192, 16384]
    for p, px, py in extract_series("dtypes", "forward", "bf16", 8, 1536, ts_dt, "gbps"):
        if px:
            ax.plot(px, py, **styles[p])
    ax.axhline(roofline, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label=f"T4 DRAM Roofline ({roofline:.0f} GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, roofline * 1.15)
    ax.set_title("(8, 1536, T) BF16 Forward Bandwidth")
    ax.set_xlabel("Sequence Length (T)")
    ax.set_ylabel("Effective Bandwidth (GB/s, higher is better)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.30), framealpha=0.92)

    # Panel 4: (1, 16, T) Small B*C Long-T FP32 Forward Effective Bandwidth (GB/s)
    ax = axes[1, 1]
    ts_small = [1024, 4096, 16384, 65536, 262144]
    for p, px, py in extract_series("small_bc", "forward", "fp32", 1, 16, ts_small, "gbps"):
        if px:
            ax.plot(px, py, **styles[p])
    ax.axhline(roofline, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label=f"T4 DRAM Roofline ({roofline:.0f} GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, roofline * 1.15)
    ax.set_title("(1, 16, T) Small-Batch Long-Seq FP32 Forward Bandwidth")
    ax.set_xlabel("Sequence Length (T)")
    ax.set_ylabel("Effective Bandwidth (GB/s, higher is better)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"\nSaved comparison plot to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Unified benchmark for Old CUDA, New CUDA, Triton, and PyTorch scans")
    parser.add_argument("--suite", choices=["all", "seqlen", "dtypes", "odd", "small_bc"], default="all")
    parser.add_argument("--providers", nargs="+", default=["new_cuda", "triton", "pytorch"],
                        choices=["old_cuda", "new_cuda", "triton", "pytorch"])
    parser.add_argument("--old-cuda", type=str, default=None, help="Path to old warp.cuh snapshot")
    parser.add_argument("--save-json", type=str, default=None)
    parser.add_argument("--load-json", type=str, default=None, help="Load saved JSON to re-plot without running")
    parser.add_argument("--plot", type=str, default=None, help="Output PNG path for 4-approach plot")
    args = parser.parse_args()

    if args.load_json:
        data = json.loads(Path(args.load_json).read_text())
        if args.plot:
            make_plot(data, args.plot)
        return

    gpu_name = torch.cuda.get_device_name(0)
    roofline = measure_roofline_gbps()
    print(f"GPU: {gpu_name} | Measured 3-tensor torch.add DRAM roofline: {roofline:.1f} GB/s")

    old_mod = load_old_cuda(args.old_cuda) if "old_cuda" in args.providers else None

    suites = make_suites()
    selected_suites = ["seqlen", "dtypes", "odd", "small_bc"] if args.suite == "all" else [args.suite]

    cases = []
    for sname in selected_suites:
        for c in suites[sname]:
            c_copy = dict(c)
            c_copy["suite"] = sname
            cases.append(c_copy)

    results = {}
    for c in cases:
        k = case_key(c)
        results[k] = {}
        row_parts = [f"{c['suite']:8s} {c['direction'][:3]} {c['dtype']:4s} ({c['B']:2d},{c['C']:4d},{c['T']:7d})"]
        for p in args.providers:
            ms, gbps = run_single(p, c, old_mod=old_mod)
            results[k][p] = {"ms": ms, "gbps": gbps} if ms is not None else None
            if ms is not None:
                row_parts.append(f"{p}: {ms:7.3f}ms ({gbps:5.1f} GB/s)")
            else:
                row_parts.append(f"{p}:     OOM/SKIP        ")
        print(" | ".join(row_parts), flush=True)

    payload = {
        "gpu_name": gpu_name,
        "roofline_gbps": roofline,
        "providers": args.providers,
        "cases": cases,
        "results": results,
    }

    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved benchmark JSON to: {args.save_json}")

    if args.plot:
        make_plot(payload, args.plot)


if __name__ == "__main__":
    main()
