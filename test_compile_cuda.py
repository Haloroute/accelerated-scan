import sys
import traceback

import torch

from accelerated_scan.ref import scan as ref_scan
from accelerated_scan.warp import scan as warp_scan, warp_forward

ATOL = {torch.float32: 1e-7, torch.bfloat16: 1e-1, torch.float16: 12e-3}
RTOL = {torch.float32: 1.3e-6, torch.bfloat16: 1.6e-2, torch.float16: 1e-3}
SEQLENS = [2, 7, 31, 32, 33, 63, 64, 65, 127, 128, 255, 513, 1025, 2048, 3000, 4095, 4096, 4097, 8000, 8192, 16323, 70000]


def test_accuracy_and_compile():
    print("\n==================== warp (CUDA): accuracy & torch.compile ====================")
    failures = []

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        for mode, dynamic in [
            ("eager", None),
            ("compile-static", False),
            ("compile-dynamic", True),
        ]:
            torch._dynamo.reset()
            if mode == "compile-static":
                torch._dynamo.config.recompile_limit = max(8, len(SEQLENS))
            run_fn = (
                warp_scan
                if mode == "eager"
                else torch.compile(warp_scan, fullgraph=True, dynamic=dynamic)
            )
            max_out_err = 0.0
            max_g_err = 0.0
            max_t_err = 0.0

            try:
                for seqlen in SEQLENS:
                    torch.manual_seed(42)
                    g_ref = torch.rand(
                        2, 16, seqlen, device="cuda", dtype=dtype, requires_grad=True
                    )
                    t_ref = torch.rand(
                        2, 16, seqlen, device="cuda", dtype=dtype, requires_grad=True
                    )
                    out_ref = ref_scan(g_ref, t_ref)
                    out_ref.mean(dim=-1).sum().backward()

                    g = g_ref.detach().clone().requires_grad_(True)
                    t = t_ref.detach().clone().requires_grad_(True)
                    out = run_fn(g, t)
                    out.mean(dim=-1).sum().backward()

                    max_out_err = max(max_out_err, (out - out_ref).abs().max().item())
                    max_g_err = max(max_g_err, (g.grad - g_ref.grad).abs().max().item())
                    max_t_err = max(max_t_err, (t.grad - t_ref.grad).abs().max().item())

                    torch.testing.assert_close(
                        out, out_ref, atol=ATOL[dtype], rtol=RTOL[dtype]
                    )
                    torch.testing.assert_close(
                        g.grad, g_ref.grad, atol=ATOL[dtype], rtol=RTOL[dtype]
                    )
                    torch.testing.assert_close(
                        t.grad, t_ref.grad, atol=ATOL[dtype], rtol=RTOL[dtype]
                    )

                print(
                    f"  [PASS] warp | {str(dtype):14s} | {mode:15s} | "
                    f"max_err(out={max_out_err:.2e}, d_gate={max_g_err:.2e}, d_tok={max_t_err:.2e})"
                )
            except Exception as e:
                print(
                    f"  [FAIL] warp | {str(dtype):14s} | {mode:15s} | {type(e).__name__}: {e}"
                )
                traceback.print_exc()
                failures.append(("warp", dtype, mode, e))

    return failures


def test_non_contiguous():
    print("\n-------------------- warp (CUDA): non-contiguous inputs --------------------")
    failures = []
    for mode in ["eager", "compile"]:
        torch._dynamo.reset()
        try:
            torch.manual_seed(0)
            g_base = torch.rand(2, 128, 16, device="cuda")
            t_base = torch.rand(2, 128, 16, device="cuda")

            g_ref = g_base.transpose(1, 2).contiguous().requires_grad_(True)
            t_ref = t_base.transpose(1, 2).contiguous().requires_grad_(True)
            out_ref = ref_scan(g_ref, t_ref)
            out_ref.mean(dim=-1).sum().backward()

            g = g_base.transpose(1, 2).detach().requires_grad_(True)
            t = t_base.transpose(1, 2).detach().requires_grad_(True)
            assert not g.is_contiguous() and not t.is_contiguous()

            run_fn = warp_scan if mode == "eager" else torch.compile(warp_scan, fullgraph=True)
            out = run_fn(g, t)
            out.mean(dim=-1).sum().backward()

            torch.testing.assert_close(
                out, out_ref, atol=ATOL[torch.float32], rtol=RTOL[torch.float32]
            )
            torch.testing.assert_close(
                g.grad, g_ref.grad, atol=ATOL[torch.float32], rtol=RTOL[torch.float32]
            )
            torch.testing.assert_close(
                t.grad, t_ref.grad, atol=ATOL[torch.float32], rtol=RTOL[torch.float32]
            )
            print(f"  [PASS] warp | non-contiguous | {mode}")
        except Exception as e:
            print(f"  [FAIL] warp | non-contiguous | {mode} | {type(e).__name__}: {e}")
            traceback.print_exc()
            failures.append(("warp", "non-contiguous", mode, e))
    return failures


def test_validation_checks():
    print("\n-------------------- warp (CUDA): input validation checks --------------------")
    failures = []
    cases = [
        (
            "shape_mismatch",
            torch.rand(2, 16, 128, device="cuda"),
            torch.rand(2, 16, 64, device="cuda"),
        ),
        (
            "cpu_vs_cuda",
            torch.rand(2, 16, 128, device="cpu"),
            torch.rand(2, 16, 128, device="cuda"),
        ),
        (
            "both_cpu",
            torch.rand(2, 16, 128, device="cpu"),
            torch.rand(2, 16, 128, device="cpu"),
        ),
        (
            "dtype_mismatch",
            torch.rand(2, 16, 128, device="cuda", dtype=torch.float32),
            torch.rand(2, 16, 128, device="cuda", dtype=torch.float16),
        ),
    ]
    for case_name, g, t in cases:
        try:
            warp_scan(g, t)
        except RuntimeError:
            print(f"  [PASS] warp | {case_name} -> raised RuntimeError as expected")
        except Exception as e:
            print(f"  [FAIL] warp | {case_name} -> unexpected {type(e).__name__}: {e}")
            failures.append(("warp", case_name, "validation", e))
        else:
            msg = f"warp | {case_name} did not raise RuntimeError!"
            print(f"  [FAIL] {msg}")
            failures.append(("warp", case_name, "validation", AssertionError(msg)))
    return failures


def test_edge_seqlens():
    print("\n-------------------- warp (CUDA): edge seqlens (T=0, T=1, non-contiguous arbitrary) --------------------")
    failures = []
    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        try:
            # T = 1: output == tokens, d_tokens == grad_out, d_gates == 0
            g1 = torch.rand(2, 16, 1, device="cuda", dtype=dtype, requires_grad=True)
            t1 = torch.rand(2, 16, 1, device="cuda", dtype=dtype, requires_grad=True)
            out1 = warp_scan(g1, t1)
            out1.sum().backward()
            torch.testing.assert_close(out1, t1, atol=0.0, rtol=0.0)
            torch.testing.assert_close(t1.grad, torch.ones_like(t1), atol=0.0, rtol=0.0)
            torch.testing.assert_close(g1.grad, torch.zeros_like(g1), atol=0.0, rtol=0.0)

            # T = 0: empty tensor should be a clean no-op
            g0 = torch.empty(2, 16, 0, device="cuda", dtype=dtype, requires_grad=True)
            t0 = torch.empty(2, 16, 0, device="cuda", dtype=dtype, requires_grad=True)
            out0 = warp_scan(g0, t0)
            assert out0.shape == (2, 16, 0)
            out0.sum().backward()
            assert g0.grad.shape == (2, 16, 0) and t0.grad.shape == (2, 16, 0)

            print(f"  [PASS] warp | edge seqlens (T=0, T=1) | {dtype}")
        except Exception as e:
            print(f"  [FAIL] warp | edge seqlens | {dtype} | {type(e).__name__}: {e}")
            traceback.print_exc()
            failures.append(("warp", dtype, "edge", e))
    return failures


def test_opcheck():
    print("\n-------------------- warp (CUDA): torch.library.opcheck --------------------")
    failures = []
    try:
        torch.manual_seed(0)
        g = torch.rand(2, 8, 128, device="cuda", requires_grad=True)
        t = torch.rand(2, 8, 128, device="cuda", requires_grad=True)
        torch.library.opcheck(warp_forward, (g, t))
        print("  [PASS] warp | opcheck")
    except Exception as e:
        print(f"  [FAIL] warp | opcheck | {type(e).__name__}: {e}")
        traceback.print_exc()
        failures.append(("warp", "opcheck", "opcheck", e))
    return failures


def main():
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("CUDA GPU is required to run these tests.")
        sys.exit(1)

    all_failures = []
    all_failures += test_accuracy_and_compile()
    all_failures += test_edge_seqlens()
    all_failures += test_non_contiguous()
    all_failures += test_validation_checks()
    all_failures += test_opcheck()

    print("\n================================ SUMMARY ================================")
    if all_failures:
        print(f"FAILED: {len(all_failures)} case(s) failed:")
        for item in all_failures:
            print(" -", item[:3], "->", type(item[3]).__name__, item[3])
        sys.exit(1)
    else:
        print("ALL CUDA (WARP) TESTS PASSED!")


if __name__ == "__main__":
    main()
