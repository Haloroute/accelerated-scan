import sys
import traceback

import torch

from accelerated_scan.ref import scan as ref_scan
from accelerated_scan.scalar import scalar_forward, scan as scalar_scan
from accelerated_scan.warp import scan as warp_scan, warp_forward

ATOL = {torch.float32: 1e-7, torch.bfloat16: 1e-1, torch.float16: 12e-3}
RTOL = {torch.float32: 1.3e-6, torch.bfloat16: 1.6e-2, torch.float16: 1e-3}


def test_accuracy_and_compile(name, fn, seqlens):
    print(f"\n==================== {name}: accuracy & torch.compile ====================")
    failures = []

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        for mode, dynamic in [
            ("eager", None),
            ("compile-static", False),
            ("compile-dynamic", True),
        ]:
            torch._dynamo.reset()
            run_fn = (
                fn
                if mode == "eager"
                else torch.compile(fn, fullgraph=True, dynamic=dynamic)
            )
            max_out_err = 0.0
            max_g_err = 0.0
            max_t_err = 0.0

            try:
                for seqlen in seqlens:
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
                    f"  [PASS] {name} | {str(dtype):14s} | {mode:15s} | "
                    f"max_err(out={max_out_err:.2e}, d_gate={max_g_err:.2e}, d_tok={max_t_err:.2e})"
                )
            except Exception as e:
                print(f"  [FAIL] {name} | {str(dtype):14s} | {mode:15s} | {type(e).__name__}: {e}")
                traceback.print_exc()
                failures.append((name, dtype, mode, e))

    return failures


def test_non_contiguous(name, fn):
    print(f"\n-------------------- {name}: non-contiguous inputs --------------------")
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

            # Non-contiguous leaf tensors of shape (2, 16, 128)
            g = g_base.transpose(1, 2).detach().requires_grad_(True)
            t = t_base.transpose(1, 2).detach().requires_grad_(True)
            assert not g.is_contiguous() and not t.is_contiguous()

            run_fn = fn if mode == "eager" else torch.compile(fn, fullgraph=True)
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
            print(f"  [PASS] {name} | non-contiguous | {mode}")
        except Exception as e:
            print(f"  [FAIL] {name} | non-contiguous | {mode} | {type(e).__name__}: {e}")
            traceback.print_exc()
            failures.append((name, "non-contiguous", mode, e))
    return failures


def test_validation_checks(name, fn):
    print(f"\n-------------------- {name}: input validation checks --------------------")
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
            fn(g, t)
        except RuntimeError:
            print(f"  [PASS] {name} | {case_name} -> raised RuntimeError as expected")
        except Exception as e:
            print(f"  [FAIL] {name} | {case_name} -> unexpected {type(e).__name__}: {e}")
            failures.append((name, case_name, "validation", e))
        else:
            msg = f"{name} | {case_name} did not raise RuntimeError!"
            print(f"  [FAIL] {msg}")
            failures.append((name, case_name, "validation", AssertionError(msg)))
    return failures


def test_opcheck(name, op):
    print(f"\n-------------------- {name}: torch.library.opcheck --------------------")
    failures = []
    try:
        torch.manual_seed(0)
        g = torch.rand(2, 8, 128, device="cuda", requires_grad=True)
        t = torch.rand(2, 8, 128, device="cuda", requires_grad=True)
        torch.library.opcheck(op, (g, t))
        print(f"  [PASS] {name} | opcheck")
    except Exception as e:
        print(f"  [FAIL] {name} | opcheck | {type(e).__name__}: {e}")
        traceback.print_exc()
        failures.append((name, "opcheck", "opcheck", e))
    return failures


def main():
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("CUDA GPU is required to run these tests.")
        sys.exit(1)

    all_failures = []
    configs = [
        ("warp", warp_scan, warp_forward, [32, 128, 2048, 3000, 4096, 4097, 8192]),
        ("scalar", scalar_scan, scalar_forward, [32, 128, 2048, 3000, 4096, 4097, 8192]),
    ]

    for name, fn, op, seqlens in configs:
        all_failures += test_accuracy_and_compile(name, fn, seqlens)
        all_failures += test_non_contiguous(name, fn)
        all_failures += test_validation_checks(name, fn)
        all_failures += test_opcheck(name, op)

    print("\n================================ SUMMARY ================================")
    if all_failures:
        print(f"FAILED: {len(all_failures)} case(s) failed:")
        for item in all_failures:
            print(" -", item[:3], "->", type(item[3]).__name__, item[3])
        sys.exit(1)
    else:
        print("ALL TESTS PASSED!")


if __name__ == "__main__":
    main()
