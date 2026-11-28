"""Quick GPU throughput check: dense matmul TFLOPS per dtype, and memory bandwidth.

    python bench/gpu_bench.py

RTX 5090 spec-sheet peaks for comparison (dense, no sparsity): BF16/FP16 with FP32
accumulate ~209.5 TFLOPS, TF32 ~104.8 TFLOPS, FP32 (non-tensor) ~104.8 TFLOPS,
memory bandwidth ~1,792 GB/s. Real matmuls usually land at 70-90 % of peak.
"""
import time

import torch


def timed(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def matmul_tflops(dtype, n, tf32=False, iters=30):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    dt = timed(lambda: a @ b, iters)
    return 2 * n**3 / dt / 1e12


def bandwidth_gbs(gib=2, iters=20):
    x = torch.empty(int(gib * 2**30) // 4, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    dt = timed(lambda: y.copy_(x), iters)
    return 2 * x.numel() * 4 / dt / 1e9  # read + write


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA not available"
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}: {p.multi_processor_count} SMs, {p.total_memory / 2**30:.1f} GiB, "
          f"compute capability {p.major}.{p.minor}; torch {torch.__version__}, CUDA {torch.version.cuda}")
    rows = [("bf16", torch.bfloat16, False), ("fp16", torch.float16, False),
            ("tf32", torch.float32, True), ("fp32", torch.float32, False)]
    for n in (4096, 8192):
        for name, dt, tf32 in rows:
            print(f"matmul {n}x{n} {name:>4}: {matmul_tflops(dt, n, tf32):7.1f} TFLOPS")
    print(f"device memory copy:   {bandwidth_gbs():7.0f} GB/s")
