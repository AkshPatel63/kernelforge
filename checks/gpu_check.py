"""Check 1: can we get an H100 on Modal and run PyTorch + Triton on it?

Run from the repo root:  modal run checks/gpu_check.py
Other GPU:               KF_GPU=A100 modal run checks/gpu_check.py
"""
import os

import modal

GPU = os.environ.get("KF_GPU", "H100")

app = modal.App("kf-gpu-check")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch")


@app.function(gpu=GPU, image=image, timeout=600)
def check():
    import time

    import torch
    import triton

    t0 = time.time()
    name = torch.cuda.get_device_name()

    # Sanity benchmark: bf16 matmul with warm-up and CUDA-event timing.
    n = 8192
    x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        x @ x
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 20
    start.record()
    for _ in range(iters):
        x @ x
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    tflops = 2 * n**3 / (ms / 1e3) / 1e12

    return {
        "gpu": name,
        # str()/float(): return plain Python types; the laptop has no torch to unpickle torch objects.
        "torch": str(torch.__version__),
        "triton": str(triton.__version__),
        "matmul_8192_bf16_ms": round(float(ms), 3),
        "approx_tflops": round(float(tflops), 1),
        "seconds_inside_container": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main():
    import time

    t0 = time.time()
    result = check.remote()
    for k, v in result.items():
        print(f"{k:28s} {v}")
    print(f"{'total_wall_clock_s':28s} {time.time() - t0:.1f}  (includes cold start)")
