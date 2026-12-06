"""Standalone Modal smoke test: GPU, Triton, torch.compile, .map fan-out, Volume.

Run:  modal run modal_smoke.py            (L4, default)
      modal run modal_smoke.py --gpu A10
"""
import json
import time

import modal

app = modal.App("kernelopt-smoke")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.7.1", "numpy")
vol = modal.Volume.from_name("kernelopt-smoke", create_if_missing=True)

TRITON_RMSNORM = '''
import torch, triton, triton.language as tl

@triton.jit
def _rmsnorm(X, W, Y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + row * N + cols, mask=m, other=0.).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(Y + row * N + cols, (x * r * w).to(Y.dtype.element_ty), mask=m)

def rmsnorm(x, w, eps=1e-6):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.empty_like(x2)
    N = x2.shape[1]
    _rmsnorm[(x2.shape[0],)](x2, w, y, N, eps, BLOCK=triton.next_power_of_2(N))
    return y.view_as(x)
'''


def _bench(fn, *args, iters=100):
    import torch
    for _ in range(10):
        fn(*args)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn(*args)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000  # us


def _run(worker_id: int, hidden: int) -> dict:
    import importlib.util, os, tempfile
    import torch, triton

    # Triton needs real source on disk (inspect.getsource), as evolved candidates will.
    path = os.path.join(tempfile.mkdtemp(), "cand.py")
    open(path, "w").write(TRITON_RMSNORM)
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def ref(x, w, eps=1e-6):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    x = torch.randn(4096, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    compiled = torch.compile(ref)
    compiled(x, w)
    compile_s = time.time() - t0
    err = (mod.rmsnorm(x, w).float() - ref(x, w).float()).abs().max().item()
    return {
        "worker": worker_id,
        "hidden": hidden,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": str(triton.__version__),
        "max_abs_err": err,
        "eager_us": _bench(ref, x, w),
        "compile_us": _bench(compiled, x, w),
        "triton_us": _bench(mod.rmsnorm, x, w),
        "compile_warmup_s": round(compile_s, 1),
    }


def _safe(args):
    try:
        return _run(*args)
    except Exception:
        import traceback
        return {"worker": args[0], "error": traceback.format_exc()}


@app.function(image=image, gpu="L4", timeout=600, volumes={"/results": vol})
def worker_l4(args):
    return _safe(args)


@app.function(image=image, gpu="A10", timeout=600, volumes={"/results": vol})
def worker_a10(args):
    return _safe(args)


@app.function(image=image, volumes={"/results": vol})
def write_results(rows: list) -> str:
    p = f"/results/smoke_{int(time.time())}.json"
    with open(p, "w") as f:
        json.dump(rows, f, indent=2)
    vol.commit()
    return p


@app.local_entrypoint()
def main(gpu: str = "L4", n: int = 4):
    fn = {"L4": worker_l4, "A10": worker_a10}[gpu]
    t0 = time.time()
    rows = list(fn.map([(i, h) for i, h in enumerate([1024, 2048, 4096, 8192][:n])]))
    wall = time.time() - t0
    for r in rows:
        print(r["error"] if "error" in r else json.dumps(r))
    ok = all(r.get("max_abs_err", 1e9) < 0.1 for r in rows)
    print(f"\n{len(rows)} GPU workers in {wall:.0f}s wall, correctness {'OK' if ok else 'FAIL'}")
    print("volume file:", write_results.remote(rows))
