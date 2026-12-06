"""Triage: eager vs torch.compile vs best-known kernel for candidate hot ops of real models.

    modal run triage/bench_ops.py --gpu L4
    modal run triage/bench_ops.py --gpu 'H100!' --cases gdn_decode_chain,gdn_prefill

Each case runs in its own GPU container (fanned out with .map) and returns plain JSON.
Every impl is timed two ways:
  * direct: median of CUDA-event-timed calls, L2 flushed before each call
  * graph:  the same call captured in a CUDA graph and replayed (how vLLM/SGLang run decode),
            so launch overhead does not masquerade as kernel headroom.
Correctness of every impl is checked against the fp32 reference (relative L2 error).
"""
import json
import time

import modal

app = modal.App("kernelopt-triage")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.15.0", "transformers==5.26.0", "flash-linear-attention==0.6.1", "einops", "numpy")
    .run_commands("git clone --depth 1 https://github.com/state-spaces/mamba /opt/mamba")
)
results_vol = modal.Volume.from_name("autoresearch-results", create_if_missing=True)

PEAK_GBPS = {"L4": 300, "A10": 600, "H100": 3350, "A100": 2039}


# ----------------------------------------------------------------------------- harness
def _peak(gpu_name):
    for k, v in PEAK_GBPS.items():
        if k in gpu_name:
            return v
    return None


def _time_direct(fn, iters=50, warmup=5):
    import statistics, torch
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda")  # 256 MB > any L2
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        flush.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        ts.append((s, e))
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in ts) * 1000.0  # us


def _time_graph(fn, iters=50):
    import statistics, torch
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        flush.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); g.replay(); e.record()
        ts.append((s, e))
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in ts) * 1000.0


def _rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / (b.norm() + 1e-12)).item()


def _measure(impls, ref_out, outs_of, min_bytes, peak, graph=True, iters=50):
    """impls: {name: zero-arg callable}. outs_of(name) -> tensor output after one call (for correctness)."""
    import traceback
    rows = {}
    for name, fn in impls.items():
        r = {}
        try:
            t0 = time.time()
            out = outs_of(name)
            r["first_call_s"] = round(time.time() - t0, 1)
            r["rel_l2_vs_ref"] = round(_rel_l2(out, ref_out), 6)
            r["direct_us"] = round(_time_direct(fn, iters=iters), 2)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            r["tb"] = traceback.format_exc()[-600:]
            rows[name] = r
            continue
        if graph:
            try:
                r["graph_us"] = round(_time_graph(fn, iters=iters), 2)
            except Exception as e:
                r["graph_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        best = min(v for k, v in r.items() if k in ("direct_us", "graph_us"))
        if min_bytes and peak:
            r["pct_of_bw_roofline"] = round(100 * (min_bytes / (best * 1e-6)) / (peak * 1e9), 1)
        rows[name] = r
    return rows


# ----------------------------------------------------------------------------- Qwen3.5 Gated DeltaNet
def _hf_fallbacks():
    """HF's exact pure-PyTorch fallbacks, without the decorator that would swap in fla when installed:
    the function definitions are taken from the HF source, decorators stripped, and exec'd in the module's namespace."""
    import ast, inspect
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    tree = ast.parse(inspect.getsource(m))
    ns = dict(vars(m))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("torch_chunk_gated_delta_rule",
                                                              "torch_recurrent_gated_delta_rule"):
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), m.__file__, "exec"), ns)
    return ns["torch_chunk_gated_delta_rule"], ns["torch_recurrent_gated_delta_rule"], m.l2norm


def _gdn_inputs(B, T, Hk, Hv, D, dtype, state=False):
    import torch, torch.nn.functional as F
    q = torch.randn(B, T, Hk, D, device="cuda", dtype=dtype)
    k = torch.randn(B, T, Hk, D, device="cuda", dtype=dtype)
    v = torch.randn(B, T, Hv, D, device="cuda", dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, Hv, device="cuda") + 3.0)   # log decay in (-inf, 0), mostly near 0
    beta = torch.rand(B, T, Hv, device="cuda").to(dtype)
    h0 = torch.randn(B, Hv, D, D, device="cuda", dtype=torch.float32) * 0.1 if state else None
    return q, k, v, g, beta, h0


def case_gdn_prefill(cfg):
    """Chunked gated delta rule, prefill. HF torch fallback vs compile vs fla chunk_gated_delta_rule."""
    import torch
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    chunk, _, _ = _hf_fallbacks()
    B, T, Hk, Hv, D = cfg["B"], cfg["T"], cfg["Hk"], cfg["Hv"], 128
    q, k, v, g, beta, _ = _gdn_inputs(B, T, Hk, Hv, D, torch.bfloat16)
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    with torch.no_grad():
        ref, _ = chunk(q.float(), k.float(), v.float(), g, beta.float(), **kw)
    comp = torch.compile(chunk, dynamic=False)
    impls = {
        "eager_hf": lambda: chunk(q, k, v, g, beta, **kw),
        "compile_hf": lambda: comp(q, k, v, g, beta, **kw),
        "fla_triton": lambda: chunk_gated_delta_rule(q, k, v, g=g, beta=beta, **kw),
    }
    outs = lambda n: impls[n]()[0]
    # Minimum traffic: read q,k,v (bf16) + g,beta, write o (bf16) + final state (fp32)
    min_bytes = 2 * B * T * (2 * Hk + 2 * Hv) * D + B * Hv * D * D * 4
    flops = 4 * B * Hv * T * D * D * 2  # rough: state reads/updates dominate
    return {"impls": _measure(impls, ref, outs, min_bytes, _peak(cfg["_gpu"]), graph=False, iters=20),
            "approx_gflop": round(flops / 1e9, 2)}


def case_gdn_decode_core(cfg):
    """One decode step of the recurrent gated delta rule (core only). Memory-bound on the fp32 state."""
    import torch
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    _, rec, _ = _hf_fallbacks()
    B, Hk, Hv, D = cfg["B"], cfg["Hk"], cfg["Hv"], 128
    q, k, v, g, beta, h0 = _gdn_inputs(B, 1, Hk, Hv, D, torch.bfloat16, state=True)
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    with torch.no_grad():
        ref, _ = rec(q.float(), k.float(), v.float(), g, beta.float(), initial_state=h0, **kw)
    comp = torch.compile(rec, dynamic=False)
    impls = {
        "eager_hf": lambda: rec(q, k, v, g, beta, initial_state=h0, **kw),
        "compile_hf": lambda: comp(q, k, v, g, beta, initial_state=h0, **kw),
        "fla_triton": lambda: fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=h0, **kw),
    }
    outs = lambda n: impls[n]()[0]
    min_bytes = 2 * B * Hv * D * D * 4  # read + write fp32 state dominates
    return {"impls": _measure(impls, ref, outs, min_bytes, _peak(cfg["_gpu"]))}


def _gdn_chain_params(B, Hk, Hv, D, dtype):
    import torch
    key_dim, val_dim = Hk * D, Hv * D
    conv_dim = 2 * key_dim + val_dim
    p = dict(
        mixed_qkv=torch.randn(B, conv_dim, 1, device="cuda", dtype=dtype),
        conv_state=torch.randn(B, conv_dim, 4, device="cuda", dtype=dtype),
        conv_w=torch.randn(conv_dim, 4, device="cuda", dtype=dtype) * 0.5,
        z=torch.randn(B, 1, Hv, D, device="cuda", dtype=dtype),
        a=torch.randn(B, 1, Hv, device="cuda", dtype=dtype),
        b=torch.randn(B, 1, Hv, device="cuda", dtype=dtype),
        A_log=torch.log(torch.empty(Hv, device="cuda").uniform_(1, 16)),
        dt_bias=torch.ones(Hv, device="cuda"),
        norm_w=torch.ones(D, device="cuda", dtype=dtype) + 0.1 * torch.randn(D, device="cuda", dtype=dtype),
        state=torch.randn(B, Hv, D, D, device="cuda", dtype=torch.float32) * 0.1,
    )
    return p, key_dim, val_dim


def case_gdn_decode_chain(cfg):
    """Everything in a Qwen3.5 GDN layer's decode step between in_proj and out_proj (no GEMMs):
    causal conv1d state update + SiLU, split, gating (beta, g), l2norm, recurrent delta rule, gated RMSNorm."""
    import torch, torch.nn.functional as F
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    _, rec, _ = _hf_fallbacks()
    B, Hk, Hv, D = cfg["B"], cfg["Hk"], cfg["Hv"], 128
    P, key_dim, val_dim = _gdn_chain_params(B, Hk, Hv, D, torch.bfloat16)

    def chain(mixed_qkv, conv_state, conv_w, z, a, b, A_log, dt_bias, norm_w, state, core=rec):
        # causal_conv1d_update (HF torch fallback semantics): shift state, depthwise conv, SiLU
        new_cs = torch.cat([conv_state[:, :, 1:], mixed_qkv], dim=-1)
        conv_state.copy_(new_cs)
        x = F.silu((new_cs * conv_w.unsqueeze(0)).sum(-1, keepdim=True).float()).to(mixed_qkv.dtype)
        x = x.transpose(1, 2)
        q, k, v = torch.split(x, [key_dim, key_dim, val_dim], dim=-1)
        q = q.reshape(B, 1, Hk, D); k = k.reshape(B, 1, Hk, D); v = v.reshape(B, 1, Hv, D)
        beta = b.sigmoid()
        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
        o, new_state = core(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                            use_qk_l2norm_in_kernel=True)
        # (new_state is returned, not copied back: an extra 2x state traffic would penalise out-of-place kernels)
        # Qwen3_5RMSNormGated
        o = o.reshape(-1, D).float(); zz = z.reshape(-1, D)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)
        o = norm_w * o.to(z.dtype)
        o = (o * F.silu(zz.float())).to(z.dtype)
        return o.reshape(B, 1, -1), new_state

    def fresh():
        return {k: v.clone() for k, v in P.items()}

    with torch.no_grad():
        Pf = {k: (v.float() if v.dtype == torch.bfloat16 else v.clone()) for k, v in P.items()}
        ref = chain(**Pf)[0]
    comp = torch.compile(chain, dynamic=False)
    fla_chain = lambda **kw: chain(**kw, core=fused_recurrent_gated_delta_rule)
    comp_fla = torch.compile(fla_chain, dynamic=False)  # compile fuses the glue, fla does the core
    bufs = fresh()
    impls = {
        "eager_hf": lambda: chain(**bufs),
        "compile_hf": lambda: comp(**bufs),
        "eager_glue+fla_core": lambda: fla_chain(**bufs),
        "compile_glue+fla_core": lambda: comp_fla(**bufs),
    }

    def outs(n):  # correctness on fresh state (the timed calls keep mutating bufs)
        nonlocal bufs
        bufs.update(fresh())
        return impls[n]()[0]

    conv_dim = 2 * key_dim + val_dim
    min_bytes = 2 * B * Hv * D * D * 4 + B * conv_dim * 2 * (1 + 2 * 4) + B * val_dim * 2 * 2
    return {"impls": _measure(impls, ref, outs, min_bytes, _peak(cfg["_gpu"]))}


# ----------------------------------------------------------------------------- Mamba2 SSD (Granite-4.0-H, Nemotron-H)
def _segsum(x):
    import torch
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    xs = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    return xs.masked_fill(~mask, -torch.inf)


def ssd_minimal(X, A, Bm, Cm, block_len):
    """Mamba2 SSD reference (same algorithm as HF Mamba2Mixer.torch_forward / mamba_ssm ssd_minimal).
    X: (b,l,h,p) already * dt, A: (b,l,h) = A*dt, B,C: (b,l,h,n)."""
    import torch
    from einops import rearrange
    X, A, Bm, Cm = [rearrange(x, "b (c l) ... -> b c l ...", l=block_len) for x in (X, A, Bm, Cm)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)
    L = torch.exp(_segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", Cm, Bm, L, X)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", Bm, decay_states, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(_segsum(torch.nn.functional.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", Cm, states, torch.exp(A_cumsum))
    return rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")


def _import_mamba_triton():
    import sys, types
    sys.path.insert(0, "/opt/mamba")
    for stub in ("selective_scan_cuda", "causal_conv1d_cuda", "causal_conv1d"):
        sys.modules.setdefault(stub, types.ModuleType(stub))
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    return mamba_chunk_scan_combined


def case_mamba2_ssd(cfg):
    import torch, torch.nn.functional as F
    B, T, H, P, N, G, CL = cfg["B"], cfg["T"], cfg["H"], cfg["P"], cfg["N"], cfg["G"], cfg["chunk"]
    x = torch.randn(B, T, H, P, device="cuda", dtype=torch.bfloat16)
    dt = F.softplus(torch.randn(B, T, H, device="cuda") - 2.0)
    A = -torch.exp(torch.empty(H, device="cuda").uniform_(0, 2.7))
    Bg = torch.randn(B, T, G, N, device="cuda", dtype=torch.bfloat16)
    Cg = torch.randn(B, T, G, N, device="cuda", dtype=torch.bfloat16)

    def eager(x, dt, A, Bg, Cg):
        rep = H // G
        Bh = Bg.repeat_interleave(rep, dim=2).float(); Ch = Cg.repeat_interleave(rep, dim=2).float()
        return ssd_minimal(x.float() * dt[..., None], A[None, None] * dt, Bh, Ch, CL).to(x.dtype)

    with torch.no_grad():
        ref = eager(x, dt, A, Bg, Cg)
    comp = torch.compile(eager, dynamic=False)
    impls = {"eager_ref": lambda: eager(x, dt, A, Bg, Cg), "compile_ref": lambda: comp(x, dt, A, Bg, Cg)}
    notes = {}
    try:
        mcs = _import_mamba_triton()
        impls["mamba_ssm_triton"] = lambda: mcs(x, dt, A, Bg, Cg, chunk_size=CL)
    except Exception as e:
        notes["mamba_ssm_import"] = f"{type(e).__name__}: {str(e)[:200]}"
    try:
        from fla.ops.simple_gla import chunk_simple_gla
        rep = H // G
        Bh = Bg.repeat_interleave(rep, dim=2).contiguous(); Ch = Cg.repeat_interleave(rep, dim=2).contiguous()
        xd = (x.float() * dt[..., None]).to(x.dtype)
        gl = (A[None, None] * dt).contiguous()
        impls["fla_simple_gla"] = lambda: chunk_simple_gla(Ch, Bh, xd, g=gl, scale=1.0)
    except Exception as e:
        notes["fla_import"] = f"{type(e).__name__}: {str(e)[:200]}"

    def outs(n):
        o = impls[n]()
        return o[0] if isinstance(o, tuple) else o

    min_bytes = 2 * B * T * (2 * H * P + 2 * G * N) + 4 * B * T * H
    return {"impls": _measure(impls, ref, outs, min_bytes, _peak(cfg["_gpu"]), graph=False, iters=20), **notes}


# ----------------------------------------------------------------------------- driver
CASES = {
    # Qwen3.5-4B/9B/35B-A3B and Qwen3-Next: Hk=16, Hv=32; Qwen3.5-0.8B/2B: Hk=Hv=16
    "gdn_prefill": [dict(B=1, T=4096, Hk=16, Hv=32), dict(B=1, T=4096, Hk=16, Hv=16), dict(B=4, T=1024, Hk=16, Hv=32)],
    "gdn_decode_core": [dict(B=1, Hk=16, Hv=32), dict(B=32, Hk=16, Hv=32), dict(B=256, Hk=16, Hv=32)],
    "gdn_decode_chain": [dict(B=1, Hk=16, Hv=32), dict(B=32, Hk=16, Hv=32), dict(B=256, Hk=16, Hv=32),
                         dict(B=1, Hk=16, Hv=16)],
    # Granite-4.0-H-tiny (H=48,P=64,G=1) and Nemotron-Nano-9B-v2 (H=128,P=80,G=8); N=128
    "mamba2_ssd": [dict(B=1, T=4096, H=48, P=64, N=128, G=1, chunk=256),
                   dict(B=1, T=4096, H=128, P=80, N=128, G=8, chunk=128)],
}
FUNCS = {"gdn_prefill": case_gdn_prefill, "gdn_decode_core": case_gdn_decode_core,
         "gdn_decode_chain": case_gdn_decode_chain, "mamba2_ssd": case_mamba2_ssd}


def _run(job):
    import traceback, torch, triton
    name, cfg = job
    cfg = {**cfg, "_gpu": torch.cuda.get_device_name()}
    t0 = time.time()
    try:
        res = FUNCS[name](cfg)
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {str(e)[:400]}", "tb": traceback.format_exc()[-1500:]}
    return json.loads(json.dumps({"case": name, "cfg": cfg, "torch": str(torch.__version__),
                                  "triton": str(triton.__version__), "wall_s": round(time.time() - t0, 1), **res}))


@app.function(image=image, gpu="L4", timeout=1800, max_containers=12)
def bench_L4(job):
    return _run(job)


@app.function(image=image, gpu="H100!", timeout=1800, max_containers=12)
def bench_H100(job):
    return _run(job)


@app.function(image=image, volumes={"/results": results_vol})
def save(rows: list, tag: str) -> str:
    import os
    os.makedirs("/results/triage", exist_ok=True)
    p = f"/results/triage/{tag}.json"
    json.dump(rows, open(p, "w"), indent=1)
    results_vol.commit()
    return p


@app.local_entrypoint()
def main(gpu: str = "L4", cases: str = ""):
    fn = {"L4": bench_L4, "H100!": bench_H100, "H100": bench_H100}[gpu]
    names = [c for c in (cases.split(",") if cases else CASES)]
    jobs = [(n, c) for n in names for c in CASES[n]]
    t0 = time.time()
    rows = list(fn.map(jobs, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"error": repr(r)[:500]} for r in rows]
    tag = f"ops_{gpu.strip('!')}_{time.strftime('%m%d_%H%M%S')}"
    local = f"triage/results/{tag}.json"
    import os
    os.makedirs("triage/results", exist_ok=True)
    json.dump(rows, open(local, "w"), indent=1)
    print(f"{len(jobs)} cases on {gpu} in {time.time() - t0:.0f}s -> {local}, volume: {save.remote(rows, tag)}")

