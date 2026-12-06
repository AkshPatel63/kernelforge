"""Runtime share of Gated DeltaNet kernels in real Qwen3.5 serving (vLLM, CUDA graphs + torch.compile as shipped).

    modal run triage/profile_qwen35.py --model Qwen/Qwen3.5-2B

Profiles a prefill-dominated and a decode-dominated workload with vLLM's torch profiler, then buckets GPU
kernel time into GEMM / attention / GDN (linear-attention path) / other.
"""
import json
import time

import modal

app = modal.App("kernelopt-triage-qwen35")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)
hf_cache = modal.Volume.from_name("hf-cache-kernelopt", create_if_missing=True)

GDN_KEYS = ("gated_delta", "gdn", "recurrent", "causal_conv1d", "solve_tril", "chunk_local_cumsum", "chunk_fwd",
            "chunk_scaled_dot", "wy_", "recompute_w_u", "l2norm", "layer_norm_gated", "rmsnorm_gated",
            "norm_gated", "fused_sigmoid_gating", "chunk_gated")


def _bucket(name: str) -> str:
    n = name.lower()
    if any(k in n for k in GDN_KEYS):
        return "gdn_path"
    if any(k in n for k in ("flash", "fmha", "attn", "attention", "paged")):
        return "attention"
    if any(k in n for k in ("gemm", "cutlass", "xmma", "nvjet", "cublas", "sm90_", "matmul", "splitk", "marlin", "moe")):
        return "gemm/moe"
    return "other"


def _parse_traces(d):
    import glob, gzip, os
    files = glob.glob(os.path.join(d, "**", "*.json*"), recursive=True)
    tot, buckets, top = 0.0, {}, {}
    for f in files:
        op = gzip.open if f.endswith(".gz") else open
        try:
            tr = json.load(op(f, "rt"))
        except Exception:
            continue
        for e in tr.get("traceEvents", []):
            if e.get("cat") != "kernel" or "dur" not in e:
                continue
            b = _bucket(e["name"]); d_ = float(e["dur"])
            buckets[b] = buckets.get(b, 0) + d_; tot += d_
            top[e["name"][:90]] = top.get(e["name"][:90], 0) + d_
    return {"files": len(files), "kernel_ms": round(tot / 1e3, 2),
            "share_pct": {k: round(100 * v / tot, 1) for k, v in sorted(buckets.items(), key=lambda x: -x[1])} if tot else {},
            "top": [(k, _bucket(k), round(100 * v / tot, 1)) for k, v in sorted(top.items(), key=lambda x: -x[1])[:14]] if tot else []}


@app.function(image=image, gpu="H100!", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def profile(model: str, workload: str, batch: int):
    import os, shutil, traceback
    prof_dir = f"/tmp/prof_{workload}_{batch}"
    shutil.rmtree(prof_dir, ignore_errors=True)
    os.environ["VLLM_TORCH_PROFILER_DIR"] = prof_dir  # older vLLM; newer reads profiler_config below
    import vllm
    from vllm import LLM, SamplingParams
    out = {"model": model, "workload": workload, "batch": batch, "vllm": vllm.__version__}
    kw = dict(model=model, max_model_len=8192, gpu_memory_utilization=0.85, max_num_seqs=max(batch, 8))
    try:
        try:
            llm = LLM(**kw, profiler_config={"profiler": "torch", "torch_profiler_dir": prof_dir})
        except TypeError:
            llm = LLM(**kw)
        import random
        random.seed(0)
        if workload == "prefill":
            plen, gen = 4096, 1
        else:
            plen, gen = 256, 128
        prompts = [{"prompt_token_ids": [random.randint(1000, 20000) for _ in range(plen)]} for _ in range(batch)]
        sp = SamplingParams(max_tokens=gen, ignore_eos=True, temperature=0.0)
        llm.generate(prompts[: min(batch, 2)], sp, use_tqdm=False)  # warmup
        t0 = time.time(); llm.generate(prompts, sp, use_tqdm=False); out["wall_s"] = round(time.time() - t0, 3)
        if workload == "decode":
            out["approx_ms_per_decode_step"] = round(1e3 * out["wall_s"] / gen, 3)
        llm.start_profile()
        llm.generate(prompts, sp, use_tqdm=False)
        llm.stop_profile()
        time.sleep(5)
        out["profile"] = _parse_traces(prof_dir)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        out["tb"] = traceback.format_exc()[-1500:]
    hf_cache.commit()
    return json.dumps(out)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-2B"):
    import os
    jobs = [(model, "prefill", 1), (model, "prefill", 8), (model, "decode", 1), (model, "decode", 64)]
    rows = [json.loads(r) for r in profile.starmap(jobs)]
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/qwen35_{model.split('/')[-1]}_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(rows, open(p, "w"), indent=1)
    for r in rows:
        print(f"\n## {r['workload']} B={r['batch']} vllm={r.get('vllm')} wall={r.get('wall_s')}s step={r.get('approx_ms_per_decode_step')}ms")
        if "error" in r:
            print("ERROR", r["error"], r.get("tb", "")[-600:]); continue
        pr = r.get("profile", {})
        print("  files", pr.get("files"), "kernel_ms", pr.get("kernel_ms"), "share", pr.get("share_pct"))
        for t in pr.get("top", []):
            print("   ", t)
    print("->", p)
