"""Triage: BigVGAN v2 vocoder (used by many TTS stacks). eager vs torch.compile vs NVIDIA's fused CUDA
anti-aliased-activation kernel, full model, plus the share of time spent in the activation path.

    modal run triage/bench_vocoder.py

Separate image: the CUDA kernel is JIT-built with nvcc, which must match torch's CUDA major version.
"""
import json
import time

import modal

app = modal.App("kernelopt-triage-vocoder")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("ninja", "huggingface_hub", "numpy", "scipy", "librosa", "soundfile", "matplotlib")
    .run_commands("git clone --depth 1 https://github.com/NVIDIA/BigVGAN /opt/BigVGAN")
)


def _bench(fn, iters=20, warmup=3):
    import statistics, torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); ts.append((s, e))
    torch.cuda.synchronize()
    return round(statistics.median(s.elapsed_time(e) for s, e in ts), 3)  # ms


def _kernel_share(fn):
    """Share of GPU kernel time by coarse category (conv / activation-ish / other)."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    tot, cats, top = 0.0, {}, {}
    for e in prof.events():
        if e.device_type.name != "CUDA":
            continue
        d = e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
        n = e.name.lower()
        c = ("conv/gemm" if any(s in n for s in ("conv", "gemm", "cutlass", "sm80", "sm90", "cudnn", "implicit", "xmma"))
             else "anti_alias_act" if "anti_alias" in n
             else "other")
        cats[c] = cats.get(c, 0) + d; tot += d
        top[e.name[:80]] = top.get(e.name[:80], 0) + d
    return ({k: round(100 * v / tot, 1) for k, v in cats.items()},
            [(k, round(100 * v / tot, 1)) for k, v in sorted(top.items(), key=lambda x: -x[1])[:8]])


def _load(bigvgan, model_id, use_cuda_kernel):
    """BigVGAN's _from_pretrained still wants proxies/resume_download, which new huggingface_hub no longer passes."""
    return bigvgan.BigVGAN._from_pretrained(
        model_id=model_id, revision=None, cache_dir=None, force_download=False, proxies=None, resume_download=False,
        local_files_only=False, token=None, use_cuda_kernel=use_cuda_kernel)


@app.function(image=image, gpu="H100!", timeout=1800)
def vocoder(model_id: str = "nvidia/bigvgan_v2_24khz_100band_256x", seconds: float = 10.0):
    import sys, traceback, torch
    sys.path.insert(0, "/opt/BigVGAN")
    # BigVGAN's JIT build only emits sm_80 code; add the arch of the GPU we are actually on (sm_90 on H100).
    import glob, re
    major, minor = torch.cuda.get_device_capability()
    for lp in glob.glob("/opt/BigVGAN/alias_free_activation/cuda/load.py"):
        src = open(lp).read()
        tgt = f"arch=compute_{major}{minor},code=sm_{major}{minor}"
        if tgt not in src:
            src = src.replace('cc_flag.append("arch=compute_80,code=sm_80")',
                              f'cc_flag.append("arch=compute_80,code=sm_80"); cc_flag.extend(["-gencode", "{tgt}"])')
            open(lp, "w").write(src)
    gencode_lines = [l.strip() for l in open(lp).read().splitlines() if "arch=" in l]
    import bigvgan
    out = {"model": model_id, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
           "bigvgan_gencode": gencode_lines}
    m = _load(bigvgan, model_id, False).cuda().eval()
    m.remove_weight_norm()
    h = m.h
    frames = int(seconds * h.sampling_rate / h.hop_size)
    mel = torch.randn(1, h.num_mels, frames, device="cuda") * 0.5 - 4
    out["frames"] = frames
    with torch.inference_mode():
        ref = m(mel)
        out["eager_ms"] = _bench(lambda: m(mel))
        out["eager_share"], out["eager_top"] = _kernel_share(lambda: m(mel))
        try:
            mc = torch.compile(m, dynamic=False)
            t0 = time.time(); oc = mc(mel); out["compile_warmup_s"] = round(time.time() - t0, 1)
            out["compile_rel_l2"] = round(((oc - ref).norm() / ref.norm()).item(), 6)
            out["compile_ms"] = _bench(lambda: mc(mel))
            out["compile_share"], out["compile_top"] = _kernel_share(lambda: mc(mel))
        except Exception as e:
            out["compile_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            mk = _load(bigvgan, model_id, True).cuda().eval()
            mk.remove_weight_norm()
            ok = mk(mel)
            out["cuda_kernel_rel_l2"] = round(((ok - ref).norm() / ref.norm()).item(), 6)
            out["cuda_kernel_ms"] = _bench(lambda: mk(mel))
            out["cuda_kernel_share"], out["cuda_kernel_top"] = _kernel_share(lambda: mk(mel))
        except Exception as e:
            out["cuda_kernel_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            out["tb"] = traceback.format_exc()[-1200:]
    out["audio_s_per_gpu_s_compile"] = round(seconds / (out.get("compile_ms", 1e9) / 1e3), 1)
    return json.dumps(out)


@app.local_entrypoint()
def main():
    import os
    r = json.loads(vocoder.remote())
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/vocoder_H100_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(r, open(p, "w"), indent=1)
    print(json.dumps(r, indent=1))
