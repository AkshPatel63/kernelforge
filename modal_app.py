"""Modal app: GPU evaluation fan-out + a detached ShinkaEvolve orchestrator.

    modal deploy modal_app.py                                        # once (and after code changes)
    modal run modal_app.py::baseline --problem bigvgan_act --gpu H100   # seed vs eager / compile / vendor kernel
    modal run modal_app.py::evaluate_file --problem bigvgan_act --path k.py --gpu H100
    python launch_shinka.py --tag noah-1 --generations 300            # start a detached evolution run

How Modal is used (the story for the judges):
    * evaluate_<GPU>  - one GPU container per candidate; Shinka's async pipeline keeps up to N of them busy.
                        Separate functions per GPU type (H100 / A100 / L4) let one candidate be timed on
                        several GPU generations at once.
    * run_shinka      - the whole evolutionary search runs ON Modal, detached (CPU container); results are
                        synced to a Volume every minute so dashboards and teammates can read them live.
    * Model APIs      - the LLM mutation operators (DeepSeek / Kimi) are Modal shared endpoints.
    * Secret          - the Model API proxy token lives in a Modal Secret, never in code or images.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal  # noqa: E402

APP_NAME = "autoresearch-kernels"
MAX_GPUS = int(os.environ.get("MAX_GPUS", "16"))
RESULTS = "/results"
SEED = "@seed"  # candidate_src placeholder: "use the problem's seed program"

app = modal.App(APP_NAME)
results_vol = modal.Volume.from_name("autoresearch-results", create_if_missing=True)

BIGVGAN_REV = "7d2b454564a6c7d014227f635b7423881f14bdac"
# NVIDIA's build script only emits sm_70/sm_80 code; add A10 (86), L4 (89) and H100 (90).
_PATCH_LOAD = (
    "python - <<'EOF'\n"
    "p = '/opt/BigVGAN/alias_free_activation/cuda/load.py'\n"
    "s = open(p).read()\n"
    "old = 'cc_flag.append(\"arch=compute_80,code=sm_80\")'\n"
    "assert old in s, 'BigVGAN load.py changed'\n"
    "extra = ''.join(f'; cc_flag.extend([\"-gencode\", \"arch=compute_{a},code=sm_{a}\"])' for a in (86, 89, 90, 100))\n"
    "open(p, 'w').write(s.replace(old, old + extra))\n"
    "print('patched gencode')\n"
    "EOF"
)

DDETR_REV = "11169a60c33333af00a4849f1808023eba96a931"  # fundamentalvision/Deformable-DETR
_PATCH_DDETR = (
    "python - <<'EOF'\n"
    "import glob\n"
    "n = 0\n"
    "for p in glob.glob('/opt/Deformable-DETR/models/ops/src/**/*', recursive=True):\n"
    "    if not p.endswith(('.cpp', '.h', '.cu', '.cuh')):\n"
    "        continue\n"
    "    s = open(p).read()\n"
    "    t = s.replace('.type().is_cuda()', '.is_cuda()')\n"
    "    t = t.replace('AT_DISPATCH_FLOATING_TYPES(value.type(),', 'AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),')\n"
    "    t = t.replace('.data<scalar_t>()', '.data_ptr<scalar_t>()')\n"
    "    if t != s:\n"
    "        open(p, 'w').write(t); n += 1\n"
    "assert n > 0, 'Deformable-DETR sources changed'\n"
    "print('files patched:', n)\n"
    "EOF"
)

# Evaluation image: CUDA devel (nvcc for NVIDIA's BigVGAN kernel) + torch/triton, kernel pre-built for 4 archs.
eval_base = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("ninja", "numpy")
    .run_commands(
        "git clone https://github.com/NVIDIA/BigVGAN /opt/BigVGAN && cd /opt/BigVGAN && git checkout -q " + BIGVGAN_REV,
        _PATCH_LOAD,
        "cd /opt/BigVGAN && python -c \"from alias_free_activation.cuda import load; load.load(); print('BigVGAN CUDA ext built')\"",
        gpu="L4",
    )
    # Baseline for problem msdeform_attn: the Deformable DETR authors' CUDA kernel (2020). API-compat-only source
    # edits so it builds against torch 2.9; kernel code untouched. Built for T4/A100/A10/L4/H100.
    .pip_install("setuptools", "wheel")
    .run_commands(
        "git clone https://github.com/fundamentalvision/Deformable-DETR /opt/Deformable-DETR && cd /opt/Deformable-DETR"
        " && git checkout -q " + DDETR_REV,
        _PATCH_DDETR,
    )
    .run_commands(
        "cd /opt/Deformable-DETR/models/ops && TORCH_CUDA_ARCH_LIST='7.5;8.0;8.6;8.9;9.0;10.0' CC=gcc CXX=g++ "
        "LDSHARED='g++ -shared' LDCXXSHARED='g++ -shared' python setup.py build_ext --inplace > /opt/msda_build.log 2>&1"
        " || (tail -n 40 /opt/msda_build.log; exit 1)",
        "cd /opt/Deformable-DETR/models/ops && python -c \"import torch, MultiScaleDeformableAttention as m; print('MSDA ext built', m.__file__)\"",
        gpu="L4",
    )
)
eval_image = eval_base.add_local_python_source("autoresearch")

# Orchestrator image: ShinkaEvolve + our thin Modal client evaluate.py (no GPU, no torch).
SHINKA_MODELS_PRICING = [  # model_name,provider,in,out,... (USD / Mtok, Modal Model APIs pricing page)
    'deepseek-ai/DeepSeek-V4.1-Flash-1017,local,0.25,1.0,,,," False"," 0"," 0"',
    'moonshotai/Kimi-K3.1-Pro,local,2.0,10.0,,,," True"," 0"," 0"',
    'moonshotai/Kimi-K3,local,3.0,15.0,,,," True"," 0"," 0"',
]
shinka_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("shinka-evolve==0.0.7", "modal")
    .run_commands(
        "python - <<'EOF'\n"
        "import shinka, os\n"
        "p = os.path.join(os.path.dirname(shinka.__file__), 'llm', 'providers', 'pricing.csv')\n"
        "rows = " + json.dumps(SHINKA_MODELS_PRICING) + "\n"
        "open(p, 'a').write('\\n'.join(rows) + '\\n')\n"
        "print('pricing rows added')\n"
        "EOF"
    )
    .add_local_dir(str(Path(__file__).resolve().parent / "shinka_task"), "/task")
)


def _evaluate(job: dict) -> dict:
    from autoresearch.evaluator import evaluate_isolated

    if job.get("candidate_src") == SEED:  # resolved here so the laptop does not need torch
        from autoresearch.problems import get_problem

        job = {**job, "candidate_src": get_problem(job["problem"]).seed_src}
    return evaluate_isolated(**job)


_eval_kw = dict(image=eval_image, timeout=900, max_containers=MAX_GPUS, scaledown_window=120, retries=1)


@app.function(gpu="H100!", **_eval_kw)  # '!' = never silently upgraded to H200 (would change timings)
def evaluate_H100(job: dict) -> dict:
    return _evaluate(job)


@app.function(gpu="A100-80GB", **_eval_kw)
def evaluate_A100(job: dict) -> dict:
    return _evaluate(job)


@app.function(gpu="L4", **_eval_kw)
def evaluate_L4(job: dict) -> dict:
    return _evaluate(job)


@app.function(gpu="B200", **_eval_kw)
def evaluate_B200(job: dict) -> dict:
    return _evaluate(job)


EVAL_FNS = {"H100": evaluate_H100, "A100": evaluate_A100, "L4": evaluate_L4, "B200": evaluate_B200}


@app.function(image=shinka_image, secrets=[modal.Secret.from_name("autoresearch-llm")],
              volumes={RESULTS: results_vol}, timeout=12 * 3600, cpu=4.0, memory=8192)
def run_shinka(cfg: dict) -> dict:
    """The whole ShinkaEvolve search, detached on Modal. DB lives on local disk, synced to the Volume."""
    import shutil
    import sqlite3
    import threading

    tag = cfg["tag"]
    work = Path("/tmp/run")
    shutil.copytree("/task", work, dirs_exist_ok=True)
    os.chdir(work)
    os.environ["EVAL_GPU"] = cfg.get("gpu", "H100")
    os.environ["EVAL_APP"] = APP_NAME
    os.environ["EVAL_PROBLEM"] = cfg.get("problem", "bigvgan_act")
    dest = Path(RESULTS) / "shinka" / tag
    stop = threading.Event()

    def sync():
        dest.mkdir(parents=True, exist_ok=True)
        res = work / "results"
        if not res.exists():
            return
        for f in res.rglob("*"):
            if f.is_file() and f.suffix not in (".sqlite", ".sqlite-wal", ".sqlite-shm"):
                out = dest / f.relative_to(res)
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists() or out.stat().st_mtime < f.stat().st_mtime:
                    shutil.copy2(f, out)
        for db in res.rglob("*.sqlite"):  # consistent snapshot of a live SQLite DB
            out = dest / db.relative_to(res)
            out.parent.mkdir(parents=True, exist_ok=True)
            src, dst = sqlite3.connect(db), sqlite3.connect(str(out) + ".tmp")
            src.backup(dst)
            dst.close(); src.close()
            os.replace(str(out) + ".tmp", out)
        json.dump({**cfg, "synced_at": time.time()}, open(dest / "run_cfg.json", "w"))
        results_vol.commit()

    def loop():
        while not stop.wait(60):
            try:
                sync()
            except Exception as e:  # never kill the run because of a sync hiccup
                print("sync failed:", e)

    threading.Thread(target=loop, daemon=True).start()
    sys.path.insert(0, str(work))
    from run_evo import run  # shinka_task/run_evo.py

    try:
        out = run(cfg, results_dir=str(work / "results"))
    finally:
        stop.set()
        sync()
    return out


# ----------------------------------------------------------------------------- local entrypoints
@app.local_entrypoint()
def baseline(problem: str = "bigvgan_act", gpu: str = "H100", iters: int = 100):
    """Seed program vs eager, torch.compile and every extra baseline (e.g. the vendor kernel), per shape."""
    r = EVAL_FNS[gpu].remote(dict(problem=problem, candidate_src=SEED, measure_compile=True, baselines="all",
                                  iters=iters, warmup=10, timeout_s=850))
    print(f"ok={r['ok']} stage={r['stage']} gpu={r.get('gpu')} torch={r.get('torch')} triton={r.get('triton')}")
    if not r["ok"]:
        print(r["error"]); return
    if r.get("baseline_errors"):
        print("baseline errors:", r["baseline_errors"])
    for row in r["per_shape"]:
        extras = " | ".join(f"{k[:-3]} {v:.3f}" for k, v in row.items() if k.endswith("_ms") and k not in ("eager_ms", "cand_ms", "compile_ms"))
        print(f"  {row['key']:<24} eager {row['eager_ms']:.3f} | compile {row.get('compile_ms') or float('nan'):.3f} | {extras} ms"
              + "".join(f" | {k}: {v[:120]}" for k, v in row.items() if k.endswith(("_mismatch", "_error"))))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k.endswith("_total_ms") or k.startswith("total_speedup")})
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/baseline_{problem}_{gpu}_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(r, open(p, "w"), indent=1)
    print("->", p)


@app.local_entrypoint()
def evaluate_file(problem: str, path: str, gpu: str = "H100", compile: bool = False):
    """Evaluate a hand-written kernel file against a problem (same checks as the agent faces)."""
    src = Path(path).read_text()
    r = EVAL_FNS[gpu].remote(dict(problem=problem, candidate_src=src, measure_compile=compile, baselines="all",
                                  iters=100, warmup=10, timeout_s=850))
    print(f"ok={r['ok']} stage={r['stage']}")
    if r["ok"]:
        for row in r["per_shape"]:
            print(f"  {row['key']:<24} " + " | ".join(f"{k} {v:.4f}" for k, v in row.items() if k.endswith("_ms") and v is not None),
                  f"| {row.get('cand_pct_bw')}% BW")
        for row in r["per_shape"]:
            for k, v in row.items():
                if k.endswith(("_mismatch", "_error")):
                    print(f"  {row['key'][:40]} {k}: {str(v)[:200]}")
        print({k: v for k, v in r.items() if k.startswith("total_speedup") or k.endswith("_total_ms")})
    else:
        print(r["error"])


# ----------------------------------------------------------------------------- end-to-end validation in BigVGAN
e2e_image = eval_base.pip_install("huggingface_hub", "librosa", "soundfile", "scipy", "matplotlib").add_local_python_source("autoresearch")


@app.function(image=e2e_image, gpu="H100!", timeout=1800, volumes={RESULTS: results_vol})
def e2e_bigvgan(kernel_src: str, model_id: str = "nvidia/bigvgan_v2_24khz_100band_256x", seconds: float = 10.0,
                iters: int = 20, tag: str = "e2e") -> dict:
    """Full BigVGAN forward: eager vs torch.compile vs NVIDIA CUDA kernel vs evolved kernel (in every Activation1d)."""
    import copy
    import importlib.util
    import statistics
    import traceback

    import numpy as np
    import torch

    sys.path.insert(0, "/opt/BigVGAN")
    import bigvgan
    from meldataset import get_mel_spectrogram

    def load(cuda_kernel):
        m = bigvgan.BigVGAN._from_pretrained(
            model_id=model_id, revision=None, cache_dir=None, force_download=False, proxies=None,
            resume_download=False, local_files_only=False, token=None, use_cuda_kernel=cuda_kernel)
        m.remove_weight_norm()
        return m.eval().cuda()

    path = "/tmp/evolved_kernel.py"
    open(path, "w").write(kernel_src)
    spec = importlib.util.spec_from_file_location("evolved_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evolved_kernel"] = mod  # torch.compile re-imports the module of user Triton kernels by name
    spec.loader.exec_module(mod)

    eager = load(False)
    h = eager.h
    out = {"model": model_id, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    # real speech -> mel (falls back to noise if the example download fails)
    try:
        import librosa
        wav, _ = librosa.load(librosa.ex("libri1"), sr=h.sampling_rate, mono=True)
        need = int(seconds * h.sampling_rate)
        wav = np.tile(wav, int(np.ceil(need / len(wav))))[:need]
        mel = get_mel_spectrogram(torch.from_numpy(wav).float()[None], h).cuda()
        out["input"] = "librosa libri1 speech"
    except Exception as e:
        frames = int(seconds * h.sampling_rate / h.hop_size)
        mel = torch.randn(1, h.num_mels, frames, device="cuda") * 0.5 - 4
        out["input"] = f"random mel ({type(e).__name__})"
    out["mel_frames"] = int(mel.shape[-1])
    if out["input"].startswith("librosa"):
        import soundfile as sf
        d = Path(RESULTS) / "e2e" / tag
        d.mkdir(parents=True, exist_ok=True)
        sf.write(str(d / f"{model_id.split('/')[-1]}_original.wav"), wav, h.sampling_rate)

    def patch_evolved(m):
        n = 0
        for sub in m.modules():
            if type(sub).__name__ == "Activation1d":
                assert sub.act.alpha_logscale, "evolved kernel expects log-scale SnakeBeta parameters"
                up, down = sub.upsample.filter, sub.downsample.lowpass.filter
                a = sub.act.alpha.data
                b = (sub.act.beta if hasattr(sub.act, "beta") else sub.act.alpha).data
                sub.forward = (lambda x, up=up, down=down, a=a, b=b: mod.forward(x.contiguous(), up, down, a, b))
                n += 1
        return n

    variants = {"eager": lambda: eager}
    variants["torch_compile"] = lambda: torch.compile(copy.deepcopy(eager))
    variants["nvidia_cuda_kernel"] = lambda: load(True)

    def evolved():
        m = copy.deepcopy(eager)
        out["activations_replaced"] = patch_evolved(m)
        return m

    variants["evolved_kernel"] = evolved
    variants["evolved_kernel+compile"] = lambda: torch.compile(evolved())

    with torch.inference_mode():
        ref = eager(mel).float()
        res = {}
        for name, make in variants.items():
            try:
                m = make()
                y = m(mel).float()
                for _ in range(3):
                    m(mel)
                torch.cuda.synchronize()
                ts = []
                for _ in range(iters):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); m(mel); e.record(); ts.append((s, e))
                torch.cuda.synchronize()
                ms = statistics.median(s.elapsed_time(e) for s, e in ts)
                err = (y - ref)
                res[name] = dict(ms=round(ms, 3), rel_l2_vs_eager=round((err.norm() / ref.norm()).item(), 6),
                                 max_abs_vs_eager=round(err.abs().max().item(), 6),
                                 snr_db_vs_eager=round(10 * np.log10((ref.pow(2).sum() / err.pow(2).sum().clamp_min(1e-30)).item()), 1))
                if name in ("eager", "evolved_kernel", "nvidia_cuda_kernel"):
                    import soundfile as sf
                    d = Path(RESULTS) / "e2e" / tag
                    d.mkdir(parents=True, exist_ok=True)
                    sf.write(str(d / f"{model_id.split('/')[-1]}_{name}.wav"), y.squeeze().cpu().numpy(), h.sampling_rate)
            except Exception as e:
                res[name] = dict(error=f"{type(e).__name__}: {str(e)[:300]}", tb=traceback.format_exc()[-800:])
    results_vol.commit()
    out["variants"] = res
    audio_s = out["mel_frames"] * h.hop_size / h.sampling_rate
    out["audio_s"] = round(audio_s, 2)
    for k, v in res.items():
        if "ms" in v:
            v["x_realtime"] = round(audio_s / (v["ms"] / 1e3), 1)
    return json.loads(json.dumps(out, default=float))  # plain Python only: the laptop has no numpy/torch


@app.function(image=eval_image, gpu="H100!", timeout=900)
def bigbatch_check(kernel_src: str, shapes: list) -> list:
    """Kernel vs reference on serving-size batches where B*C exceeds the CUDA grid-dim-1 limit (65535)."""
    import importlib.util
    import torch
    from autoresearch.problems import bigvgan_act as P
    open("/tmp/k.py", "w").write(kernel_src)
    spec = importlib.util.spec_from_file_location("k", "/tmp/k.py")
    k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
    rows = []
    for B, C, T in shapes:
        g = torch.Generator(device="cuda").manual_seed(0)
        args = P.make_inputs(dict(B=B, C=C, T=T), g, "cuda", torch.float32, "normal")
        with torch.no_grad():
            ref = P.reference(*args); y = k.forward(*args)
        torch.cuda.synchronize()
        rows.append(dict(shape=[B, C, T], rows=B * C, rel_l2=float((y - ref).norm() / ref.norm()),
                         max_abs=float((y - ref).abs().max()), finite=bool(torch.isfinite(y).all())))
    return rows


@app.local_entrypoint()
def bigbatch(kernel: str):
    for r in bigbatch_check.remote(Path(kernel).read_text(), [[48, 1536, 2048], [64, 1536, 1024], [512, 192, 4096], [8, 768, 4000]]):
        print(r)


@app.local_entrypoint()
def e2e(kernel: str, tag: str = "e2e", models: str = "nvidia/bigvgan_v2_24khz_100band_256x,nvidia/bigvgan_v2_22khz_80band_256x",
        gpu: str = "H100"):
    src = Path(kernel).read_text()
    fn = e2e_bigvgan if gpu == "H100" else e2e_bigvgan.with_options(gpu=gpu)
    rows = list(fn.starmap([(src, m, 10.0, 20, tag) for m in models.split(",")]))
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/e2e_{tag}_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(rows, open(p, "w"), indent=1)
    for r in rows:
        print(f"\n== {r['model']} ({r['gpu']}), {r['audio_s']} s audio, input: {r['input']}, "
              f"activations replaced: {r.get('activations_replaced')}")
        for k, v in r["variants"].items():
            if "error" in v:
                print(f"  {k:<24} ERROR {v['error']}")
            else:
                print(f"  {k:<24} {v['ms']:>8.2f} ms  ({v['x_realtime']}x realtime)  rel_l2 {v['rel_l2_vs_eager']:.2e}  "
                      f"max_abs {v['max_abs_vs_eager']:.2e}  SNR {v['snr_db_vs_eager']} dB")
    print("->", p)


@app.function(image=e2e_image, gpu="H100!", timeout=1800)
def profile_bigvgan(kernel_src: str, model_id: str = "nvidia/bigvgan_v2_24khz_100band_256x", seconds: float = 10.0,
                    iters: int = 20) -> dict:
    """Where does the rest of the BigVGAN forward go once the activation is the evolved kernel? Per-layer synchronised
    timers (shares), achieved TFLOPS of every conv group, and whole-model headroom probes (cudnn.benchmark, fp16/bf16)."""
    import collections
    import copy
    import importlib.util
    import statistics

    import numpy as np
    import torch

    sys.path.insert(0, "/opt/BigVGAN")
    import bigvgan
    from meldataset import get_mel_spectrogram

    open("/tmp/evolved_kernel.py", "w").write(kernel_src)
    spec = importlib.util.spec_from_file_location("evolved_kernel", "/tmp/evolved_kernel.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evolved_kernel"] = mod
    spec.loader.exec_module(mod)

    base = bigvgan.BigVGAN._from_pretrained(
        model_id=model_id, revision=None, cache_dir=None, force_download=False, proxies=None,
        resume_download=False, local_files_only=False, token=None, use_cuda_kernel=False)
    base.remove_weight_norm()
    base = base.eval().cuda()
    h = base.h
    import librosa
    wav, _ = librosa.load(librosa.ex("libri1"), sr=h.sampling_rate, mono=True)
    need = int(seconds * h.sampling_rate)
    wav = np.tile(wav, int(np.ceil(need / len(wav))))[:need]
    mel = get_mel_spectrogram(torch.from_numpy(wav).float()[None], h).cuda()

    def patched():
        m = copy.deepcopy(base)
        for sub in m.modules():
            if type(sub).__name__ == "Activation1d":
                up, down = sub.upsample.filter, sub.downsample.lowpass.filter
                a = sub.act.alpha.data
                b = (sub.act.beta if hasattr(sub.act, "beta") else sub.act.alpha).data
                sub.forward = (lambda x, up=up, down=down, a=a, b=b: mod.forward(x.float().contiguous(), up, down, a, b))
        return m

    def timeit(fn, n=iters):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); ts.append((s, e))
        torch.cuda.synchronize()
        return statistics.median(s.elapsed_time(e) for s, e in ts)

    out = {"model": model_id, "gpu": torch.cuda.get_device_name(), "mel_frames": int(mel.shape[-1]),
           "flags": dict(cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                         matmul_tf32=torch.backends.cuda.matmul.allow_tf32)}
    with torch.inference_mode():
        ref = base(mel).float()
        m = patched()
        out["total_ms"] = timeit(lambda: m(mel))

        # ---- per-layer shares (synchronised hooks: inflates absolute time a bit, shares are what matters)
        acc = collections.defaultdict(lambda: [0.0, 0, 0.0])  # key -> [seconds, calls, flops]
        t0 = {}

        def pre(mod_, inp):
            torch.cuda.synchronize()
            t0[id(mod_)] = time.perf_counter()

        def post(mod_, inp, outp):
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0[id(mod_)]
            x = inp[0]
            cls = type(mod_).__name__
            if cls in ("Conv1d", "ConvTranspose1d"):
                k, d = mod_.kernel_size[0], mod_.dilation[0]
                key = f"{cls} Cin={mod_.in_channels} Cout={mod_.out_channels} T={x.shape[-1]} k={k}"
                tout = outp.shape[-1] if cls == "Conv1d" else x.shape[-1]
                flops = 2.0 * mod_.in_channels * mod_.out_channels * k * tout / mod_.groups
            else:
                key = f"Activation1d C={x.shape[1]} T={x.shape[-1]}"
                flops = 0.0
            a = acc[key]
            a[0] += dt; a[1] += 1; a[2] += flops

        hooks = []
        for sub in m.modules():
            if type(sub).__name__ in ("Conv1d", "ConvTranspose1d", "Activation1d"):
                hooks.append(sub.register_forward_pre_hook(pre))
                hooks.append(sub.register_forward_hook(post))
        reps = 5
        m(mel)
        acc.clear()
        torch.cuda.synchronize()
        s = time.perf_counter()
        for _ in range(reps):
            m(mel)
        torch.cuda.synchronize()
        hooked_total = (time.perf_counter() - s) / reps * 1e3
        for hk in hooks:
            hk.remove()
        layers = [dict(layer=k, ms=round(v[0] / reps * 1e3, 4), calls=v[1] // reps,
                       tflops=round(v[2] / v[0] / 1e12, 1) if v[2] else None) for k, v in acc.items()]
        layers.sort(key=lambda r: -r["ms"])
        out["hooked_total_ms"] = round(hooked_total, 3)
        out["layers"] = layers
        by = collections.defaultdict(float)
        for r in layers:
            by[r["layer"].split()[0]] += r["ms"]
        by["other (adds, python, launch)"] = hooked_total - sum(by.values())
        out["by_class_ms"] = {k: round(v, 3) for k, v in by.items()}

        # ---- whole-model headroom probes (all with the evolved activation kernel, which stays fp32)
        def probe(name, fn, model=None):
            try:
                mm = model or m
                y = fn(mm).float()
                err = y - ref
                out.setdefault("probes", {})[name] = dict(
                    ms=round(timeit(lambda: fn(mm)), 3),
                    rel_l2=float(err.norm() / ref.norm()),
                    snr_db=round(float(10 * torch.log10(ref.pow(2).sum() / err.pow(2).sum().clamp_min(1e-30))), 1))
            except Exception as e:
                out.setdefault("probes", {})[name] = dict(error=f"{type(e).__name__}: {str(e)[:200]}")

        probe("fp32 (as measured before)", lambda mm: mm(mel))
        torch.backends.cudnn.benchmark = True
        probe("fp32 + cudnn.benchmark", lambda mm: mm(mel))

        def ac(dtype):
            def f(mm):
                with torch.autocast("cuda", dtype=dtype):
                    return mm(mel)
            return f

        probe("fp16 convs (autocast) + cudnn.benchmark", ac(torch.float16))
        probe("bf16 convs (autocast) + cudnn.benchmark", ac(torch.bfloat16))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        probe("fp32 strict (TF32 off)", lambda mm: mm(mel))
        torch.backends.cudnn.allow_tf32 = True
        cm = torch.compile(patched(), mode="max-autotune")
        probe("fp32 + compile max-autotune (CUDA graphs)", lambda mm: mm(mel), cm)
    return json.loads(json.dumps(out, default=float))


@app.local_entrypoint()
def profile_vocoder(kernel: str = "kernels/main1_gen85_gridfix.py", model: str = "nvidia/bigvgan_v2_24khz_100band_256x"):
    r = profile_bigvgan.remote(Path(kernel).read_text(), model)
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/profile_bigvgan_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(r, open(p, "w"), indent=1)
    print(f"{r['model']} on {r['gpu']}: {r['total_ms']:.2f} ms unhooked, {r['hooked_total_ms']:.2f} ms with timers; flags {r['flags']}")
    print("by class:", r["by_class_ms"])
    for row in r["layers"][:22]:
        print(f"  {row['ms']:>7.3f} ms  x{row['calls']:<3} {row['layer']:<52} {('%.0f TFLOPS' % row['tflops']) if row['tflops'] else ''}")
    for k, v in r.get("probes", {}).items():
        print(f"  probe {k:<44}", v)
    print("->", p)


# ----------------------------------------------------------------------------- end-to-end validation: deformable attention
_PREFETCH_MSDA = (
    "python - <<'EOF'\n"
    "from huggingface_hub import snapshot_download\n"
    "for m in ('IDEA-Research/grounding-dino-tiny', 'facebook/mask2former-swin-tiny-coco-instance'):\n"
    "    print(m, snapshot_download(m, allow_patterns=['*.json', '*.txt', '*.safetensors']))\n"
    "import urllib.request\n"
    "urllib.request.urlretrieve('http://images.cocodataset.org/val2017/000000039769.jpg', '/opt/cats.jpg')\n"
    "EOF"
)
e2e_msda_image = (
    eval_base.pip_install("torchvision==0.24.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.26.0", "huggingface_hub", "pillow", "scipy", "timm")
    .run_commands(_PREFETCH_MSDA)
    .add_local_python_source("autoresearch")
)
MSDA_MODELS = {"grounding_dino": "IDEA-Research/grounding-dino-tiny",
               "mask2former": "facebook/mask2former-swin-tiny-coco-instance"}


@app.function(image=e2e_msda_image, gpu="H100!", timeout=3000)
def e2e_msdeform(kernel_src: str, model_key: str = "grounding_dino", batch: int = 1, iters: int = 20,
                 with_compile: bool = True) -> dict:
    """Full Grounding DINO / Mask2Former forward (HF transformers, fp32, 800x1333): HF's pure-PyTorch deformable
    attention vs torch.compile vs the 2020 Deformable-DETR CUDA kernel vs the evolved kernel, patched into the model."""
    import importlib.util
    import statistics
    import traceback

    import torch
    from PIL import Image

    from autoresearch.problems.msdeform_attn import _ddetr_cuda_kernel

    open("/tmp/evolved_kernel.py", "w").write(kernel_src)
    spec = importlib.util.spec_from_file_location("evolved_kernel", "/tmp/evolved_kernel.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evolved_kernel"] = mod
    spec.loader.exec_module(mod)

    mid = MSDA_MODELS[model_key]
    img = Image.open("/opt/cats.jpg").convert("RGB").resize((1333, 800), Image.BICUBIC)
    if model_key == "grounding_dino":
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        import transformers.models.grounding_dino.modeling_grounding_dino as hf_mod
        proc = AutoProcessor.from_pretrained(mid)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(mid)
        inputs = proc(images=[img] * batch, text=["a cat. a remote control."] * batch, return_tensors="pt")
        out_keys = ("logits", "pred_boxes")
    else:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        import transformers.models.mask2former.modeling_mask2former as hf_mod
        proc = AutoImageProcessor.from_pretrained(mid)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(mid)
        inputs = proc(images=[img] * batch, size={"shortest_edge": 800, "longest_edge": 1333}, return_tensors="pt")
        out_keys = ("class_queries_logits", "masks_queries_logits")
    model = model.float().cuda().eval()
    inputs = {k: v.cuda() for k, v in dict(inputs).items() if torch.is_tensor(v)}

    def as_levels(ss):
        return tuple((int(h), int(w)) for h, w in (ss.tolist() if torch.is_tensor(ss) else ss))

    stats = {"calls": 0, "levels_arg_type": None}

    def adapt(kernel):
        """Wrap a kernel with our problem signature so it can replace HF's core function / module."""
        def gdino(value, value_spatial_shapes, value_spatial_shapes_list, level_start_index, sampling_locations,
                  attention_weights, im2col_step=None):
            stats["calls"] += 1
            return kernel(value.contiguous(), as_levels(value_spatial_shapes_list), sampling_locations.contiguous(),
                          attention_weights.contiguous())

        def generic(value, value_spatial_shapes, sampling_locations, attention_weights):
            stats["calls"] += 1
            stats["levels_arg_type"] = type(value_spatial_shapes).__name__
            return kernel(value.contiguous(), as_levels(value_spatial_shapes), sampling_locations.contiguous(),
                          attention_weights.contiguous())
        return gdino, generic

    core_modules = [m for m in model.modules() if type(m).__name__ == "MultiScaleDeformableAttention"]
    orig_fn = getattr(hf_mod, "multi_scale_deformable_attention", None)

    def patch(kernel):
        # opaque to torch.compile (like a C extension): Dynamo must not try to trace the Triton launcher
        gdino, generic = adapt(torch.compiler.disable(kernel))
        for m in core_modules:
            m.forward = gdino
        if orig_fn is not None:
            hf_mod.multi_scale_deformable_attention = generic

    def unpatch():
        for m in core_modules:
            if "forward" in m.__dict__:
                del m.forward
        if orig_fn is not None:
            hf_mod.multi_scale_deformable_attention = orig_fn

    def wall_ms(fn):
        for _ in range(5):
            fn()
        ts = []
        for _ in range(iters):
            torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        return round(statistics.median(ts), 3), round(min(ts), 3)

    out = {"model": mid, "batch": batch, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
           "input": {k: list(v.shape) for k, v in inputs.items()}, "core_module_instances": len(core_modules),
           "has_core_function": orig_fn is not None, "variants": {}}
    with torch.inference_mode():
        ref = model(**inputs)
        ref = {k: ref[k].float().clone() for k in out_keys}

        def measure(name, m=None):
            try:
                mm = m or model
                stats["calls"] = 0
                y = mm(**inputs)
                calls = stats["calls"]
                agree = {}
                for k in out_keys:  # Grounding DINO logits hold -inf for padded text tokens: compare finite entries
                    fin = torch.isfinite(ref[k])
                    yk, rk = torch.where(fin, y[k].float(), 0.0), torch.where(fin, ref[k], 0.0)
                    err = yk - rk
                    agree[k] = dict(rel_l2=float(err.norm() / rk.norm()), max_abs=float(err.abs().max()),
                                    ref_abs_max=float(rk.abs().max()),
                                    nonfinite_pattern_equal=bool((torch.isfinite(y[k]) == fin).all()))
                med, mn = wall_ms(lambda: mm(**inputs))
                out["variants"][name] = dict(ms=med, min_ms=mn, kernel_calls_per_forward=calls, agreement=agree)
                if model_key == "grounding_dino":  # task-level check: the detections themselves
                    try:
                        det = proc.post_process_grounded_object_detection(
                            y, inputs["input_ids"], threshold=0.3, text_threshold=0.25, target_sizes=[(800, 1333)] * batch)[0]
                        order = det["scores"].argsort(descending=True)
                        dets = dict(scores=det["scores"][order].float().cpu().tolist(), boxes=det["boxes"][order].float().cpu().tolist())
                        out["variants"][name]["detections"] = dets
                        r0 = out["variants"].get("hf_eager", {}).get("detections")
                        if r0 and len(r0["scores"]) == len(dets["scores"]) and dets["scores"]:
                            out["variants"][name]["det_vs_eager"] = dict(
                                n=len(dets["scores"]),
                                max_score_diff=max(abs(a - b) for a, b in zip(dets["scores"], r0["scores"])),
                                max_box_diff_px=max(abs(a - b) for x, z in zip(dets["boxes"], r0["boxes"]) for a, b in zip(x, z)))
                        elif r0:
                            out["variants"][name]["det_vs_eager"] = dict(n=len(dets["scores"]), n_eager=len(r0["scores"]))
                    except Exception as e:
                        out["variants"][name]["detections_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            except Exception as e:
                out["variants"][name] = dict(error=f"{type(e).__name__}: {str(e)[:400]}", tb=traceback.format_exc()[-900:])

        measure("hf_eager")
        patch(_ddetr_cuda_kernel())
        measure("ddetr_cuda_kernel_2020")
        patch(mod.forward)
        measure("evolved_kernel")
        out["levels_arg_type"] = stats["levels_arg_type"]
        unpatch()
        measure("hf_eager_again")  # drift check: same config as the first row
        if with_compile:
            t0 = time.time()
            measure("hf_torch_compile", torch.compile(model))
            out["compile_s"] = round(time.time() - t0, 1)
            torch._dynamo.reset()
            patch(mod.forward)
            measure("evolved_kernel+torch_compile", torch.compile(model))
            torch._dynamo.reset()
            patch(_ddetr_cuda_kernel())
            measure("ddetr_cuda_2020+torch_compile", torch.compile(model))
            unpatch()
    return json.loads(json.dumps(out, default=float))


@app.local_entrypoint()
def e2e_msda(kernel: str = "kernels/msdeform_seed_triton.py", tag: str = "seed", batches: str = "1,4", compile: bool = True):
    src = Path(kernel).read_text()
    jobs = [(src, m, int(b), 20, compile and int(b) == 1) for m in MSDA_MODELS for b in batches.split(",")]
    rows = list(e2e_msdeform.starmap(jobs))
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/e2e_msda_{tag}_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(rows, open(p, "w"), indent=1)
    for r in rows:
        print(f"\n== {r['model']} batch {r['batch']} ({r['gpu']}), levels arg: {r.get('levels_arg_type')}")
        base = r["variants"].get("hf_eager", {}).get("ms")
        for k, v in r["variants"].items():
            if "error" in v:
                print(f"  {k:<26} ERROR {v['error'][:200]}")
            else:
                worst = max(a["rel_l2"] for a in v["agreement"].values())
                print(f"  {k:<30} {v['ms']:>8.2f} ms  ({base / v['ms']:.2f}x vs HF eager)  kernel calls {v['kernel_calls_per_forward']}"
                      f"  worst rel_l2 {worst:.1e}  {v.get('det_vs_eager') or v.get('detections_error') or ''}")
    print("->", p)
