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
    "extra = ''.join(f'; cc_flag.extend([\"-gencode\", \"arch=compute_{a},code=sm_{a}\"])' for a in (86, 89, 90))\n"
    "open(p, 'w').write(s.replace(old, old + extra))\n"
    "print('patched gencode')\n"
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


EVAL_FNS = {"H100": evaluate_H100, "A100": evaluate_A100, "L4": evaluate_L4}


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
def evaluate_file(problem: str, path: str, gpu: str = "H100"):
    """Evaluate a hand-written kernel file against a problem (same checks as the agent faces)."""
    src = Path(path).read_text()
    r = EVAL_FNS[gpu].remote(dict(problem=problem, candidate_src=src, measure_compile=False, baselines="nvidia_cuda",
                                  iters=100, warmup=10))
    print(f"ok={r['ok']} stage={r['stage']}")
    if r["ok"]:
        for row in r["per_shape"]:
            print(f"  {row['key']:<24} " + " | ".join(f"{k} {v:.4f}" for k, v in row.items() if k.endswith("_ms") and v is not None),
                  f"| {row.get('cand_pct_bw')}% BW")
        print({k: v for k, v in r.items() if k.startswith("total_speedup")})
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


@app.local_entrypoint()
def e2e(kernel: str, tag: str = "e2e", models: str = "nvidia/bigvgan_v2_24khz_100band_256x,nvidia/bigvgan_v2_22khz_80band_256x"):
    src = Path(kernel).read_text()
    rows = list(e2e_bigvgan.starmap([(src, m, 10.0, 20, tag) for m in models.split(",")]))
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
