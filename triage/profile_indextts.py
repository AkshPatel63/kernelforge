"""How much of a full IndexTTS 2.5 request is the BigVGAN vocoder? (H100, IndexTTS defaults)

    modal run triage/profile_indextts.py

IndexTTS's own *_time counters are not CUDA-synchronised (they mostly measure kernel launch), so every stage is
wrapped here with torch.cuda.synchronize() timers: GPT (text -> semantic codes), s2mel (flow matching), BigVGAN.
Two configs: use_cuda_kernel=True (IndexTTS default on CUDA: NVIDIA's fused activation kernel) and False.
"""
import json
import time

import modal

REV = "d9e41aac89fd00b3d71497fddb287b7f24613712"
app = modal.App("kernelopt-indextts-profile")
ckpt = modal.Volume.from_name("indextts-ckpt", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "git-lfs", "ffmpeg", "build-essential", "ninja-build", "libsndfile1")
    .run_commands(
        "python -m venv /opt/venv",
        "/opt/venv/bin/pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128",
        f"git clone https://github.com/index-tts/index-tts /opt/index-tts && cd /opt/index-tts && git checkout -q {REV}",
        "cd /opt/index-tts && /opt/venv/bin/pip install -e . 'huggingface_hub[cli]' soundfile ninja",
    )
    .env({"HF_HOME": "/ckpt/hf_home"})
)

TEXTS = {
    "EN": ("Modal lets researchers run thousands of GPU experiments in parallel. Tonight we used it to evolve faster "
           "kernels for a neural vocoder, and then we measured how much of a full text to speech request the vocoder "
           "really takes, from the first word to the last audio sample."),
    "ZH": "这个呀，就是我们精心制作准备的纪念品，大家可以看到这个色泽和这个材质啊，哎呀多么的光彩照人。",
}


@app.function(image=image, volumes={"/ckpt": ckpt}, timeout=3600, cpu=4)
def download():
    import subprocess
    import os
    if os.path.exists("/ckpt/checkpoints/config.yaml") and os.path.exists("/ckpt/checkpoints/gpt.pth"):
        return "cached"
    subprocess.run(["/opt/venv/bin/hf", "download", "IndexTeam/IndexTTS-2.5", "--local-dir", "/ckpt/checkpoints"], check=True)
    ckpt.commit()
    return "ok"


RUNNER = 'import json, sys, time\nTEXTS = __TEXTS__\n\ndef profile(use_cuda_kernel, reps=3):\n    import os\n    import sys\n    import soundfile as sf\n    import torch\n\n    os.chdir("/opt/index-tts")\n    sys.path.insert(0, "/opt/index-tts")\n    import shutil\n    for f in os.listdir("checkpoints"):  # repo ships e.g. pinyin.vocab; keep it next to the downloaded weights\n        if not os.path.exists(os.path.join("/ckpt/checkpoints", f)):\n            shutil.copy(os.path.join("checkpoints", f), "/ckpt/checkpoints")\n    from indextts.utils.examples_downloader import ensure_examples_available\n    from indextts.infer_v2_5 import IndexTTS2\n\n    ensure_examples_available()\n    t0 = time.time()\n    tts = IndexTTS2(cfg_path="/ckpt/checkpoints/config.yaml", model_dir="/ckpt/checkpoints", use_cuda_kernel=use_cuda_kernel)\n    load_s = time.time() - t0\n\n    acc = {}\n\n    def timed(name, fn):\n        def wrapper(*a, **k):\n            torch.cuda.synchronize()\n            s = time.perf_counter()\n            out = fn(*a, **k)\n            torch.cuda.synchronize()\n            acc[name] = acc.get(name, 0.0) + time.perf_counter() - s\n            return out\n        return wrapper\n\n    tts.gpt.inference_speech = timed("gpt", tts.gpt.inference_speech)\n    tts.s2mel.models["cfm"].inference = timed("s2mel", tts.s2mel.models["cfm"].inference)\n    tts.bigvgan.forward = timed("bigvgan", tts.bigvgan.forward)\n\n    voice = next(p for p in ("examples/voice_01.wav", "examples/voice_03.wav") if os.path.exists(p))\n    rows = []\n    for lang, text in TEXTS.items():\n        for rep in range(reps + 1):  # first run = warmup\n            acc.clear()\n            torch.cuda.synchronize()\n            s = time.perf_counter()\n            tts.infer(voice, text, f"/tmp/out_{lang}.wav", lang)\n            torch.cuda.synchronize()\n            total = time.perf_counter() - s\n            info = sf.info(f"/tmp/out_{lang}.wav")\n            if rep == 0:\n                continue\n            rows.append(dict(lang=lang, rep=rep, total_s=round(total, 3), audio_s=round(info.duration, 2),\n                             **{k: round(v, 4) for k, v in acc.items()},\n                             vocoder_share=round(acc.get("bigvgan", 0) / total, 4)))\n    print(\'RESULT_JSON=\' + json.dumps(dict(use_cuda_kernel=tts.use_cuda_kernel, load_s=round(load_s, 1),\n                           gpu=torch.cuda.get_device_name(), rows=rows)))\n\n\n\n\nprofile(sys.argv[1] == \'1\', int(sys.argv[2]))\n'


@app.function(image=image, volumes={"/ckpt": ckpt}, gpu="H100!", timeout=3600)
def profile(use_cuda_kernel: bool, reps: int = 3):
    import subprocess
    open("/tmp/runner.py", "w").write(RUNNER.replace("__TEXTS__", repr(TEXTS)))
    p = subprocess.run(["/opt/venv/bin/python", "/tmp/runner.py", "1" if use_cuda_kernel else "0", str(reps)],
                       capture_output=True, text=True, env={**__import__("os").environ, "HF_HOME": "/ckpt/hf_home"})
    ckpt.commit()
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON=")), None)
    if line is None:
        return json.dumps(dict(use_cuda_kernel=use_cuda_kernel, error=(p.stderr or p.stdout)[-3000:], rows=[], load_s=0, gpu="?"))
    return line[len("RESULT_JSON="):]


@app.local_entrypoint()
def main():
    import os
    import statistics
    print(download.remote())
    res = [json.loads(r) for r in profile.map([True, False])]
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/indextts_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(res, open(p, "w"), indent=1)
    for r in res:
        print(f"\n== use_cuda_kernel={r['use_cuda_kernel']} ({r['gpu']}, load {r['load_s']}s)")
        if r.get("error"):
            print(r["error"])
        for lang in ("EN", "ZH"):
            rs = [x for x in r["rows"] if x["lang"] == lang]
            if not rs:
                continue
            med = lambda k: statistics.median(x.get(k, 0) for x in rs)
            print(f"  {lang}: audio {med('audio_s')}s | total {med('total_s'):.3f}s | gpt {med('gpt'):.3f} | "
                  f"s2mel {med('s2mel'):.3f} | bigvgan {med('bigvgan'):.4f}s | vocoder share {100 * med('vocoder_share'):.1f}% "
                  f"| RTF {med('total_s') / med('audio_s'):.3f}")
    print("->", p)
