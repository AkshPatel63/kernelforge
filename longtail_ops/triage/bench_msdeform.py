"""Triage: multi-scale deformable attention (MSDeformAttn, Deformable DETR) as a second optimisation target.

    modal run triage/bench_msdeform.py

On one H100, fp32, torch.inference_mode:
  1. runtime share of the op in Grounding DINO (tiny) and Mask2Former (Swin-T) full forwards (synchronised timers),
  2. op-level timing on the REAL captured tensors: HF pure-PyTorch function eager / torch.compile /
     the original hand-written CUDA kernel from fundamentalvision/Deformable-DETR (models/ops),
  3. memory roofline (3350 GB/s) for the captured calls.

The core function / modules are located at runtime in the installed transformers source (names are recorded in the
result). Third-party code (Deformable-DETR) is cloned and built only inside the image.
"""
import json
import time

import modal

DDETR_REV = "11169a60c33333af00a4849f1808023eba96a931"  # fundamentalvision/Deformable-DETR (actual rev is recorded)
MODELS = {
    "grounding_dino": "IDEA-Research/grounding-dino-tiny",
    "mask2former": "facebook/mask2former-swin-tiny-coco-instance",
    "deformable_detr": "SenseTime/deformable-detr",  # fallback only
}
TEXT = "a cat. a remote control."
HBM_GBPS = 3350.0

# API-compat-only edits so the 2020 C++ sources build against torch 2.9 (kernel code itself is untouched).
_PATCH_SRC = (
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
    "        open(p, 'w').write(t); n += 1; print('patched', p)\n"
    "print('files patched:', n)\n"
    "EOF"
)
_PREFETCH = (
    "python - <<'EOF'\n"
    "from huggingface_hub import snapshot_download\n"
    "for m in ('IDEA-Research/grounding-dino-tiny', 'facebook/mask2former-swin-tiny-coco-instance'):\n"
    "    try:\n"
    "        print(m, snapshot_download(m, allow_patterns=['*.json', '*.txt', '*.safetensors']))\n"
    "    except Exception as e:\n"
    "        print('prefetch failed', m, repr(e)[:300])\n"
    "import urllib.request\n"
    "try:\n"
    "    urllib.request.urlretrieve('http://images.cocodataset.org/val2017/000000039769.jpg', '/opt/cats.jpg')\n"
    "    print('image ok')\n"
    "except Exception as e:\n"
    "    print('image download failed', repr(e)[:200])\n"
    "EOF"
)

app = modal.App("kernelopt-triage-msdeform")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.26.0", "huggingface_hub", "numpy", "pillow", "scipy", "timm", "setuptools", "wheel", "ninja")
    .run_commands(
        "git clone https://github.com/fundamentalvision/Deformable-DETR /opt/Deformable-DETR && cd /opt/Deformable-DETR"
        f" && (git checkout -q {DDETR_REV} || echo 'PIN FAILED - using HEAD') && git rev-parse HEAD | tee /opt/Deformable-DETR/REV",
        _PATCH_SRC,
    )
    # setup.py needs torch.cuda.is_available(); never fail the image, the log is read at runtime. The standalone
    # python's sysconfig wants clang++ for linking, hence the explicit gcc/g++ env.
    .run_commands(
        "cd /opt/Deformable-DETR/models/ops && (TORCH_CUDA_ARCH_LIST='9.0' CC=gcc CXX=g++ LDSHARED='g++ -shared' LDCXXSHARED='g++ -shared' python setup.py build_ext --inplace "
        "> /opt/msda_build.log 2>&1; echo \"exit=$?\" >> /opt/msda_build.log; tail -n 25 /opt/msda_build.log; ls)",
        gpu="L4",
    )
    .run_commands(_PREFETCH)
)


# ----------------------------------------------------------------------------------------------------------------------
def _event_ms(fn, iters=100, warmup=10):
    """Median GPU time per call from CUDA events (ms)."""
    import statistics
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); ts.append((s, e))
    torch.cuda.synchronize()
    return round(statistics.median(s.elapsed_time(e) for s, e in ts), 4)


def _wall_ms(fn, iters=10, warmup=3):
    """Median synchronised wall-clock per call (ms)."""
    import statistics
    import torch
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(ts), 4), round(min(ts), 4)


def _image():
    import numpy as np
    from PIL import Image
    try:
        img, src = Image.open("/opt/cats.jpg").convert("RGB"), "coco_val2017_000000039769 resized to 1333x800"
    except Exception:
        img = Image.fromarray(np.random.RandomState(0).randint(0, 255, (480, 640, 3), dtype=np.uint8))
        src = "random noise (COCO download failed) resized to 1333x800"
    return img.resize((1333, 800), Image.BICUBIC), src


def _load(key, mid):
    import torch
    img, src = _image()
    if key == "grounding_dino":
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        proc = AutoProcessor.from_pretrained(mid)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(mid)
        inputs = proc(images=img, text=TEXT, return_tensors="pt")
    elif key == "mask2former":
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        proc = AutoImageProcessor.from_pretrained(mid)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(mid)
        try:
            inputs = proc(images=img, size={"shortest_edge": 800, "longest_edge": 1333}, return_tensors="pt")
        except Exception:
            inputs = proc(images=img, return_tensors="pt")
    else:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        proc = AutoImageProcessor.from_pretrained(mid)
        model = AutoModelForObjectDetection.from_pretrained(mid)
        inputs = proc(images=img, return_tensors="pt")
    model = model.float().cuda().eval()
    inputs = {k: v.cuda() for k, v in dict(inputs).items() if torch.is_tensor(v)}
    return model, inputs, src


def _msda_tensors(fn, a, k):
    """Identify the MSDeformAttn arguments of a captured call by rank (robust to signature changes)."""
    import inspect
    import torch
    try:
        vals = list(inspect.signature(fn).bind(*a, **k).arguments.items())
    except Exception:
        vals = [(f"arg{i}", v) for i, v in enumerate(a)] + list(k.items())
    d = {"arg_names": [n for n, _ in vals]}
    for n, v in vals:
        if torch.is_tensor(v):
            if v.dim() == 4 and v.is_floating_point():
                d.setdefault("value", v)
            elif v.dim() == 6:
                d.setdefault("loc", v)
            elif v.dim() == 5:
                d.setdefault("aw", v)
            elif v.dim() == 2 and not v.is_floating_point():
                d.setdefault("shapes", [tuple(int(x) for x in r) for r in v.tolist()])
        elif isinstance(v, (list, tuple)) and v and all(isinstance(r, (list, tuple)) and len(r) == 2 for r in v):
            d["shapes"] = [tuple(int(x) for x in r) for r in v]
    return d


class _Prof:
    """Synchronised timers (pattern of triage/profile_indextts.py), nest-safe, optional capture of core calls."""

    def __init__(self):
        import collections
        self.acc, self.n, self.depth = collections.defaultdict(float), collections.defaultdict(int), collections.defaultdict(int)
        self.capture, self.calls = False, []

    def reset(self):
        self.acc.clear(); self.n.clear()

    def wrap(self, name, fn):
        import torch

        def w(*a, **k):
            if self.depth[name]:
                return fn(*a, **k)
            self.depth[name] += 1
            torch.cuda.synchronize()
            s = time.perf_counter()
            try:
                out = fn(*a, **k)
                torch.cuda.synchronize()
            finally:
                self.depth[name] -= 1
            dt = time.perf_counter() - s
            self.acc[name] += dt; self.n[name] += 1
            if name == "core":
                lq = next((int(v.shape[1]) for v in list(a) + list(k.values()) if torch.is_tensor(v) and v.dim() == 6), -1)
                self.acc[f"core_Lq{lq}"] += dt; self.n[f"core_Lq{lq}"] += 1
                if self.capture:
                    cl = lambda v: v.clone() if torch.is_tensor(v) else v
                    self.calls.append((fn, tuple(cl(v) for v in a), {kk: cl(v) for kk, v in k.items()}))
            return out
        return w


def _instrument(model, prof):
    """Wrap (b) every *MultiscaleDeformableAttention module and (a) the core sampling function/module. Returns (info, undo)."""
    import inspect
    import sys
    whole, core_mods, undo, info = [], [], [], {}
    for name, m in model.named_modules():
        cn = type(m).__name__
        if cn == "MultiScaleDeformableAttention":
            core_mods.append((name, m))
        elif cn.lower().endswith("multiscaledeformableattention"):
            whole.append((name, m))
    info["whole_module_classes"] = sorted({type(m).__name__ for _, m in whole})
    info["n_whole_modules"] = len(whole)
    info["core_module_instances"] = len(core_mods)
    for _, m in whole:
        m.forward = prof.wrap("module", m.forward)
        undo.append(lambda m=m: delattr(m, "forward"))
    core_obj = None
    for _, m in core_mods:
        core_obj = core_obj or type(m).forward
        m.forward = prof.wrap("core", m.forward)
        undo.append(lambda m=m: delattr(m, "forward"))
    patched_fns = []
    for modname in sorted({type(m).__module__ for _, m in whole}):
        mod = sys.modules[modname]
        f = getattr(mod, "multi_scale_deformable_attention", None)
        if callable(f):
            core_obj = core_obj or f
            setattr(mod, "multi_scale_deformable_attention", prof.wrap("core", f))
            undo.append(lambda mod=mod, f=f: setattr(mod, "multi_scale_deformable_attention", f))
            patched_fns.append(modname + ".multi_scale_deformable_attention")
    info["core_functions_patched"] = patched_fns
    if core_obj is not None:
        try:
            src, line = inspect.getsourcelines(core_obj)
            info["core_qualname"] = f"{core_obj.__module__}.{core_obj.__qualname__}"
            info["core_source_file"] = f"{inspect.getsourcefile(core_obj)}:{line}"
            info["core_uses_grid_sample"] = "grid_sample" in "".join(src)
            info["core_source"] = "".join(src)[:3500]
        except Exception as e:
            info["core_source_error"] = repr(e)[:200]
    elif whole:
        try:
            info["whole_forward_source"] = inspect.getsource(type(whole[0][1]).forward)[:4000]
        except Exception as e:
            info["whole_source_error"] = repr(e)[:200]
    return info, undo


def _bench_call(fn, a, k, msda, t_deadline):
    import math
    import traceback
    import torch
    d = _msda_tensors(fn, a, k)
    value, loc, aw, shapes = d.get("value"), d.get("loc"), d.get("aw"), d.get("shapes")
    r = {"arg_names": d["arg_names"]}
    eager = lambda: fn(*a, **k)
    ref = eager()
    r["shapes"] = {"value[N,S,heads,dim/head]": list(value.shape), "sampling_locations[N,Lq,heads,L,P,2]": list(loc.shape),
                   "attention_weights": list(aw.shape), "output": list(ref.shape), "spatial_shapes": [list(s) for s in shapes],
                   "dtype": str(value.dtype)}
    r["frac_sampling_locs_outside_01"] = round(((loc < 0) | (loc > 1)).any(-1).float().mean().item(), 4)
    r["eager_ms"] = _event_ms(eager)
    r["eager_wall_ms"], _ = _wall_ms(eager, iters=30, warmup=3)

    # roofline: every input read once, output written once
    es = value.element_size()
    b_min = es * (value.numel() + loc.numel() + aw.numel() + ref.numel())
    n, lq, heads, lv, pts, _ = loc.shape
    taps = n * lq * heads * lv * pts * 4
    b_gather = taps * value.shape[-1] * es + es * (loc.numel() + aw.numel() + ref.numel())
    r["roofline"] = {"min_bytes": b_min, "roofline_ms": round(b_min / (HBM_GBPS * 1e9) * 1e3, 5),
                     "value_bytes": es * value.numel(), "bilinear_taps": taps,
                     "no_cache_reuse_gather_bytes": b_gather,
                     "no_cache_reuse_gather_ms": round(b_gather / (HBM_GBPS * 1e9) * 1e3, 5)}

    def agree(o):
        o = o.reshape(ref.shape).float()
        return {"max_abs": float((o - ref).abs().max()), "rel_l2": float((o - ref).norm() / ref.norm()),
                "ref_abs_max": float(ref.abs().max())}

    for tag, kw in (("compile", {}), ("compile_max_autotune", {"mode": "max-autotune"})):
        if time.time() > t_deadline:
            r[tag + "_error"] = "skipped (time box)"
            continue
        try:
            cfn = torch.compile(fn, **kw)

            def run(cfn=cfn):
                torch.compiler.cudagraph_mark_step_begin()  # max-autotune uses CUDA graphs: outputs are reused
                return cfn(*a, **k)
            t0 = time.time(); oc = run().clone(); run(); torch.cuda.synchronize()
            r[tag + "_warmup_s"] = round(time.time() - t0, 1)
            r[tag + "_vs_eager"] = agree(oc)
            r[tag + "_ms"] = _event_ms(run)
            r[tag + "_wall_ms"], _ = _wall_ms(run, iters=30, warmup=3)
        except Exception as e:
            r[tag + "_error"] = f"{type(e).__name__}: {str(e)[:600]}"
        finally:
            try:
                torch._dynamo.reset()
            except Exception:
                pass

    if msda is None:
        r["cuda_kernel_error"] = "extension not importable (see top-level cuda_kernel_import_error)"
    else:
        try:
            ss = torch.as_tensor(shapes, dtype=torch.long, device=value.device)
            lsi = torch.cat((ss.new_zeros(1), (ss[:, 0] * ss[:, 1]).cumsum(0)[:-1]))
            v, l, w = value.contiguous(), loc.contiguous(), aw.contiguous()
            step = min(int(v.shape[0]), 64)
            kfn = lambda: msda.ms_deform_attn_forward(v, ss, lsi, l, w, step)
            r["cuda_kernel_vs_eager"] = agree(kfn())
            r["cuda_kernel_ms"] = _event_ms(kfn)
            r["cuda_kernel_wall_ms"], _ = _wall_ms(kfn, iters=30, warmup=3)
        except Exception as e:
            r["cuda_kernel_error"] = f"{type(e).__name__}: {str(e)[:600]}"
            r["cuda_kernel_tb"] = traceback.format_exc()[-1200:]
    for tag in ("eager", "compile", "compile_max_autotune", "cuda_kernel"):
        if tag + "_ms" in r:
            r[tag + "_x_roofline"] = round(r[tag + "_ms"] / (b_min / (HBM_GBPS * 1e9) * 1e3), 1)
            r[tag + "_x_gather_bound"] = round(r[tag + "_ms"] / (b_gather / (HBM_GBPS * 1e9) * 1e3), 2)
    if not math.isfinite(r["eager_ms"]):
        r["warning"] = "non-finite timing"
    return r


@app.function(image=image, gpu="H100!", timeout=1800)
def bench(models: str = "grounding_dino,mask2former") -> str:
    import collections
    import statistics
    import sys
    import traceback

    import torch
    import transformers

    t_start = time.time()
    out = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "transformers": transformers.__version__,
           "precision": "fp32", "hbm_gbps": HBM_GBPS, "ddetr_rev_pinned": DDETR_REV, "models": {}}
    try:
        out["ddetr_rev_actual"] = open("/opt/Deformable-DETR/REV").read().strip()
    except Exception as e:
        out["ddetr_rev_actual"] = repr(e)
    msda = None
    try:
        sys.path.append("/opt/Deformable-DETR/models/ops")
        import MultiScaleDeformableAttention as msda  # noqa: N813
        out["cuda_kernel_built"] = True
    except Exception as e:
        msda = None
        out["cuda_kernel_built"] = False
        out["cuda_kernel_import_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    try:
        out["cuda_kernel_build_log_tail"] = open("/opt/msda_build.log").read()[-(600 if msda else 3000):]
    except Exception as e:
        out["cuda_kernel_build_log_tail"] = repr(e)

    for key in [m for m in models.split(",") if m]:
        r = {"requested": MODELS[key]}
        out["models"][key] = r
        loaded, use_key = None, key
        for attempt in range(2):
            try:
                loaded = _load(key, MODELS[key]); break
            except Exception as e:
                r[f"load_error_{attempt}"] = f"{type(e).__name__}: {str(e)[:500]}"
                r["load_tb"] = traceback.format_exc()[-1500:]
        if loaded is None:
            try:
                use_key = "deformable_detr"
                loaded = _load(use_key, MODELS[use_key])
                r["fallback"] = MODELS[use_key]
            except Exception as e:
                r["fallback_error"] = f"{type(e).__name__}: {str(e)[:500]}"
                continue
        model, inputs, r["image"] = loaded
        r["model_id"] = MODELS[use_key]
        r["input_shapes"] = {k: list(v.shape) for k, v in inputs.items()}
        r["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
        try:
            with torch.inference_mode():
                fwd = lambda: model(**inputs)
                r["forward_ms"], r["forward_min_ms"] = _wall_ms(fwd, iters=10, warmup=3)
                prof = _Prof()
                info, undo = _instrument(model, prof)
                r["located"] = info
                try:
                    prof.capture = True; fwd(); prof.capture = False
                    runs = []
                    for _ in range(7):
                        prof.reset()
                        torch.cuda.synchronize(); t = time.perf_counter(); fwd(); torch.cuda.synchronize()
                        tot = time.perf_counter() - t
                        runs.append({"total_ms": tot * 1e3, **{k: v * 1e3 for k, v in prof.acc.items()},
                                     **{"n_" + k: v for k, v in prof.n.items()}})
                finally:
                    for u in undo:
                        u()
                keys = sorted({k for x in runs for k in x})
                med = {k: round(statistics.median(x.get(k, 0) for x in runs), 3) for k in keys}
                r["instrumented_median"] = med
                r["share_core_pct"] = round(100 * statistics.median(x.get("core", 0) / x["total_ms"] for x in runs), 2)
                r["share_module_pct"] = round(100 * statistics.median(x.get("module", 0) / x["total_ms"] for x in runs), 2)
                r["forward_ms_after_unhook"], _ = _wall_ms(fwd, iters=5, warmup=1)

                groups = collections.OrderedDict()
                for c in prof.calls:
                    d = _msda_tensors(*c)
                    groups.setdefault((tuple(d["value"].shape), tuple(d["loc"].shape)), []).append(c)
                r["n_core_calls_per_forward"] = len(prof.calls)
                r["calls"] = []
                del model, loaded
                torch.cuda.empty_cache()
                for gk, cs in groups.items():
                    try:
                        c = cs[len(cs) // 2]  # a middle layer of this call shape
                        br = _bench_call(*c, msda, t_start + 1300)
                        br["n_calls_of_this_shape_per_forward"] = len(cs)
                        br["picked_index_in_group"] = len(cs) // 2
                        br["est_share_pct_from_standalone_eager"] = round(100 * br["eager_wall_ms"] * len(cs) / r["forward_ms"], 2)
                        r["calls"].append(br)
                    except Exception as e:
                        r["calls"].append({"group": str(gk), "error": f"{type(e).__name__}: {str(e)[:500]}",
                                           "tb": traceback.format_exc()[-1500:]})
                prof.calls.clear()
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            r["tb"] = traceback.format_exc()[-2000:]
        torch.cuda.empty_cache()
    out["gpu_function_s"] = round(time.time() - t_start, 1)
    return json.dumps(out, default=float)


@app.local_entrypoint()
def main(models: str = "grounding_dino,mask2former"):
    import os
    r = json.loads(bench.remote(models))
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/msdeform_H100_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(r, open(p, "w"), indent=1)
    slim = json.loads(json.dumps(r))
    for m in slim["models"].values():
        m.get("located", {}).pop("core_source", None)
    print(json.dumps(slim, indent=1))
    print(f"\n{r['gpu']} | torch {r['torch']} | transformers {r['transformers']} | DDETR {r.get('ddetr_rev_actual')} "
          f"| CUDA kernel built: {r.get('cuda_kernel_built')}")
    for k, m in r["models"].items():
        if "forward_ms" not in m:
            print(f"{k}: FAILED {m.get('error') or m.get('fallback_error')}")
            continue
        print(f"\n{m['model_id']}: forward {m['forward_ms']} ms | core fn {m.get('share_core_pct')}% | "
              f"whole MSDeformAttn module {m.get('share_module_pct')}%")
        for c in m.get("calls", []):
            if "error" in c:
                print("   call failed:", c["error"]); continue
            s = c["shapes"]
            print(f"   Lq={s['sampling_locations[N,Lq,heads,L,P,2]'][1]} S={s['value[N,S,heads,dim/head]'][1]} "
                  f"x{c['n_calls_of_this_shape_per_forward']}: eager {c.get('eager_ms')} | compile {c.get('compile_ms')} | "
                  f"max-autotune {c.get('compile_max_autotune_ms')} | CUDA kernel {c.get('cuda_kernel_ms')} | "
                  f"roofline {c['roofline']['roofline_ms']} ms | x roofline: eager {c.get('eager_x_roofline')}, "
                  f"compile {c.get('compile_x_roofline')}, kernel {c.get('cuda_kernel_x_roofline')}")
    print("->", p)
