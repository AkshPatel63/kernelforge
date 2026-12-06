"""Triage: is the depthwise 7x7 conv of ConvNeXt-style blocks (and the block around it) a worthwhile kernel target?

    modal run triage/bench_depthwise.py

One H100 container, random weights (timing only). Measures
  1. full-model forward time of timm convnext_base / convnextv2_base (bs 64 and 1) for NCHW fp32, channels_last fp32
     (+TF32 matmul), channels_last + autocast fp16, channels_last + .half(), best + torch.compile, and a
     per-module-class share (forward hooks with torch.cuda.synchronize()),
  2. the depthwise 7x7 conv of each stage standalone (CUDA events, median of 100) per format / dtype / cudnn.benchmark,
     plus the summed CUDA kernel time from the profiler and the kernel names,
  3. a memory roofline: one read of the input + one write of the output at 3350 GB/s (H100 HBM3),
  4. the whole ConvNeXt block standalone (eager / torch.compile), and a Vocos-shaped depthwise Conv1d.
"""
import json
import time

import modal

app = modal.App("kernelopt-triage-depthwise")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("timm", "numpy")
)

HBM_BYTES_PER_S = 3350e9  # H100 HBM3 peak bandwidth


@app.function(image=image, gpu="H100!", timeout=1800)
def bench(batch: int = 64, budget_s: float = 1260.0):
    import copy
    import statistics
    import traceback

    import timm
    import torch
    import torch.nn as nn

    T0 = time.time()
    el = lambda: time.time() - T0  # noqa: E731

    def log(msg):
        print(f"[{el():7.1f}s] {msg}", flush=True)

    out = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "timm": timm.__version__,
           "cudnn": torch.backends.cudnn.version(), "batch": batch, "hbm_bytes_per_s": HBM_BYTES_PER_S,
           "defaults": {"cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
                        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32}, "errors": {}}

    # ---------------------------------------------------------------- timing helpers
    @torch.inference_mode()
    def ev(fn, iters=100, warmup=10):
        """CUDA-event time per call in ms (median / min)."""
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); ts.append((s, e))
        torch.cuda.synchronize()
        v = sorted(s.elapsed_time(e) for s, e in ts)
        return {"med": round(statistics.median(v), 4), "min": round(v[0], 4)}

    @torch.inference_mode()
    def wall(fn, iters=30, warmup=5):
        """Synchronised wall-clock per call in ms (what a caller sees, includes CPU/launch overhead)."""
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(iters):
            torch.cuda.synchronize(); s = time.perf_counter(); fn(); torch.cuda.synchronize()
            ts.append((time.perf_counter() - s) * 1e3)
        ts.sort()
        return {"med": round(statistics.median(ts), 4), "min": round(ts[0], 4)}

    @torch.inference_mode()
    def kern(fn, n=10, top=3):
        """Summed CUDA kernel time per call (ms) from the profiler + top kernel names with their share."""
        from torch.profiler import ProfilerActivity, profile
        try:
            fn(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(n):
                    fn()
                torch.cuda.synchronize()
            tot, names = 0.0, {}
            for e in prof.events():
                if e.device_type.name != "CUDA":
                    continue
                d = e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
                tot += d
                names[e.name[:90]] = names.get(e.name[:90], 0) + d
            if tot <= 0:
                return None, []
            return round(tot / n / 1e3, 4), [(k, round(100 * v / tot, 1)) for k, v in sorted(names.items(), key=lambda x: -x[1])[:top]]
        except Exception as ex:  # profiler is a nice-to-have
            return None, [f"{type(ex).__name__}: {str(ex)[:120]}"]

    def klass(m):
        n = type(m).__name__
        if isinstance(m, nn.Conv2d):
            return "dw_conv" if (m.groups == m.in_channels and m.groups > 1) else "other_conv"
        if isinstance(m, nn.LayerNorm):
            return "layernorm"
        if isinstance(m, nn.Linear):
            return "linear"
        if "GELU" in n.upper():
            return "gelu"
        if n == "GlobalResponseNorm":
            return "grn"
        return None

    @torch.inference_mode()
    def breakdown(model, run, reps=10):
        """Per-module-class time with synchronised forward hooks; 'other' = synchronised total - hooked classes."""
        acc, t0s, hs = {}, {}, []
        for m in model.modules():
            c = klass(m)
            if c is None:
                continue

            def pre(mod, inp):
                torch.cuda.synchronize(); t0s[id(mod)] = time.perf_counter()

            def post(mod, inp, o, c=c):
                torch.cuda.synchronize(); acc[c] = acc.get(c, 0.0) + time.perf_counter() - t0s[id(mod)]

            hs += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
        try:
            for _ in range(3):
                run()
            acc.clear(); total = 0.0
            for _ in range(reps):
                torch.cuda.synchronize(); s = time.perf_counter(); run(); torch.cuda.synchronize()
                total += time.perf_counter() - s
        finally:
            for h in hs:
                h.remove()
        acc["other"] = total - sum(acc.values())
        return {"hooked_total_ms": round(total / reps * 1e3, 4),
                "ms": {k: round(v / reps * 1e3, 4) for k, v in acc.items()},
                "share_pct": {k: round(100 * v / total, 1) for k, v in acc.items()}}

    def prep(mod, x, fmt, prec):
        m = copy.deepcopy(mod).eval()
        xi = x.clone()
        if prec in ("half", "fp16"):
            m, xi = m.half(), xi.half()
        if fmt == "cl":
            m, xi = m.to(memory_format=torch.channels_last), xi.contiguous(memory_format=torch.channels_last)
        return m, xi

    def runner(m, xi, prec):
        if prec == "amp16":
            def run():
                with torch.autocast("cuda", dtype=torch.float16):
                    return m(xi)
        else:
            def run():
                return m(xi)
        return run

    def roof_ms(*tensors):
        return sum(t.numel() * t.element_size() for t in tensors) / HBM_BYTES_PER_S * 1e3

    def guarded(name, fn):
        try:
            fn()
        except Exception as ex:
            out["errors"][name] = f"{type(ex).__name__}: {str(ex)[:400]} | {traceback.format_exc()[-800:]}"
            log(f"ERROR in {name}: {out['errors'][name][:300]}")
        log(f"done {name}")

    # ---------------------------------------------------------------- models and real shapes
    models = {"convnext_base": timm.create_model("convnext_base", pretrained=False).cuda().eval()}
    try:
        models["convnextv2_base"] = timm.create_model("convnextv2_base", pretrained=False).cuda().eval()
    except Exception as ex:
        out["errors"]["convnextv2_create"] = repr(ex)[:300]
    base = models["convnext_base"]
    shapes, hs = {}, []
    for i, st in enumerate(base.stages):
        hs.append(st.blocks[0].register_forward_pre_hook(lambda m, inp, i=i: shapes.__setitem__(i, tuple(inp[0].shape))))
    with torch.inference_mode():
        base(torch.randn(batch, 3, 224, 224, device="cuda"))
    for h in hs:
        h.remove()
    out["stage_shapes"] = {str(k): list(v) for k, v in shapes.items()}
    out["depths"] = [len(st.blocks) for st in base.stages]
    out["block_repr"] = repr(base.stages[2].blocks[0])[:1500]
    log(f"shapes {shapes} depths {out['depths']}")

    def dwconv_of(blk):
        return next(m for m in blk.modules() if klass(m) == "dw_conv")

    # ---------------------------------------------------------------- 2. depthwise conv standalone
    def sec_conv():
        rows = []
        for i, shp in sorted(shapes.items()):
            conv = dwconv_of(base.stages[i].blocks[0])
            x = torch.randn(*shp, device="cuda")
            for bench_flag in (False, True):
                torch.backends.cudnn.benchmark = bench_flag
                for fmt, dt in (("nchw", "fp32"), ("cl", "fp32"), ("nchw", "fp16"), ("cl", "fp16")):
                    c, xi = prep(conv, x, fmt, dt)
                    run = runner(c, xi, dt)
                    with torch.inference_mode():
                        o = run()
                    assert o.shape == xi.shape and o.dtype == xi.dtype
                    e = ev(run)
                    k_ms, k_top = kern(run)
                    r = roof_ms(xi, o)
                    add = ev(lambda: torch.add(xi, 1.0))  # 1 read + 1 write of the same bytes: practical roofline
                    rows.append({"stage": i, "shape": list(shp), "kernel_size": list(conv.kernel_size), "fmt": fmt,
                                 "dtype": dt, "cudnn_benchmark": bench_flag, "event_ms": e["med"], "event_min_ms": e["min"],
                                 "kernel_ms": k_ms, "kernels": k_top, "roofline_ms": round(r, 5),
                                 "x_roofline": round(e["med"] / r, 1),
                                 "x_roofline_kernel": round(k_ms / r, 1) if k_ms else None,
                                 "ref_add_ms": add["med"], "flops": 2 * 49 * o.numel(),
                                 "out_channels_last": bool(o.is_contiguous(memory_format=torch.channels_last))})
                    log(f"conv s{i} {fmt} {dt} bench={int(bench_flag)}: {e['med']} ms (kernel {k_ms}) roof {r:.4f} -> {rows[-1]['x_roofline']}x")
                    del c, xi, o
        out["conv"] = rows

    # ---------------------------------------------------------------- 2b/3. whole block standalone (eager)
    BLOCK_CFGS = (("nchw", "fp32"), ("cl", "fp32"), ("cl", "amp16"), ("cl", "half"))

    def sec_block():
        rows = []
        for i, shp in sorted(shapes.items()):
            blk = base.stages[i].blocks[0]
            x = torch.randn(*shp, device="cuda")
            n, c, h, w = shp
            lin_flops = 16 * n * h * w * c * c  # fc1 (C->4C) + fc2 (4C->C), 2 FLOPs per multiply-add
            for bench_flag in (False, True):
                torch.backends.cudnn.benchmark = bench_flag
                for fmt, prec in BLOCK_CFGS:
                    m, xi = prep(blk, x, fmt, prec)
                    run = runner(m, xi, prec)
                    with torch.inference_mode():
                        o = run()
                    e = ev(run, iters=60)
                    k_ms, k_top = kern(run, top=6)
                    r = roof_ms(xi, o)
                    row = {"stage": i, "shape": list(shp), "fmt": fmt, "prec": prec, "cudnn_benchmark": bench_flag,
                           "event_ms": e["med"], "event_min_ms": e["min"], "kernel_ms": k_ms, "kernels": k_top,
                           "roofline_ms": round(r, 5), "x_roofline": round(e["med"] / r, 1), "out_dtype": str(o.dtype),
                           "linear_flops": lin_flops, "dw_flops": 2 * 49 * n * c * h * w,
                           "tflops_if_all_time_were_linear": round(lin_flops / (e["med"] * 1e-3) / 1e12, 1)}
                    if bench_flag:
                        b = breakdown(m, run, reps=20)
                        row["breakdown"] = b
                        if b["ms"].get("linear"):
                            row["linear_tflops_hooked"] = round(lin_flops / (b["ms"]["linear"] * 1e-3) / 1e12, 1)
                    rows.append(row)
                    log(f"block s{i} {fmt} {prec} bench={int(bench_flag)}: {e['med']} ms roof {r:.4f} -> {row['x_roofline']}x "
                        f"{row.get('breakdown', {}).get('share_pct', '')}")
                    del m, xi, o
        out["block"] = rows

    # ---------------------------------------------------------------- 4. Vocos-shaped depthwise conv1d
    def sec_conv1d():
        C, L, B = 512, 2048, 16
        c1 = nn.Conv1d(C, C, 7, padding=3, groups=C).cuda().eval()
        c2 = nn.Conv2d(C, C, (1, 7), padding=(0, 3), groups=C).cuda().eval()
        with torch.no_grad():
            c2.weight.copy_(c1.weight.unsqueeze(2)); c2.bias.copy_(c1.bias)
        x1 = torch.randn(B, C, L, device="cuda")
        rows = []
        for bench_flag in (False, True):
            torch.backends.cudnn.benchmark = bench_flag
            for variant, mod, x, fmt in (("conv1d_ncl", c1, x1, "nchw"), ("conv2d_1x7_nchw", c2, x1.unsqueeze(2), "nchw"),
                                         ("conv2d_1x7_channels_last", c2, x1.unsqueeze(2), "cl")):
                for dt in ("fp32", "fp16"):
                    m, xi = prep(mod, x, fmt, dt)
                    run = runner(m, xi, dt)
                    with torch.inference_mode():
                        o = run()
                    e = ev(run)
                    k_ms, k_top = kern(run)
                    r = roof_ms(xi, o)
                    add = ev(lambda: torch.add(xi, 1.0))
                    rows.append({"variant": variant, "shape": list(xi.shape), "dtype": dt, "cudnn_benchmark": bench_flag,
                                 "event_ms": e["med"], "event_min_ms": e["min"], "kernel_ms": k_ms, "kernels": k_top,
                                 "roofline_ms": round(r, 5), "x_roofline": round(e["med"] / r, 1),
                                 "x_roofline_kernel": round(k_ms / r, 1) if k_ms else None, "ref_add_ms": add["med"],
                                 "flops": 2 * 7 * o.numel()})
                    log(f"conv1d {variant} {dt} bench={int(bench_flag)}: {e['med']} ms (kernel {k_ms}) -> {rows[-1]['x_roofline']}x")
        out["conv1d"] = rows

    # ---------------------------------------------------------------- 1. full models (eager) + class shares
    MODEL_CFGS = (("nchw", "fp32", False), ("cl", "fp32", False), ("cl", "fp32", True), ("cl", "amp16", False), ("cl", "half", False))
    out["models"] = {}
    best_cfg = {}

    def sec_model(name, bs):
        mod = models[name]
        x = torch.randn(bs, 3, 224, 224, device="cuda")
        res = {"configs": {}, "breakdown": {}}
        out["models"][f"{name}|bs{bs}"] = res
        best = {}
        for bench_flag in (False, True):
            torch.backends.cudnn.benchmark = bench_flag
            for fmt, prec, tf32 in MODEL_CFGS:
                torch.backends.cuda.matmul.allow_tf32 = tf32
                cname = f"{fmt}_{prec}" + ("_tf32" if tf32 else "")
                m, xi = prep(mod, x, fmt, prec)
                w = wall(runner(m, xi, prec), iters=30 if bs > 1 else 100)
                res["configs"][f"{cname}|bench={int(bench_flag)}"] = {"ms": w["med"], "min_ms": w["min"],
                                                                      "img_s": round(bs / w["med"] * 1e3, 1)}
                if cname not in best or w["med"] < best[cname][0]:
                    best[cname] = (w["med"], fmt, prec, tf32, bench_flag)
                log(f"{name} bs{bs} {cname} bench={int(bench_flag)}: {w['med']} ms = {bs / w['med'] * 1e3:.0f} img/s")
                del m, xi
        torch.backends.cuda.matmul.allow_tf32 = False
        ranked = sorted(best.items(), key=lambda kv: kv[1][0])
        best_cfg[(name, bs)] = ranked[0]
        res["best_noncompiled"] = ranked[0][0]
        for cname, (_, fmt, prec, tf32, bench_flag) in ranked[:2]:
            torch.backends.cudnn.benchmark = bench_flag
            torch.backends.cuda.matmul.allow_tf32 = tf32
            m, xi = prep(mod, x, fmt, prec)
            run = runner(m, xi, prec)
            b = breakdown(m, run, reps=10 if bs > 1 else 30)
            b["cudnn_benchmark"] = bench_flag
            b["kernel_ms"], b["top_kernels"] = kern(run, n=3, top=12)
            res["breakdown"][cname] = b
            log(f"{name} bs{bs} breakdown {cname}: {b['share_pct']} (hooked total {b['hooked_total_ms']} ms)")
            del m, xi
        torch.backends.cuda.matmul.allow_tf32 = False

    # ---------------------------------------------------------------- torch.compile (block, then models)
    def sec_block_compile(i, variants):
        blk = base.stages[i].blocks[0]
        shp = shapes[i]
        x = torch.randn(*shp, device="cuda")
        torch.backends.cudnn.benchmark = True
        rows = out.setdefault("block_compile", [])
        for fmt, prec, mode in variants:
            if el() > budget_s:
                out["errors"][f"block_compile_s{i}_{fmt}_{prec}_{mode}"] = "skipped: time budget"
                continue
            row = {"stage": i, "shape": list(shp), "fmt": fmt, "prec": prec, "mode": mode}
            try:
                torch._dynamo.reset()
                m, xi = prep(blk, x, fmt, prec)
                eager_run = runner(m, xi, prec)
                mc = torch.compile(m, mode=mode) if mode != "default" else torch.compile(m)
                run = runner(mc, xi, prec)
                with torch.inference_mode():
                    ref = eager_run().float()
                    t0 = time.time(); oc = run().float(); row["compile_warmup_s"] = round(time.time() - t0, 1)
                    row["rel_l2_vs_eager"] = float(((oc - ref).norm() / ref.norm()).item())
                row["eager_event_ms"] = ev(eager_run, iters=60)["med"]
                e = ev(run, iters=60)
                row["compile_event_ms"], row["compile_event_min_ms"] = e["med"], e["min"]
                row["compile_wall_ms"] = wall(run, iters=60)["med"]
                row["eager_wall_ms"] = wall(eager_run, iters=60)["med"]
                row["kernel_ms"], row["kernels"] = kern(run, top=6)
                r = roof_ms(xi, xi)
                row["roofline_ms"], row["x_roofline"] = round(r, 5), round(e["med"] / r, 1)
                row["speedup_vs_eager"] = round(row["eager_event_ms"] / e["med"], 3)
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
            rows.append(row)
            log(f"block compile {row}")

    def sec_model_compile(name, bs):
        if el() > budget_s:
            out["errors"][f"model_compile_{name}_bs{bs}"] = "skipped: time budget"
            return
        cname, (_, fmt, prec, tf32, bench_flag) = best_cfg[(name, bs)]
        torch.backends.cudnn.benchmark = bench_flag
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch._dynamo.reset()
        x = torch.randn(bs, 3, 224, 224, device="cuda")
        m, xi = prep(models[name], x, fmt, prec)
        eager_run = runner(m, xi, prec)
        run = runner(torch.compile(m), xi, prec)
        row = {"base_config": cname, "cudnn_benchmark": bench_flag}
        with torch.inference_mode():
            ref = eager_run().float()
            t0 = time.time(); oc = run().float(); row["compile_warmup_s"] = round(time.time() - t0, 1)
            row["rel_l2_vs_eager"] = float(((oc - ref).norm() / ref.norm()).item())
        w = wall(run, iters=30 if bs > 1 else 100)
        we = wall(eager_run, iters=30 if bs > 1 else 100)
        row.update({"ms": w["med"], "min_ms": w["min"], "img_s": round(bs / w["med"] * 1e3, 1), "eager_ms_same_session": we["med"],
                    "speedup_vs_eager": round(we["med"] / w["med"], 3)})
        row["kernel_ms"], row["top_kernels"] = kern(run, n=3, top=12)
        out["models"][f"{name}|bs{bs}"]["compile"] = row
        torch.backends.cuda.matmul.allow_tf32 = False
        log(f"{name} bs{bs} compile({cname}): {row}")

    # ---------------------------------------------------------------- run everything (cheap + essential first)
    with torch.inference_mode():
        kern(lambda: torch.randn(8, device="cuda") + 1)  # initialise the profiler once
    guarded("conv", sec_conv)
    guarded("block", sec_block)
    guarded("conv1d", sec_conv1d)
    for name in models:
        for bs in (batch, 1):
            guarded(f"model_{name}_bs{bs}", lambda name=name, bs=bs: sec_model(name, bs))
    print("PARTIAL_JSON=" + json.dumps(out, default=float), flush=True)
    guarded("block_compile_s2", lambda: sec_block_compile(2, (("cl", "half", "default"), ("cl", "amp16", "default"),
                                                             ("cl", "fp32", "default"), ("cl", "half", "max-autotune"))))
    guarded("block_compile_s1", lambda: sec_block_compile(1, (("cl", "half", "default"), ("cl", "amp16", "default"))))
    for name, bs in (("convnext_base", batch), ("convnextv2_base", batch), ("convnext_base", 1)):
        if (name, bs) in best_cfg:
            guarded(f"model_compile_{name}_bs{bs}", lambda name=name, bs=bs: sec_model_compile(name, bs))
    out["elapsed_s"] = round(el(), 1)
    return json.dumps(out, default=float)


@app.local_entrypoint()
def main(batch: int = 64):
    import os
    r = json.loads(bench.remote(batch=batch))
    os.makedirs("triage/results", exist_ok=True)
    p = f"triage/results/depthwise_H100_{time.strftime('%m%d_%H%M%S')}.json"
    json.dump(r, open(p, "w"), indent=1)
    print(f"\n{r['gpu']} | torch {r['torch']} | timm {r['timm']} | cudnn {r['cudnn']} | {r.get('elapsed_s')} s")
    for k, m in r.get("models", {}).items():
        print(f"\n== {k}")
        for c, v in m["configs"].items():
            print(f"  {c:28s} {v['ms']:9.3f} ms  {v['img_s']:9.1f} img/s")
        if "compile" in m:
            c = m["compile"]
            print(f"  compile({c['base_config']})".ljust(30) + f" {c['ms']:9.3f} ms  {c['img_s']:9.1f} img/s  (warmup {c['compile_warmup_s']} s)")
        for c, b in m["breakdown"].items():
            print(f"  shares {c}: {b['share_pct']}  hooked total {b['hooked_total_ms']} ms")
    print("\n== depthwise conv standalone (event ms | kernel ms | roofline ms | x roofline)")
    for x in r.get("conv", []):
        print(f"  s{x['stage']} {str(x['shape']):22s} {x['fmt']:4s} {x['dtype']} bench={int(x['cudnn_benchmark'])} "
              f"{x['event_ms']:8.4f} | {x['kernel_ms']} | {x['roofline_ms']:.4f} | {x['x_roofline']}x | add {x['ref_add_ms']}")
    print("\n== block standalone eager")
    for x in r.get("block", []):
        print(f"  s{x['stage']} {x['fmt']:4s} {x['prec']:5s} bench={int(x['cudnn_benchmark'])} {x['event_ms']:8.4f} ms | "
              f"roof {x['roofline_ms']:.4f} | {x['x_roofline']}x | {x.get('breakdown', {}).get('share_pct', '')}")
    print("\n== block torch.compile")
    for x in r.get("block_compile", []):
        print(" ", {k: v for k, v in x.items() if k != "kernels"})
    print("\n== conv1d (16,512,2048)")
    for x in r.get("conv1d", []):
        print(f"  {x['variant']:26s} {x['dtype']} bench={int(x['cudnn_benchmark'])} {x['event_ms']:8.4f} | {x['kernel_ms']} | "
              f"{x['roofline_ms']:.4f} | {x['x_roofline']}x | add {x['ref_add_ms']}")
    if r.get("errors"):
        print("\nERRORS:", json.dumps(r["errors"], indent=1))
    print("->", p)
