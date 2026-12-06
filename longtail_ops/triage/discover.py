"""CPU-only discovery: library versions, HF reference functions, real layer shapes. modal run triage/discover.py"""
import modal

app = modal.App("kernelopt-triage-discover")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.15.0", "transformers", "flash-linear-attention", "huggingface_hub")


@app.function(image=image, timeout=600)
def discover():
    import importlib, inspect, json, pkgutil
    import transformers
    out = {"transformers": transformers.__version__}
    try:
        import fla
        out["fla"] = getattr(fla, "__version__", "?")
    except Exception as e:
        out["fla"] = f"import failed: {e!r}"[:300]
    mods = [m.name for m in pkgutil.iter_modules(transformers.models.__path__)]
    out["candidate_model_modules"] = [m for m in mods if any(k in m for k in
        ("qwen3", "mamba", "granite", "nemotron", "falcon_h", "kimi", "lfm", "bamba", "zamba", "jamba"))]
    fns = {}
    for m in out["candidate_model_modules"]:
        try:
            mod = importlib.import_module(f"transformers.models.{m}.modeling_{m}")
        except Exception:
            continue
        for name, obj in vars(mod).items():
            if inspect.isfunction(obj) and name.startswith("torch_") or name in ("segment_sum", "pad_tensor_by_size"):
                fns.setdefault(name, []).append(m)
    out["torch_fallback_fns"] = fns
    from huggingface_hub import hf_hub_download
    cfgs = {}
    for rid in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B",
                "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3-Next-80B-A3B-Instruct",
                "ibm-granite/granite-4.0-h-small", "ibm-granite/granite-4.0-h-tiny",
                "nvidia/NVIDIA-Nemotron-Nano-9B-v2", "LiquidAI/LFM2-1.2B"]:
        try:
            c = json.load(open(hf_hub_download(rid, "config.json")))
            c = c.get("text_config", c)
            keep = {k: v for k, v in c.items() if any(s in k for s in (
                "linear", "mamba", "ssm", "hidden_size", "num_hidden_layers", "layer_types", "head", "conv",
                "full_attention_interval", "model_type", "state", "chunk", "n_groups", "intermediate"))}
            if "layer_types" in keep and isinstance(keep["layer_types"], list):
                lt = keep["layer_types"]; keep["layer_types"] = {t: lt.count(t) for t in set(lt)}
            if "layers_block_type" in keep and isinstance(keep["layers_block_type"], list):
                lt = keep["layers_block_type"]; keep["layers_block_type"] = {t: lt.count(t) for t in set(lt)}
            cfgs[rid] = keep
        except Exception as e:
            cfgs[rid] = f"ERR {type(e).__name__}: {str(e)[:150]}"
    out["configs"] = cfgs
    return json.dumps(out, indent=1, default=str)


@app.local_entrypoint()
def main():
    print(discover.remote())
