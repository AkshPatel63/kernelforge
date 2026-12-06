"""Whole-model test: does the fused add+RMSNorm kernel make real Qwen3-0.6B inference faster?

Variants (same weights, same H100, interleaved):
  hf_eager         Hugging Face Qwen3-0.6B as shipped (bf16, SDPA attention, eager PyTorch)
  seed_kernel      + our hand-written fused kernel in all 28 decoder layers
  deepseek_kernel  + DeepSeek's best verified kernel in all 28 decoder layers

Where the kernel goes (Qwen3DecoderLayer, after self-attention):
    hidden = residual + hidden; residual = hidden; hidden = post_attention_layernorm(hidden)
 -> residual, hidden = fused_add_rmsnorm(hidden, residual, weight, eps)

Measures:
  correctness : logits vs hf_eager (max |diff|, top-1 next-token agreement), greedy-generation match
  prefill     : latency of one forward pass, B=4 x T=1024 tokens (CUDA events, median)
  decode      : model.generate, B=16, 128-token prompt, 128 new tokens (greedy) -> tokens/sec

Run: python e2e/run_e2e.py   (reads the kernels from disk and calls this app)
"""
import modal

GPU = "H100!"
MODEL_ID = "Qwen/Qwen3-0.6B"

hf_cache = modal.Volume.from_name("kf-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch", "transformers", "accelerate")
    .add_local_file("evaluator/harness.py", "/root/harness.py")
)
app = modal.App("kf-e2e", image=image)


def _make_patched_forward(fused):
    """Qwen3DecoderLayer.forward with the post-attention add+norm replaced by `fused`."""
    arg_names = ("attention_mask", "position_ids", "cache", "use_cache", "position_embeddings")

    def forward(self, hidden_states, *args, **kwargs):
        kwargs.update(dict(zip(arg_names, args)))
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states=hidden_states, **kwargs)
        # --- fused: residual add + post_attention_layernorm in ONE kernel ---
        shape = hidden_states.shape
        C = shape[-1]
        h, out = fused(hidden_states.reshape(-1, C), residual.reshape(-1, C),
                       self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon)
        residual, hidden_states = h.view(shape), out.view(shape)
        # ---------------------------------------------------------------------
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

    return forward


@app.function(gpu=GPU, timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def run(kernels: dict, reps: int = 5) -> dict:
    import statistics
    import time

    import harness
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3 import modeling_qwen3 as mq

    t_start = time.time()
    gpu = torch.cuda.get_device_name()
    if "H100" not in gpu:
        return {"status": "wrong_gpu", "gpu": gpu}

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    cfg = model.config
    original_forward = mq.Qwen3DecoderLayer.forward

    # Load + re-verify each kernel with the referee before trusting it inside the model.
    # "torch_patch" = the same patch but with plain PyTorch math: must match hf_eager EXACTLY (validates the patch).
    variants = {"hf_eager": original_forward, "torch_patch": _make_patched_forward(harness.reference_eager)}
    kernel_checks = {}
    for name, code in kernels.items():
        fn = harness.load_candidate(code, name)
        corr = harness.check_correctness(fn)
        kernel_checks[name] = {"ok": corr["ok"], "max_err_out": corr.get("max_err_out")}
        if corr["ok"]:
            variants[name] = _make_patched_forward(fn)

    def use(name):
        mq.Qwen3DecoderLayer.forward = variants[name]

    # ------------------------------------------------------------ correctness vs hf_eager
    # Real text (no padding) for logits; left padding for batched greedy generation.
    texts = [
        "The transformer architecture processes a sequence of tokens by repeatedly applying attention and "
        "feed-forward layers. Each layer adds its output to a residual stream, which is normalized before the "
        "next sublayer. This design makes very deep networks trainable and is the basis of modern language models.",
        "Paris is the capital and largest city of France. It is located on the Seine river in the north of the "
        "country. The city is known for its museums, its architecture, and its cafes, and it attracts millions of "
        "visitors every year from all over the world.",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n"
        "        a, b = b, a + b\n    return b\n\nfor i in range(10):\n    print(i, fibonacci(i))\n",
        "Graphics processing units execute thousands of threads in parallel. Memory bandwidth often limits "
        "performance more than arithmetic throughput, so fusing several small operations into one kernel can "
        "reduce the number of trips to memory and speed up the program.",
    ]
    ids = [tok(t, return_tensors="pt").input_ids[0] for t in texts]
    L = min(len(i) for i in ids)
    text_ids = torch.stack([i[:L] for i in ids]).cuda()
    tok.padding_side = "left"
    prompts = ["The capital of France is", "In a transformer, the residual stream",
               "def fibonacci(n):\n    ", "Modal is a cloud platform that lets you"]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    P = enc.input_ids.shape[1]
    g = torch.Generator(device="cuda").manual_seed(0)

    ref = {}
    with torch.inference_mode():
        use("hf_eager")
        ref["logits"] = model(text_ids).logits.float()
        ref["gen"] = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    correctness = {"text_tokens_compared": int(text_ids.numel())}
    samples = {"hf_eager": tok.decode(ref["gen"][0, P:], skip_special_tokens=True)}
    with torch.inference_mode():
        for name in variants:
            if name == "hf_eager":
                continue
            use(name)
            logits = model(text_ids).logits.float()
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            new, new_ref = gen[:, P:], ref["gen"][:, P:]
            same = (new == new_ref)
            first_diff = [int((~s).nonzero()[0]) if (~s).any() else None for s in same]
            kl = torch.nn.functional.kl_div(logits.log_softmax(-1), ref["logits"].log_softmax(-1),
                                            log_target=True, reduction="none").sum(-1)
            correctness[name] = {
                "logits_bitwise_identical": bool(torch.equal(logits, ref["logits"])),
                "logits_max_abs_diff": round((logits - ref["logits"]).abs().max().item(), 4),
                "top1_agreement_pct": round(100 * (logits.argmax(-1) == ref["logits"].argmax(-1)).float().mean().item(), 2),
                "mean_kl": float(f"{kl.mean().item():.2e}"),
                "greedy_sequences_identical": f"{int(same.all(dim=1).sum())}/{len(prompts)}",
                "greedy_first_divergence_step": first_diff,
            }
            samples[name] = tok.decode(gen[0, P:], skip_special_tokens=True)

    # ------------------------------------------------------------ performance
    def cuda_time(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)  # ms

    prefill_ids = torch.randint(0, cfg.vocab_size, (4, 1024), device="cuda", generator=g)
    decode_prompt = torch.randint(0, cfg.vocab_size, (16, 128), device="cuda", generator=g)
    new_tokens = 128

    def prefill():
        model(prefill_ids)

    def decode():
        model.generate(decode_prompt, attention_mask=torch.ones_like(decode_prompt), max_new_tokens=new_tokens,
                       min_new_tokens=new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)

    def decode_prefill_only():
        model(decode_prompt)

    perf_variants = [n for n in variants if n != "torch_patch"]   # torch_patch is a correctness control only
    times = {n: {"prefill_ms": [], "generate_ms": [], "gen_prefill_ms": []} for n in perf_variants}
    with torch.inference_mode():
        for name in perf_variants:  # warm-up: Triton compile + CUDA/cuBLAS init
            use(name)
            prefill(); decode(); decode_prefill_only()
        order = list(perf_variants)
        for rep in range(reps):
            for name in (order if rep % 2 == 0 else order[::-1]):  # alternate order each rep
                use(name)
                times[name]["prefill_ms"].append(cuda_time(prefill))
                times[name]["generate_ms"].append(cuda_time(decode))
                times[name]["gen_prefill_ms"].append(cuda_time(decode_prefill_only))
    use("hf_eager")

    perf = {}
    for name, t in times.items():
        pre = statistics.median(t["prefill_ms"])
        gen = statistics.median(t["generate_ms"])
        decode_only = gen - statistics.median(t["gen_prefill_ms"])
        perf[name] = {
            "prefill_ms_B4xT1024": round(pre, 2),
            "prefill_tokens_per_s": round(4 * 1024 / (pre / 1e3)),
            "generate_ms_B16_128new": round(gen, 1),
            "decode_tokens_per_s": round(16 * new_tokens / (decode_only / 1e3)),
            "decode_ms_per_step": round(decode_only / new_tokens, 3),
            "raw": t,
        }
    base = perf["hf_eager"]
    for name, p in perf.items():
        p["prefill_speedup"] = round(base["prefill_ms_B4xT1024"] / p["prefill_ms_B4xT1024"], 3)
        p["decode_speedup"] = round(p["decode_tokens_per_s"] / base["decode_tokens_per_s"], 3)

    return {"status": "ok", "gpu": gpu, "model": MODEL_ID, "layers": cfg.num_hidden_layers,
            "kernel_checks": kernel_checks, "correctness": correctness, "samples": samples,
            "perf": perf, "reps": reps, "seconds": round(time.time() - t_start, 1)}
