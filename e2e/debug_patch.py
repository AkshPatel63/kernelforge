"""Debug: what does Qwen3Model pass to each decoder layer, and does a pass-through patch change outputs?

Run: modal run e2e/debug_patch.py
"""
import modal

from e2e.modal_e2e import GPU, MODEL_ID, hf_cache, image

app = modal.App("kf-e2e-debug", image=image)


@app.function(gpu=GPU, timeout=1200, volumes={"/root/.cache/huggingface": hf_cache})
def debug():
    import inspect

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3 import modeling_qwen3 as mq

    out = []
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    out.append("tokenizer padding_side: " + tok.padding_side)
    out.append("Qwen3Attention.forward signature: " + str(inspect.signature(mq.Qwen3Attention.forward)))

    orig = mq.Qwen3DecoderLayer.forward
    seen = []

    def spy(self, *args, **kwargs):
        if not seen:
            seen.append((len(args), sorted(kwargs)))
        return orig(self, *args, **kwargs)

    enc = tok(["The capital of France is"], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        mq.Qwen3DecoderLayer.forward = spy
        g_spy = model.generate(**enc, max_new_tokens=20, do_sample=False)
        out.append(f"layer called with {seen[0][0]} positional args, kwargs={seen[0][1]}")

        mq.Qwen3DecoderLayer.forward = orig
        g_ref = model.generate(**enc, max_new_tokens=20, do_sample=False)
        out.append("reference : " + repr(tok.decode(g_ref[0], skip_special_tokens=True)))
        out.append("spy (pass-through) identical: " + str(torch.equal(g_spy, g_ref)))
    return "\n".join(out)


@app.local_entrypoint()
def main():
    print(debug.remote())
