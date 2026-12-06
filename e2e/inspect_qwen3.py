"""Print the installed transformers' Qwen3 decoder-layer code, so the patch matches it exactly.

Run: modal run e2e/inspect_qwen3.py
"""
import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "transformers", "accelerate")
app = modal.App("kf-inspect-qwen3", image=image)


@app.function(timeout=600)
def show():
    import inspect

    import transformers
    from transformers.models.qwen3 import modeling_qwen3 as m

    return (f"transformers {transformers.__version__}\n\n"
            + inspect.getsource(m.Qwen3DecoderLayer)
            + "\n\n" + inspect.getsource(m.Qwen3RMSNorm))


@app.local_entrypoint()
def main():
    print(show.remote())
