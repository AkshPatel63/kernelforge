"""DeepSeek (Modal Model APIs) client, the task prompt, and code extraction."""
import os
import re
import time
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()
MODEL = os.environ["MODAL_MODEL_NAME"]
_base = os.environ["MODAL_MODEL_API_URL"].rstrip("/")
client = OpenAI(
    base_url=_base if _base.endswith("/v1") else _base + "/v1",
    api_key=f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}",
    max_retries=5,  # backs off on 429 rate limits
)


SYSTEM_PROMPT = """You are an expert GPU performance engineer writing Triton kernels for an NVIDIA H100 \
(Triton 3.9, PyTorch 2.15). You write correct code first, then fast code."""

TASK_PROMPT = """Write a fused residual-add + RMSNorm kernel in Triton, as used in a Qwen3 decoder block \
(the `x = x + attn_out` followed by the next RMSNorm).

## Required interface
Define a Python function:

    fused_add_rmsnorm(x, residual, weight, eps) -> (h, out)

- x, residual: CUDA tensors of shape (M, 1024), dtype torch.bfloat16, contiguous. M = batch*seq_len
  (M = 1..16 in decode, up to 16384 in prefill; your kernel must work for ANY M >= 1).
- weight: shape (1024,), bfloat16.
- eps: float (1e-6).
- Return two NEW bfloat16 tensors of shape (M, 1024). Do not modify the inputs.

## Exact semantics (this PyTorch code is the reference)
```python
def reference(x, residual, weight, eps):
    h = x + residual                                   # bf16 add (round to bf16)
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)   # stats in fp32
    return h, weight * hf.to(h.dtype)                  # cast to bf16, then multiply by weight
```

## Rules
- All math must happen inside your own @triton.jit kernel(s). Use torch only to allocate outputs
  (torch.empty / torch.empty_like). Calling torch math ops (add, mul, mean, rsqrt, .float(), .to(), ...)
  is detected and rejected.
- Accumulate the mean of squares in fp32.
- Imports allowed: torch, triton, triton.language as tl.

## How you are judged
1. Correctness on many M values and input scales vs an fp32 reference (must be within 2x of PyTorch's own bf16 error).
2. Median latency (H100, L2 flushed) at M=16 (decode) and M=4096 (prefill).
   Current baselines at M=4096: PyTorch eager 75.5 us, torch.compile 17.0 us.
   This op is memory-bound: it moves ~34 MB at M=4096; H100 HBM3 peaks around 3.35 TB/s.

## Answer format
First a line starting with `HYPOTHESIS:` giving your main optimization idea in one sentence.
Then exactly ONE ```python code block containing the complete, self-contained module."""


THINK_BRIEFLY = ("Keep your private reasoning short (well under 2,000 words): decide on one idea, "
                 "then write the code. Do not draft the full kernel more than once in your reasoning.")


def chat(messages, max_tokens=24000, thinking=True):
    """Returns (answer_text, reasoning_text, info_dict).

    thinking=False turns DeepSeek's reasoning phase off (answers in seconds). With thinking on,
    DeepSeek sometimes reasons until max_tokens and never writes the answer.
    """
    t0 = time.time()
    extra = {} if thinking else {"chat_template_kwargs": {"thinking": False}}
    resp = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=max_tokens, extra_body=extra)
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    info = {"latency_s": round(time.time() - t0, 1), "thinking": thinking,
            "tokens_in": resp.usage.prompt_tokens if resp.usage else None,
            "tokens_out": resp.usage.completion_tokens if resp.usage else None}
    return msg.content or "", reasoning, info


def extract(answer):
    """Pull the hypothesis line and the last ```python block out of a reply."""
    m = re.search(r"HYPOTHESIS:\s*(.+)", answer)
    hypothesis = m.group(1).strip() if m else None
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL)
    code = blocks[-1] if blocks else None
    return hypothesis, code
