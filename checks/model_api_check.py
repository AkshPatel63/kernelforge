"""Check 2: can we call an open model through Modal Model APIs?

Setup: copy .env.example to .env and fill in the values from the Modal dashboard.
Run from the repo root:  python checks/model_api_check.py
"""
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

# Minimal .env loader, so we don't need python-dotenv.
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

required = ["MODAL_MODEL_API_URL", "MODAL_MODEL_NAME", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
missing = [k for k in required if not os.environ.get(k)]
if missing:
    sys.exit(f"Missing in .env: {', '.join(missing)}")

base_url = os.environ["MODAL_MODEL_API_URL"].rstrip("/")
if not base_url.endswith("/v1"):
    base_url += "/v1"

client = OpenAI(
    base_url=base_url,
    api_key=f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}",
)

prompt = (
    "Write a minimal Triton kernel (Python, using triton and triton.language) that computes "
    "out = x + y for two 1-D CUDA tensors, plus a Python wrapper function `add(x, y)`. "
    "Return only one ```python code block."
)

t0 = time.time()
resp = client.chat.completions.create(
    model=os.environ["MODAL_MODEL_NAME"],
    messages=[{"role": "user", "content": prompt}],
    max_tokens=1500,
)
dt = time.time() - t0

print(resp.choices[0].message.content)
print("\n---")
print(f"model:   {resp.model}")
print(f"latency: {dt:.1f}s")
if resp.usage:
    print(f"tokens:  in={resp.usage.prompt_tokens} out={resp.usage.completion_tokens}")
