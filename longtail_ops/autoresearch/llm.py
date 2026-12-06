"""Thin OpenAI-compatible chat client. Point it at any provider that speaks /v1/chat/completions
(the hackathon's Model API, OpenAI, a self-hosted vLLM on Modal, ...) with three env vars:

    LLM_BASE_URL   e.g. https://<provider>/v1       (unset = OpenAI default)
    LLM_API_KEY
    LLM_MODEL      model name as the provider spells it

Optional: LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M (USD per million tokens) so the report can show LLM
spend next to Modal spend; LLM_MAX_TOKENS (default 8000); LLM_MAX_TOKENS_PARAM ("max_tokens" or
"max_completion_tokens" for providers that renamed it).
"""
from __future__ import annotations

import os
import time


class LLM:
    def __init__(self, base_url=None, api_key=None, model=None, price_in=0.0, price_out=0.0,
                 max_tokens=8000, max_tokens_param="max_tokens"):
        from openai import OpenAI

        if not model:
            raise ValueError("LLM_MODEL is not set")
        self.client = OpenAI(base_url=base_url or None, api_key=api_key or "none", timeout=600)
        self.model = model
        self.price_in, self.price_out = price_in, price_out
        self.max_tokens, self.max_tokens_param = max_tokens, max_tokens_param

    @classmethod
    def from_env(cls) -> "LLM":
        e = os.environ
        return cls(
            base_url=e.get("LLM_BASE_URL"), api_key=e.get("LLM_API_KEY"), model=e.get("LLM_MODEL"),
            price_in=float(e.get("LLM_PRICE_IN_PER_M", 0) or 0),
            price_out=float(e.get("LLM_PRICE_OUT_PER_M", 0) or 0),
            max_tokens=int(e.get("LLM_MAX_TOKENS", 8000)),
            max_tokens_param=e.get("LLM_MAX_TOKENS_PARAM", "max_tokens"),
        )

    def chat(self, messages: list[dict], temperature: float = 0.8) -> tuple[str, dict]:
        last = None
        for attempt in range(4):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    **{self.max_tokens_param: self.max_tokens},
                )
                u = r.usage
                usage = {"in": getattr(u, "prompt_tokens", 0) or 0, "out": getattr(u, "completion_tokens", 0) or 0}
                return r.choices[0].message.content or "", usage
            except Exception as e:  # rate limits, timeouts, 5xx
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call failed after retries: {last}")

    def cost(self, usage: dict) -> float:
        return (usage.get("in", 0) * self.price_in + usage.get("out", 0) * self.price_out) / 1e6
