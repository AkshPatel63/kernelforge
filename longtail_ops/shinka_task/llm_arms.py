"""Reasoning depth as a bandit arm.

Shinka picks among model strings with a UCB bandit. We register the SAME endpoint several times with a suffix
(`moonshotai/Kimi-K3.1-Pro:low`, `...:high`) and translate the suffix into per-call API settings here:
reasoning_effort and max_tokens. Calls that run out of tokens while still thinking (finish_reason=length with no
content) are retried once at effort "low", so a truncated deep call still yields a proposal.
Every call is logged to $LLM_CALL_LOG (JSONL) for per-arm statistics.
"""
import json
import os
import time

# api model name (as Shinka passes it) -> settings
ARMS = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": dict(api="deepseek-ai/DeepSeek-V4.1-Flash-1017", effort=None, max_tokens=64000),
    "moonshotai/Kimi-K3.1-Pro:low": dict(api="moonshotai/Kimi-K3.1-Pro", effort="low", max_tokens=16000),
    "moonshotai/Kimi-K3.1-Pro:high": dict(api="moonshotai/Kimi-K3.1-Pro", effort="high", max_tokens=64000),
}
# USD per million tokens (input, output), Modal Model APIs pricing page
PRICES = {"deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.25, 1.00), "moonshotai/Kimi-K3.1-Pro": (2.00, 10.00)}


def _usage(resp):
    u = getattr(resp, "usage", None)
    if u is None:
        return 0, 0, 0
    d = getattr(u, "completion_tokens_details", None)
    think = int(getattr(d, "reasoning_tokens", 0) or 0) if d is not None else 0
    return int(u.prompt_tokens or 0), int(u.completion_tokens or 0), think


def _cost(api, tin, tout):
    pin, pout = PRICES.get(api, (0.0, 0.0))
    return tin * pin / 1e6, tout * pout / 1e6


def _log(rec):
    path = os.environ.get("LLM_CALL_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def install():
    """Monkeypatch Shinka's OpenAI-compatible query functions (sync + async)."""
    import shinka.llm.query as q
    from shinka.llm.providers.result import QueryResult

    def settings(model, kwargs):
        arm = ARMS.get(model, dict(api=model, effort=None, max_tokens=kwargs.get("max_tokens", 32000)))
        kw = {k: v for k, v in kwargs.items() if k not in ("max_tokens", "reasoning_effort")}
        kw["max_tokens"] = arm["max_tokens"]
        if arm["effort"]:
            kw["reasoning_effort"] = arm["effort"]
        return arm, kw

    def result(model, msg, system_msg, msg_history, kwargs, content, thought, tin, tout, think, cin, cout, posteriors):
        hist = msg_history + [{"role": "user", "content": msg}, {"role": "assistant", "content": content}]
        return QueryResult(content=content, msg=msg, system_msg=system_msg, new_msg_history=hist, model_name=model,
                           kwargs=kwargs, input_tokens=tin, output_tokens=max(tout - think, 0), thinking_tokens=think,
                           cost=cin + cout, input_cost=cin, output_cost=cout, thought=thought,
                           model_posteriors=posteriors)

    async def query_async(client, model, msg, system_msg, msg_history, output_model, model_posteriors=None, **kwargs):
        if output_model is not None:
            raise NotImplementedError("structured output not supported for local OpenAI-compatible backends")
        arm, kw = settings(model, kwargs)
        messages = [{"role": "system", "content": system_msg}, *msg_history, {"role": "user", "content": msg}]
        tot = dict(tin=0, tout=0, think=0, cin=0.0, cout=0.0)
        attempts = [kw]
        if arm["effort"] not in (None, "low"):
            attempts.append({**kw, "reasoning_effort": "low", "max_tokens": 16000})  # fallback if truncated
        content, thought = "", ""
        for i, a in enumerate(attempts):
            t0 = time.time()
            resp = await client.chat.completions.create(model=arm["api"], messages=messages, n=1, **a)
            ch = resp.choices[0]
            content = ch.message.content or ""
            thought = getattr(ch.message, "reasoning_content", "") or ""
            tin, tout, think = _usage(resp)
            cin, cout = _cost(arm["api"], tin, tout)
            for k, v in zip(("tin", "tout", "think", "cin", "cout"), (tin, tout, think, cin, cout)):
                tot[k] += v
            _log(dict(t=time.time(), arm=model, attempt=i, effort=a.get("reasoning_effort"), max_tokens=a["max_tokens"],
                      finish=ch.finish_reason, content_chars=len(content), tin=tin, tout=tout, think=think,
                      usd=round(cin + cout, 5), s=round(time.time() - t0, 1)))
            if content.strip() and not (ch.finish_reason == "length" and "```" not in content):
                break
        return result(model, msg, system_msg, msg_history, kwargs, content, thought, tot["tin"], tot["tout"],
                      tot["think"], tot["cin"], tot["cout"], model_posteriors)

    def query_sync(client, model, msg, system_msg, msg_history, output_model, model_posteriors=None, **kwargs):
        arm, kw = settings(model, kwargs)
        messages = [{"role": "system", "content": system_msg}, *msg_history, {"role": "user", "content": msg}]
        t0 = time.time()
        resp = client.chat.completions.create(model=arm["api"], messages=messages, n=1, **kw)
        ch = resp.choices[0]
        tin, tout, think = _usage(resp)
        cin, cout = _cost(arm["api"], tin, tout)
        _log(dict(t=time.time(), arm=model, attempt=0, effort=kw.get("reasoning_effort"), max_tokens=kw["max_tokens"],
                  finish=ch.finish_reason, content_chars=len(ch.message.content or ""), tin=tin, tout=tout, think=think,
                  usd=round(cin + cout, 5), s=round(time.time() - t0, 1), sync=True))
        return result(model, msg, system_msg, msg_history, kwargs, ch.message.content or "",
                      getattr(ch.message, "reasoning_content", "") or "", tin, tout, think, cin, cout, model_posteriors)

    q.query_local_openai_async = query_async
    q.query_local_openai = query_sync
