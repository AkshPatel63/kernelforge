"""Interactive terminal chat with the researcher model (Modal Model APIs).

Run from the repo root:  python checks/chat.py
Commands:  /reset  clear the conversation    /quit  exit
Thinking is shown dimmed, the answer in normal text.
"""
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

base_url = os.environ["MODAL_MODEL_API_URL"].rstrip("/")
if not base_url.endswith("/v1"):
    base_url += "/v1"
client = OpenAI(
    base_url=base_url,
    api_key=f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}",
)
model = os.environ["MODAL_MODEL_NAME"]

DIM, RESET, BOLD = "\033[2m", "\033[0m", "\033[1m"
history = []

print(f"{BOLD}Chatting with {model}{RESET}  (/reset, /quit)\n")
while True:
    try:
        prompt = input(f"{BOLD}you> {RESET}").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not prompt:
        continue
    if prompt == "/quit":
        break
    if prompt == "/reset":
        history.clear()
        print("(conversation cleared)\n")
        continue

    history.append({"role": "user", "content": prompt})
    t0 = time.time()
    answer, in_thinking = [], False
    try:
        stream = client.chat.completions.create(
            model=model, messages=history, max_tokens=4000, stream=True,
            stream_options={"include_usage": True},
        )
        usage = None
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            thinking = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if thinking:
                if not in_thinking:
                    sys.stdout.write(f"{DIM}[thinking]\n")
                    in_thinking = True
                sys.stdout.write(thinking)
            if delta.content:
                if in_thinking:
                    sys.stdout.write(f"{RESET}\n\n")
                    in_thinking = False
                if not answer:
                    sys.stdout.write(f"{BOLD}deepseek>{RESET} ")
                answer.append(delta.content)
                sys.stdout.write(delta.content)
            sys.stdout.flush()
    except Exception as e:  # keep the chat alive on errors (e.g. 429 rate limit)
        print(f"{RESET}\n[error] {e}\n")
        history.pop()
        continue

    history.append({"role": "assistant", "content": "".join(answer)})
    info = f"{time.time() - t0:.1f}s"
    if usage:
        info += f", tokens in={usage.prompt_tokens} out={usage.completion_tokens}"
    print(f"{RESET}\n{DIM}({info}){RESET}\n")
