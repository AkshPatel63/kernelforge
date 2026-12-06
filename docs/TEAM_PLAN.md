# KernelForge

**An autoresearch loop for GPU kernels, built on Modal.**
An open model (via Modal Model APIs) proposes optimized Triton kernels, Modal H100s test them in parallel,
and a strict evaluator rejects anything wrong. Only measured, verified speedups survive.

MomenTUM hackathon, Modal track ("autoresearch"). The Modal judge said they care most about the
**methodology** of the results and **how clearly Modal helped automate the research**.

---

## The idea in one picture

```
Qwen3-0.6B  →  we take ONE operation: fused residual-add + RMSNorm (hidden=1024, bf16)
                        ↓
DeepSeek V4.1 Flash (Modal Model API)  =  the "researcher": writes candidate kernels + a hypothesis each
                        ↓
Modal H100s (parallel)  =  the "lab": compile → correctness check → timing
                        ↓
results + errors go back to DeepSeek  →  next round (repeat 5–10 rounds)
                        ↓
report: best VERIFIED kernel vs PyTorch eager / torch.compile / Liger
```

- **Qwen** is where the problem comes from. We don't optimize the whole model, just one operation, tested on random tensors of Qwen's shapes.
- **DeepSeek** writes the code. It's called from our Python code, not as a chatbot.
- **Modal** provides both the LLM (Model APIs) and the GPUs, all on one account.

## What we show in the presentation

1. **Live demo:** press "Start research". Candidate cards appear, run in parallel on H100s, and turn red (compile error / wrong output) or green (correct + time). The best-time line drops round by round.
2. **Results table (measured, not claimed yet):** eager vs torch.compile vs Liger vs our best kernel, in µs and speedup.
3. **Methodology numbers:** experiments run, minutes taken, candidates rejected (wrong / cheating / didn't compile).
4. **Key experiment:** agent-guided search vs random parameter search **with the same GPU budget**.
5. **Optional:** Qwen tokens/sec before/after. Only if profiling shows RMSNorm is a big enough share of runtime.

A recorded backup run is mandatory in case GPUs queue on stage.

---

## Status (Sat Dec 5, ~5 PM)

| Piece | Status |
|---|---|
| Modal account + credits (workspace `akshpatel63`) | ✅ works |
| H100 on Modal (`checks/gpu_check.py`) | ✅ works: H100 80GB, torch 2.15, Triton 3.9, ~5 s round trip |
| Model API: DeepSeek V4.1 Flash endpoint `kf-researcher` | ✅ works: ~1–3 s per reply, fractions of a cent |
| Evaluator (compile → correctness → timing) | ⏳ next |
| Agent loop | ⏳ |
| Dashboard | ⏳ |

## Who does what

| Person | Owns | Folder |
|---|---|---|
| **Aksh** | Evaluator on Modal: run kernel code in a Sandbox, correctness vs PyTorch, timing vs eager/compile/Liger, parallel fan-out | `evaluator/` |
| **Teammate 2** | Agent loop: prompt DeepSeek, extract code, send to evaluator, feed back results, keep the research log (JSON) | `agent/` |
| **Teammate 3** | Dashboard: live research log, candidate cards, improvement curve, results table. Start with **fake JSON** now and switch to real data later | `dashboard/` |

**Shared contract:** every experiment produces one JSON record, so all three parts can be built in parallel:

```json
{
  "round": 2,
  "candidate_id": "r2-c4",
  "hypothesis": "process 2 rows per program to cut launch overhead",
  "code": "...",
  "status": "ok | compile_error | incorrect | timeout",
  "error": null,
  "max_abs_error": 0.0039,
  "latency_us": 41.2,
  "baseline_eager_us": 98.0,
  "baseline_compile_us": 45.1,
  "baseline_liger_us": 43.0
}
```

## Timeline

| When | Milestone | Go / no-go |
|---|---|---|
| Sat ~7 PM | Evaluator runs one hand-written kernel + baselines on H100 | If not working by 8 PM, simplify |
| Sat ~9 PM | One DeepSeek kernel goes through the evaluator end to end | |
| Sat ~midnight | Full loop: multiple rounds, parallel candidates, JSON log | |
| Sun ~4 AM | Random-search comparison + dashboard on real data | |
| Sun ~8 AM | Record the backup demo run, freeze results | |
| **Sun 11:00** | **Feature freeze.** Polish, slides, practice the pitch out loud | |
| Sun 13:00 | Hacking ends | |

## Rules for honest results

- No speedup number goes on a slide unless it was measured by the evaluator.
- Correctness is checked before timing. Wrong kernels are never ranked.
- Timing: warm-up, CUDA events, median of many runs, baselines measured in the same container.
- If we don't beat torch.compile / Liger, we say so. The methodology is the product.

---

## Setup

```bash
git clone https://github.com/AkshPatel63/kernelforge.git && cd kernelforge
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install modal openai
modal setup                     # log in (join workspace akshpatel63 if invited)
cp .env.example .env            # ask Aksh for the 4 values privately; never commit .env
```

Checks:

```bash
modal run checks/gpu_check.py          # should print NVIDIA H100
python checks/model_api_check.py       # DeepSeek writes a tiny Triton kernel
python checks/chat.py                  # chat with DeepSeek in the terminal (shows its thinking)
```
