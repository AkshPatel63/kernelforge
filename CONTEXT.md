# KernelForge: context for a new chat

> **For the AI assistant reading this:** paste this whole file into a new chat. I'm Aksh, a CS senior
> (SF State), at the **MomenTUM hackathon (TUM.ai)** in San Francisco. It is **Sunday Dec 6, ~6 AM**.
> **Feature freeze 11:00, hacking ends 13:00**, then pitches. I need fast, practical answers.

## How to talk to me
- I implemented **GPT-2 from scratch** (my project nano-infer). **Explain everything in GPT-2 terms**:
  `x.shape == (B, T, C)`, the block's `x = x + attn(ln_1(x))` / `ln_2`, prefill vs decode with KV cache.
- Top-level first, short answers; I'll ask where I want depth. Push back if I'm wrong.
- Never present unmeasured numbers as results.

## The event and the track
- Track: **Modal, "autoresearch"**: use Modal's **Model APIs** (+ GPUs, Sandboxes) to automate research.
- Modal judge (devrel) said: they care **more about the methodology** of the results than the results,
  and about **how clearly Modal helped automate the research**.
- Prizes: Modal track $5k/$3k/$2k credits; overall winner extra. Judges: founders, investors, Modal and Cognition people.
- Team of 3. A teammate is building his own version separately; the third teammate is on the dashboard.

## What we built: KernelForge
An AI research loop for GPU kernels:

```
DeepSeek V4.1 Flash (Modal Model API) writes Triton kernels   ← the "researcher"
        ↓ 6 in parallel per round, each with a different focus
Modal H100s run each kernel through our referee                ← the "lab"
        ↓ compile → correctness → anti-cheat → timing vs baselines (same GPU)
Measured results + errors go back into the next prompt          ← the loop
```

**The operation (only this one so far):** fused residual-add + RMSNorm from **Qwen3-0.6B** (C = 1024, bf16):
```python
h   = x + attn_out          # residual add  (in GPT-2: the x = x + attn(...) line)
out = rmsnorm(h) * weight   # the next norm (in GPT-2: ln_2, but RMSNorm: no mean subtraction, no bias)
# kernel: fused_add_rmsnorm(x, residual, weight, eps) -> (h, out), input viewed as (B*T, C)
```
Fusing = 1 kernel with 1 read + 1 write, instead of eager's ~8 kernels each going to GPU memory.

**Two timing sizes (same op, different B·T):**
- **B·T = 16** ("decode"): KV-cache decode, batch 16, T = 1. ~0.13 MB, so **launch overhead** dominates.
- **B·T = 4096** ("prefill"): 4 prompts × 1024 tokens. ~34 MB, so **memory bandwidth** dominates.
- We time **only this op** (µs per call). **No TTFT, no tokens/sec.** Whole-model impact not measured; likely < 1–2%.

## The referee (evaluator/harness.py)
1. **Compile:** code loads and runs (Triton compile errors are caught).
2. **Correctness:** compared to an fp32 "golden" answer; error must be ≤ 2× eager PyTorch's own bf16 error + 1e-3.
   16 checks: B·T ∈ {1, 7, 512, 4096, 16384} + **held-out** {3, 1000, 8191} × normal / large (8×) activations.
   Must return bf16 tensors of the right shape and must not modify its inputs.
3. **Anti-cheat:** PyTorch profiler; any PyTorch compute op (add, mean, rsqrt, …) → verdict `cheating`.
4. **Timing:** `triton.testing.do_bench` (warm-up, CUDA events, L2 flush, median), at B·T = 16 and 4096,
   vs **eager**, **torch.compile**, **Liger** (eager add + Liger RMSNorm: NOT fully fused, label it so) in the same container.
5. GPU pinned with `"H100!"` (plain "H100" got silently upgraded to H200 once); other GPUs → `wrong_gpu`.

**Validated:** 6 hand-written test kernels (1 good, 3 bugs incl. a 1-column off-by-one, 1 syntax error,
1 cheat) were all judged correctly; timing stable within ~2% across GPUs.

## Results (all measured on H100 80GB)

**Research loop run** `results/loop_1205_184948/`: 3 rounds × 6 kernels, ~7 min, 18 kernels:
16 correct, 2 compile errors, **0 wrong answers**. Seed = our hand-written kernel (score 0.966).

**Finalist re-check (the numbers to use)**: top 5 + seed + baselines side by side, **3 H100s × 5 reps, shuffled order**:

| Kernel | B·T=16 | vs torch.compile | B·T=4096 | vs torch.compile (min–max over GPUs) |
|---|---|---|---|---|
| DeepSeek best 5 (r2-c6, r1-c6, r3-c5, r3-c6, r2-c3) | 5.60–5.63 µs | 0.99× (tie) | 15.78–15.97 µs | **1.06–1.08×** (worst +5.6%) |
| torch.compile | 5.66 µs | 1.00× | 16.96 µs | 1.00× |
| our hand-written seed | 5.73 µs | 0.97× | 17.28 µs | 0.98× |
| eager PyTorch | 29.60 µs | 0.19× | 76.16 µs | 0.22× |

**Honest claims:**
- ✅ ~**7% faster than torch.compile at B·T = 4096**, verified (3 GPUs × 5 reps).
- ✅ ~**4.8× faster than eager** at 4096, ~5.3× at 16.
- ➖ **Tie** with torch.compile at B·T = 16 (launch-overhead bound; kernel changes can't remove that).
- ⚠️ The 5 finalists are **equally fast**; the loop's "improvement" from round 1 → 3 (score 1.017 → 1.020) was **noise**.
  Round 1 already found the win, then it **plateaued**. Showing this is part of the methodology story.
- ⚠️ Hardware limit at 4096 ≈ 10–11 µs (my estimate: 34 MB / ~3.35 TB/s). Not profiler-verified.

**What the winning kernels do (r1-c6):** (1) `C = 1024` as a compile-time constant with no masks, so wide
128-bit loads; (2) 4 rows per program at large B·T (1024 programs instead of 4096); (3) `evict_first` cache
hints on streamed data. **Which trick matters is unknown (no ablation yet).**
Note: DeepSeek's written HYPOTHESIS sometimes claims things its code doesn't do (r2-c6), so only measured code counts.

## Whole-model test (Qwen3-0.6B, HF transformers 5.26, H100; `results/e2e_1206_063627.json`)
Patched `Qwen3DecoderLayer.forward`: the post-attention `residual + hidden` → `post_attention_layernorm`
replaced by the fused kernel in all 28 layers. 2 H100s × 5 interleaved reps.

**Correctness (vs original HF):**
- Control (same patch, plain PyTorch math): **bitwise identical** logits, 4/4 greedy identical, so the patch is correct.
- Hand-written and DeepSeek kernels: top-1 agreement **99.4%** on 172 real-text tokens (1 flipped), mean KL 5e-5,
  logits max diff 0.25; greedy 2/4 identical over 64 tokens, the others diverge at token 19 / 28. Cause: bf16
  rounding (different summation order, 1/sqrt vs rsqrt), the normal behaviour of any non-bitwise kernel.
- (A first run showed 39% token match: that was a bug in MY test, right padding + random token IDs. Fixed.)

**Performance:**
| Variant | Prefill B=4,T=1024 | vs HF | Decode tok/s (B=16, 128 new) | vs HF |
|---|---|---|---|---|
| HF eager | 27.25 ms (150k tok/s) | 1.00× | 948 | 1.00× |
| + hand-written kernel | 25.57 ms (160k tok/s) | **1.066×** | 922 | 0.97× |
| + DeepSeek kernel | 25.67 ms (160k tok/s) | **1.062×** | 929 | 0.98× |

**Findings:**
- ✅ **Prefill ~6.5% faster for the whole model**: fusion saves ~60 µs × 28 layers ≈ 1.7 ms. Matches Amdahl.
- ❌ **Decode 2–3% slower**: HF `generate` is CPU/Python-overhead-bound (17 ms/step, GPU mostly idle), so faster
  GPU kernels can't help; Triton's Python launch likely costs a bit more CPU than PyTorch's ops (my explanation,
  not profiled). Real engines (vLLM) use CUDA graphs; not tested.
- ⚠️ **End to end, DeepSeek's kernel = our hand-written kernel.** The 6.5% comes from fusion itself; DeepSeek's
  extra ~1 µs/call edge over torch.compile is ~0.1% of a prefill, which is invisible at model level.
- Baseline is **HF eager**, not a torch.compile'd model or vLLM.

Pitch line: "Dropping the AI-found kernel into HF Qwen3-0.6B makes prefill 6.5% faster with the same outputs
(99.4% top-1 agreement). Decode doesn't speed up because HF's decode loop is CPU-bound, and at model level the gain
comes from fusion, not from the AI's extra edge over torch.compile."

Code: `e2e/modal_e2e.py` (the test), `e2e/run_e2e.py` (runner: `python e2e/run_e2e.py --gpus 2 --reps 5`),
`e2e/inspect_qwen3.py`, `e2e/debug_patch.py` (debug helpers). Weights cached in Modal Volume `kf-hf-cache`.

**DeepSeek quirk:** with thinking on, it sometimes reasons until the token cap (24k) and writes no code.
Fix in place: prompt says "think briefly"; on no-code it retries with thinking OFF
(`extra_body={"chat_template_kwargs": {"thinking": False}}`; answers in ~2 s).

## Repo: github.com/AkshPatel63/kernelforge (work on branch `aksh-spike`)
```
checks/gpu_check.py          H100 smoke test
checks/model_api_check.py    DeepSeek smoke test
checks/chat.py               terminal chat with DeepSeek (shows its thinking)
evaluator/harness.py         the referee (evaluate, compare)
evaluator/modal_app.py       Modal app "kf-evaluator" (deployed): evaluate(), compare(); sanity run entrypoint
evaluator/kernels/           6 sanity-test kernels
agent/llm.py                 DeepSeek client, task prompt, code extraction
agent/first_kernel.py        one kernel + retry on failure
agent/research_loop.py       the loop (rounds × k parallel candidates, scoring, JSON logs)
agent/recheck_finalists.py   side-by-side re-timing of top kernels on several GPUs
results/                     sanity.json, first_kernel_*.json, loop_*/ (candidates.jsonl, summary.json, best_kernel.py, finalist_recheck.json)
README.md                    team plan, roles, JSON contract
```
Everything above is committed on `aksh-spike` (as of ~6:45 AM Sunday).

**Commands** (from repo root, `source .venv/bin/activate`; Modal profile `akshpatel63`; `.env` holds the Model API URL, model name and proxy token, gitignored, never commit or paste it):
```bash
modal deploy evaluator/modal_app.py                      # after any evaluator change
modal run evaluator/modal_app.py                         # sanity suite
python agent/research_loop.py --rounds 3 --k 6           # the loop
python agent/recheck_finalists.py                        # re-check latest loop's top 5
```
Score used by the loop = geometric mean of speedup vs torch.compile at B·T = 16 and 4096.

## Modal usage (for the "how Modal helped" slide)
- **Model APIs:** DeepSeek V4.1 Flash shared endpoint `kf-researcher` (pay-per-token; ~$0.25 / $1 per M tokens).
- **H100s:** each candidate judged on its own H100; 6 in parallel per round; deployed app `kf-evaluator`.
- **Not yet:** Modal **Sandboxes** for isolating AI-written code (currently runs in a normal Modal Function).
- Credits: $250 per person, redeemed. Modal enabled GPUs after our card was declined.

## What's left (decided: whole-model test is DONE; freeze at 11:00)
- Record a backup demo run (research loop round printing red/green verdicts) and build slides.
- Optional if time: AI vs random search (same GPU budget); QK-norm + RoPE as a second op (part of attention);
  stronger model (Qwen3.8-Max / Kimi K3) to push prefill toward the ~10–11 µs limit.
- Not done: Modal Sandboxes for isolating AI code (mention as next step), ablation of which kernel trick matters.
- Matmul / attention itself: deliberately NOT targeted (cuBLAS / FlashAttention are near peak).

## Pitch (2–3 min)
Problem (kernel tuning is slow trial and error; AI kernels are often silently wrong) → what we built
(loop diagram) → live or recorded demo of a round (cards go red/green) → verified results table →
methodology (referee validation, held-out sizes, anti-cheat, re-check exposed fake progress) →
why Modal (Model APIs + parallel H100s) → honest limits + next steps.
**Record a backup demo run before 11:00.** Don't claim whole-model speedup, other GPUs or other models.

Questions to be ready for: How do you know it's correct? How do you know it's not noise? Why not just
torch.compile? Does the whole model get faster? Why a tie at small sizes? What did Modal enable?
