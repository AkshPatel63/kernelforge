# Autoresearch: LLM-driven GPU kernel optimization on Modal

An LLM proposes faster versions of a PyTorch op, Modal evaluates dozens of candidates in parallel on
GPUs, the best ones become parents of the next round. Everything is measured against **eager PyTorch
and `torch.compile`**, checked for correctness on **shapes and value ranges the LLM never sees**, and
logged so a dashboard can show speedup per dollar.

```
 laptop ──modal run --detach──►  run_research (Modal, CPU, detached, up to 8h)
                                   │  loop: pick parents → N LLM calls (parallel) → N candidates
                                   ▼
                          evaluate_remote.map(...)  ── one GPU container per candidate ──► N× L4/H100
                                   │  correctness (dev + hidden shapes, 3 value dists) → timing vs eager + torch.compile
                                   ▼
                       Modal Volume  autoresearch-results/runs/<tag>/<problem>/{summary.json, archive.jsonl, best.py,…}
                                   ▼
                          dashboard.py (live)  /  python -m autoresearch.report (merge teammates)
```

## Setup (once per teammate, ~5 min)

```bash
pip install modal && modal setup                      # your own Modal workspace / credits
modal secret create autoresearch-llm \
  LLM_BASE_URL=https://<model-api-host>/v1 LLM_API_KEY=... LLM_MODEL=<model name> \
  LLM_PRICE_IN_PER_M=<usd> LLM_PRICE_OUT_PER_M=<usd>  # prices optional (only for the cost display)
modal run modal_app.py::smoke                         # seed programs vs eager vs torch.compile on a GPU
```

* The secret must exist before **any** `modal run` (Modal resolves every function of the app).
* `llm.py` talks to any OpenAI-compatible `/v1/chat/completions` endpoint. If the hackathon's Model API
  differs, only `LLM.chat()` needs changing.
* The first `smoke` run tells you the real per-evaluation cost: look at `smoke took Xs`, and the
  `wall_s` per candidate in `archive.jsonl` later.

## Run two problems side by side

```bash
EVAL_GPU=L4 MAX_GPUS=8 modal run --detach modal_app.py::main \
    --problems rmsnorm_residual,adaln_modulate --owner noah --budget-usd 15
modal deploy dashboard.py                             # live view, auto-refreshes every 20 s
```

Both problems run as separate detached orchestrators sharing the GPU pool. You can close the laptop.
Per run: stops at `--budget-usd` (estimated GPU spend; overshoot ≤ one round), `--rounds`,
`--target-speedup`, or after 12 rounds without improvement. Last step re-verifies the top 3 with 200
timing iterations and `torch.compile` timed in the same process (`verified` in the report).

**Compare arms, not just problems.** `--strategy evo|greedy` (parent selection), `--n-candidates`, or
a different `LLM_MODEL` secret are the other knobs. Give each run an `--owner`/`--tag`.

**Deciding which problem is "better".** The report ranks runs at *equal spend* (the smallest spend any
run reached). But a bigger speedup on an op that is 3 % of the model is worth less than a smaller one on an
op that is 30 %: use the Amdahl table at the bottom of the report and fill in the *measured* runtime share.
Suggested rule: equal-spend verified speedup → projected savings → how well it demos.

## Using everyone's credits

Modal workspaces/credits are per person. Each teammate runs the same commands in their own workspace
on a different problem or arm, then merge:

```bash
modal volume get autoresearch-results runs ./results/noah      # each teammate
python -m autoresearch.report results/noah results/anna results/ben --out report.html --md report.md
```

Once a direction wins, put the *final* runs on one workspace with `EVAL_GPU='H100!'`
(`!` stops Modal from silently upgrading to H200, which would change the timings).
Develop on L4/A10 (cheap), report on H100.

## Replace the starter problems with real targets

`rmsnorm_residual` and `adaln_modulate` are generic starters to validate the pipeline. For the real
thing: profile the real model, take the hot chain of small memory-bound ops, copy
`autoresearch/problems/_template.py`, paste the exact PyTorch chain as `reference`, give realistic
`shapes_dev`, *different* `shapes_heldout` (odd sizes!), and set `runtime_share` to the measured
fraction of end-to-end GPU time. The problem is picked up automatically by name.
Test a hand-written kernel against any problem: `modal run modal_app.py::evaluate_file --problem X --path k.py`.

## How the evaluator keeps results honest

Static AST guard (no os/sys/streams/eval/open, no `torch.load`) → separate process with a hard timeout →
correctness on dev **and hidden** shapes × normal/large/outlier values with fresh seeds each time, input
tensors compared before/after (no in-place tricks), outputs must not alias inputs → inputs refreshed in
place from a pool before every timed call, last timed output re-verified (catches result caching) →
L2 flushed before each timed call → eager and `torch.compile` baselines timed by the identical harness.
Baseline machine drift is normalised with the eager time measured in the same container. Hidden-shape
failures are reported to the LLM without revealing the shapes.

Limits (be honest in the pitch): this is a seatbelt, not a sandbox; the container is the isolation
boundary. Candidates are tested on random data, not on activations from the real model: validate the
final kernel in the full model before claiming end-to-end numbers.

## Status of this code

Tested here on CPU (24 tests): the guard, every cheat above, the loop with a scripted LLM, report and
merge. The Modal app imports cleanly and the CLI parses, **but it has not been run on Modal or a GPU**
(no credentials in the sandbox). Expect to fix small things on the first `smoke` run, most likely:
Triton/torch version quirks in the image (`pip_install("torch")` floats; pin it once it works), and GPU
availability for your `EVAL_GPU`. Cost figures are estimates from list prices plus a 15 % allowance for
CPU/memory: the Modal billing page is the source of truth.

## Files

`modal_app.py` Modal functions + entrypoints · `dashboard.py` live report · `autoresearch/loop.py` search ·
`worker.py` + `evaluator.py` evaluation · `guard.py` static checks · `prompts.py`, `llm.py` proposer ·
`report.py` comparison/Amdahl · `problems/` research targets · `tests/` (`pytest -q`, needs torch on CPU)
