# megabit-trajectories: tool-calling fine-tune study

A LoRA fine-tune of `Qwen/Qwen2.5-1.5B-Instruct` on
[megabit-trajectories](https://huggingface.co/datasets/Sumama-Jameel/megabit-trajectories), using a Laptop RTX 5070 Ti with 12GB VRAM,
evaluated for one question: **does this dataset make a model better at calling
tools, without making it worse at writing code?**

The short answer is in [REPORT.md](REPORT.md). This file is the map.

## Headline

Held-out repo (`packaging`, never trained on), 30 stratified probes + standard benchmarks:

| | base | tuned | Δ |
|---|---|---|---|
| emits a well-formed tool call | 33.3% | **93.3%** | **+60.0** |
| correct tool name | 10.0% | **36.7%** | **+26.7** (p=0.039) |
| forced-choice tool selection | 40.0% | 40.0% | 0 |
| HumanEval+ | 47.0% | 45.7% | −1.3 (p=0.82) |
| MBPP+ | 48.7% | 47.6% | −1.1 (p=0.61) |
| BFCL V4 single-turn (full, 3,641 cases) | 64.2% | 63.2% | −1.0 (p=0.0017) |

The gain is almost entirely **emission** — the model stops narrating and starts
calling — not **selection**. Forced-choice accuracy is unchanged at 40%. That
distinction is the point of the report.

## What is in here

```
eda.py             token budget, loss budget, chat-template round trip, corpus skews
tool_analysis.py   tool coverage, argument coverage, schema drift, tool transitions
train.py           LoRA SFT (assistant-only loss, repo/tool balancing, calls_only)
eval_suite.py      code + retention + tool probes + BFCL, base-vs-tuned regression gate
bfcl_server.py     OpenAI-compatible /v1/completions server for a local HF model
bfcl_local.py      BFCL model registration + <tool_call> JSON -> name(arg=value)
results/           the numbers in REPORT.md, including the generated reports
```

The dataset itself is not vendored. Every script takes `--root PATH` pointing at
a checkout of the dataset repo (the one containing `episodes/`).

## Reproduce

```bash
# 0. env (one GPU, 12 GB is enough)
uv venv .venv && uv pip install --python .venv/bin/python \
    torch transformers peft datasets evalplus lm-eval accelerate
uv venv .venv-bfcl && uv pip install --python .venv-bfcl/bin/python bfcl-eval soundfile

DS=../megabit-trajectories        # dataset checkout

# 1. EDA
.venv/bin/python eda.py --root $DS
.venv/bin/python tool_analysis.py --root $DS

# 2. train (~13 min on a 12 GB card, 23 steps, 71 MB adapter)
.venv/bin/python train.py --root $DS --out runs/exp3 \
    --lr 5e-5 --tool_alpha 0.5 --name_weight 4 --calls_only

# 3. evaluate (~45 min: HumanEval, MBPP, GSM8K, IFEval, 30 tool probes)
.venv/bin/python eval_suite.py --root $DS \
    --model base=Qwen/Qwen2.5-1.5B-Instruct --model tuned=runs/exp3/best \
    --tasks code,retention,tool --out runs/exp3/eval

# 4. BFCL (~25 min for two models; --bfcl_per_category 0 = all 3,641 single-turn cases)
.venv/bin/python eval_suite.py --root $DS \
    --model base=Qwen/Qwen2.5-1.5B-Instruct --model tuned=runs/exp3/best \
    --tasks bfcl --bfcl_per_category 0 --bfcl_threads 6 --out runs/bfcl_full
```

`eval_suite.py` writes `REPORT.md` + `summary.json` into `--out`, reuses finished
results on rerun (`--reuse`), and prints paired McNemar tests against base.

## Scope

- One model (Qwen2.5-1.5B-Instruct), one dataset, 43 eligible episodes, 24 in train.
- Tool-call quality is measured as *next-action imitation* and BFCL AST accuracy.
  Task success (does the agent fix the repo) needs a separate execution harness and
  was **not** measured.
- BFCL runs in prompting mode through the official CLI + checker; only the output
  format is adapted locally (`<tool_call>` JSON → `name(arg=value)`).
- Multi-turn / agentic / memory / web-search BFCL categories are out of scope: they
  need an execution loop.
