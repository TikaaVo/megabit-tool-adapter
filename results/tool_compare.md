# Eval report
Generated: 2026-11-30 20:39:15

## Summary

| model | HumanEval | HE+ | MBPP | MBPP+ | GSM8K | IFEval | BFCL | tool parse | tool name | tool choice | recovery name |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | n/a | n/a | n/a | n/a | n/a | n/a | 66.4% | 33.3% | 10.0% | 40.0% | 14.3% |
| exp1 | n/a | n/a | n/a | n/a | n/a | n/a | 66.0% | 90.0% | 40.0% | 40.0% | 28.6% |
| exp2 | n/a | n/a | n/a | n/a | n/a | n/a | 65.1% | 80.0% | 30.0% | 46.7% | 28.6% |
| exp3 | n/a | n/a | n/a | n/a | n/a | n/a | 64.7% | 93.3% | 36.7% | 40.0% | 28.6% |

## Details

### base
- path: `Qwen/Qwen2.5-1.5B-Instruct`
- BFCL V4 single-turn: 303/456 (66.4%); non-live 70.0%, live 60.8%, macro over 13 categories 65.1%
  - per category: irrelevance 65.0%, live_irrelevance 95.0%, live_multiple 40.0%, live_parallel 43.8%, live_parallel_multiple 25.0%, live_relevance 87.5%, live_simple 65.0%, multiple 82.5%, parallel 60.0%, parallel_multiple 72.5%, simple_java 57.5%, simple_javascript 62.5%, simple_python 90.0%
- tool eval: 30 probes on packaging; parse 33.3%, name 10.0%, choice 40.0%
- forced-choice tool name (one batched forward per probe, full-name log-prob): top-1 40.0%, macro 40.0%, mean rank 2.43; per tool: bash 5/6 edit 1/6 grep 0/6 read 6/6 todo_write 0/6
- tool eval packaging: 30 probes; parse 33.3%, name 10.0%, exact 0.0%
- macro over tools (equal weight per tool): name 10.0%, choice 40.0%, exact 0.0%
- recovery subset: 7 probes; parse 28.6%, name 14.3%, exact 0.0%

### exp1
- path: `runs/exp1/merged`
- BFCL V4 single-turn: 301/456 (66.0%); non-live 68.9%, live 61.4%, macro over 13 categories 64.7%
  - per category: irrelevance 65.0%, live_irrelevance 92.5%, live_multiple 42.5%, live_parallel 43.8%, live_parallel_multiple 33.3%, live_relevance 81.2%, live_simple 65.0%, multiple 82.5%, parallel 67.5%, parallel_multiple 72.5%, simple_java 47.5%, simple_javascript 55.0%, simple_python 92.5%
- tool eval: 30 probes on packaging; parse 90.0%, name 40.0%, choice 40.0%
- forced-choice tool name (one batched forward per probe, full-name log-prob): top-1 40.0%, macro 40.0%, mean rank 2.20; per tool: bash 5/6 edit 2/6 grep 1/6 read 4/6 todo_write 0/6
- tool eval packaging: 30 probes; parse 90.0%, name 40.0%, exact 0.0%
- macro over tools (equal weight per tool): name 40.0%, choice 40.0%, exact 0.0%
- recovery subset: 7 probes; parse 85.7%, name 28.6%, exact 0.0%

### exp2
- path: `runs/exp2/eval/tuned/merged`
- BFCL V4 single-turn: 297/456 (65.1%); non-live 69.6%, live 58.0%, macro over 13 categories 63.4%
  - per category: irrelevance 67.5%, live_irrelevance 92.5%, live_multiple 37.5%, live_parallel 37.5%, live_parallel_multiple 25.0%, live_relevance 81.2%, live_simple 62.5%, multiple 82.5%, parallel 62.5%, parallel_multiple 75.0%, simple_java 52.5%, simple_javascript 57.5%, simple_python 90.0%
- tool eval: 30 probes on packaging; parse 80.0%, name 30.0%, choice 46.7%
- forced-choice tool name (one batched forward per probe, full-name log-prob): top-1 46.7%, macro 46.7%, mean rank 2.20; per tool: bash 5/6 edit 3/6 grep 0/6 read 6/6 todo_write 0/6
- tool eval packaging: 30 probes; parse 80.0%, name 30.0%, exact 0.0%
- macro over tools (equal weight per tool): name 30.0%, choice 46.7%, exact 0.0%
- recovery subset: 7 probes; parse 71.4%, name 28.6%, exact 0.0%

### exp3
- path: `runs/exp3/best`
- merged: `runs/tool_compare/exp3/merged`
- BFCL V4 single-turn: 295/456 (64.7%); non-live 68.6%, live 58.5%, macro over 13 categories 63.3%
  - per category: irrelevance 65.0%, live_irrelevance 90.0%, live_multiple 40.0%, live_parallel 37.5%, live_parallel_multiple 25.0%, live_relevance 87.5%, live_simple 62.5%, multiple 82.5%, parallel 60.0%, parallel_multiple 75.0%, simple_java 50.0%, simple_javascript 57.5%, simple_python 90.0%
- tool eval: 30 probes on packaging; parse 93.3%, name 36.7%, choice 40.0%
- forced-choice tool name (one batched forward per probe, full-name log-prob): top-1 40.0%, macro 40.0%, mean rank 2.10; per tool: bash 5/6 edit 2/6 grep 1/6 read 3/6 todo_write 1/6
- tool eval packaging: 30 probes; parse 93.3%, name 36.7%, exact 0.0%
- macro over tools (equal weight per tool): name 36.7%, choice 40.0%, exact 0.0%
- recovery subset: 7 probes; parse 100.0%, name 28.6%, exact 0.0%

## Comparisons (first model = baseline)

### exp1 vs base
- tool name: down 1, up 10, McNemar p=0.012 (n=30)

### exp2 vs base
- tool name: down 1, up 7, McNemar p=0.070 (n=30)

### exp3 vs base
- tool name: down 2, up 10, McNemar p=0.039 (n=30)

## Notes

- The tool check is teacher-forced next-action imitation, not execution. Use an agent harness plus the seeded tests for task success.
- BFCL runs in prompting mode (schemas in the system prompt) and is scored by the official checker; only the model's `<tool_call>` JSON is normalized to the AST-call form the checker parses.
- HumanEval/MBPP pass@1 is greedy, one sample. With 164 HumanEval tasks the noise floor is around 4 points; treat small deltas as directional.
- Suggested gate: tool success up, HumanEval+/MBPP+ non-inferior, gsm8k/ifeval non-inferior.
