# Eval report
Generated: 2026-11-30 20:38:32

## Summary

| model | HumanEval | HE+ | MBPP | MBPP+ | GSM8K | IFEval | BFCL | tool parse | tool name | tool choice | recovery name |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 52.4% | 47.0% | 56.1% | 48.7% | 56.5% | 44.5% | 66.4% | 33.3% | 10.0% | 40.0% | 14.3% |
| tuned | 50.6% | 45.7% | 54.5% | 47.6% | 56.8% | 44.2% | 64.7% | 93.3% | 36.7% | 40.0% | 28.6% |

## Details

### base
- path: `Qwen/Qwen2.5-1.5B-Instruct`
- humaneval: base 86/164 (52.4%), plus 77/164 (47.0%)
- mbpp: base 212/378 (56.1%), plus 184/378 (48.7%)
- gsm8k: flexible 56.5%, strict 36.4%
- ifeval: prompt loose 44.5%, prompt strict 40.3%
- BFCL V4 single-turn: 303/456 (66.4%); non-live 70.0%, live 60.8%, macro over 13 categories 65.1%
  - per category: irrelevance 65.0%, live_irrelevance 95.0%, live_multiple 40.0%, live_parallel 43.8%, live_parallel_multiple 25.0%, live_relevance 87.5%, live_simple 65.0%, multiple 82.5%, parallel 60.0%, parallel_multiple 72.5%, simple_java 57.5%, simple_javascript 62.5%, simple_python 90.0%
- tool eval: 30 probes on packaging; parse 33.3%, name 10.0%, choice 40.0%
- forced-choice tool name (one batched forward per probe, full-name log-prob): top-1 40.0%, macro 40.0%, mean rank 2.43; per tool: bash 5/6 edit 1/6 grep 0/6 read 6/6 todo_write 0/6
- tool eval packaging: 30 probes; parse 33.3%, name 10.0%, exact 0.0%
- macro over tools (equal weight per tool): name 10.0%, choice 40.0%, exact 0.0%
- recovery subset: 7 probes; parse 28.6%, name 14.3%, exact 0.0%

### tuned
- path: `runs/exp3/best`
- merged: `runs/exp3/eval/tuned/merged`
- humaneval: base 83/164 (50.6%), plus 75/164 (45.7%)
- mbpp: base 206/378 (54.5%), plus 180/378 (47.6%)
- gsm8k: flexible 56.8%, strict 37.0%
- ifeval: prompt loose 44.2%, prompt strict 40.5%
- BFCL V4 single-turn: 295/456 (64.7%); non-live 68.6%, live 58.5%, macro over 13 categories 63.3%
  - per category: irrelevance 65.0%, live_irrelevance 90.0%, live_multiple 40.0%, live_parallel 37.5%, live_parallel_multiple 25.0%, live_relevance 87.5%, live_simple 62.5%, multiple 82.5%, parallel 60.0%, parallel_multiple 75.0%, simple_java 50.0%, simple_javascript 57.5%, simple_python 90.0%
- tool eval: 30 probes on packaging; parse 93.3%, name 36.7%, choice 40.0%
- forced-choice tool name (one batched forward per probe, full-name log-prob): top-1 40.0%, macro 40.0%, mean rank 2.10; per tool: bash 5/6 edit 2/6 grep 1/6 read 3/6 todo_write 1/6
- tool eval packaging: 30 probes; parse 93.3%, name 36.7%, exact 0.0%
- macro over tools (equal weight per tool): name 36.7%, choice 40.0%, exact 0.0%
- recovery subset: 7 probes; parse 100.0%, name 28.6%, exact 0.0%

## Comparisons (first model = baseline)

### tuned vs base
- humaneval base: down 10, up 7, McNemar p=0.629
- humaneval plus: down 11, up 9, McNemar p=0.824
- mbpp base: down 23, up 17, McNemar p=0.430
- mbpp plus: down 19, up 15, McNemar p=0.608
- tool name: down 2, up 10, McNemar p=0.039 (n=30)

## Notes

- The tool check is teacher-forced next-action imitation, not execution. Use an agent harness plus the seeded tests for task success.
- BFCL runs in prompting mode (schemas in the system prompt) and is scored by the official checker; only the model's `<tool_call>` JSON is normalized to the AST-call form the checker parses.
- HumanEval/MBPP pass@1 is greedy, one sample. With 164 HumanEval tasks the noise floor is around 4 points; treat small deltas as directional.
- Suggested gate: tool success up, HumanEval+/MBPP+ non-inferior, gsm8k/ifeval non-inferior.
