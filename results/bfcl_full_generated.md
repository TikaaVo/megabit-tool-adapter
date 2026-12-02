# Eval report
Generated: 2026-12-02 19:04:31

## Summary

| model | HumanEval | HE+ | MBPP | MBPP+ | GSM8K | IFEval | BFCL | tool parse | tool name | tool choice | recovery name |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | n/a | n/a | n/a | n/a | n/a | n/a | 64.2% | n/a | n/a | n/a | n/a |
| exp3 | n/a | n/a | n/a | n/a | n/a | n/a | 63.2% | n/a | n/a | n/a | n/a |

## Details

### base
- path: `Qwen/Qwen2.5-1.5B-Instruct`
- BFCL V4 single-turn: 2338/3641 (64.2%); non-live 74.1%, live 58.1%, macro over 13 categories 63.5%
  - per category: irrelevance 65.4%, live_irrelevance 58.4%, live_multiple 56.6%, live_parallel 43.8%, live_parallel_multiple 25.0%, live_relevance 87.5%, live_simple 65.5%, multiple 85.0%, parallel 70.5%, parallel_multiple 64.5%, simple_java 55.0%, simple_javascript 62.0%, simple_python 86.8%

### exp3
- path: `runs/exp3/best`
- merged: `runs/bfcl_full/exp3/merged`
- BFCL V4 single-turn: 2300/3641 (63.2%); non-live 73.2%, live 57.0%, macro over 13 categories 61.8%
  - per category: irrelevance 63.3%, live_irrelevance 55.8%, live_multiple 57.1%, live_parallel 37.5%, live_parallel_multiple 25.0%, live_relevance 87.5%, live_simple 62.8%, multiple 85.0%, parallel 70.0%, parallel_multiple 67.0%, simple_java 51.0%, simple_javascript 56.0%, simple_python 85.8%

## Comparisons (first model = baseline)

### exp3 vs base

## Notes

- The tool check is teacher-forced next-action imitation, not execution. Use an agent harness plus the seeded tests for task success.
- BFCL runs in prompting mode (schemas in the system prompt) and is scored by the official checker; only the model's `<tool_call>` JSON is normalized to the AST-call form the checker parses.
- HumanEval/MBPP pass@1 is greedy, one sample. With 164 HumanEval tasks the noise floor is around 4 points; treat small deltas as directional.
- Suggested gate: tool success up, HumanEval+/MBPP+ non-inferior, gsm8k/ifeval non-inferior.
