# Report: is `megabit-trajectories` useful for a tool-calling fine-tune?

**Verdict up front.** Yes, for one narrow job: making a model *act* — emit a
well-formed tool call instead of narrating — on this exact eight-tool vocabulary,
with code quality preserved and a small, measurable cost to external tool calling
(−1.0 BFCL points, p=0.0017). No, for the job most people mean by "tool-use
fine-tune": it did not improve tool *selection*, and it cannot, because the corpus
contains almost no selection signal. The two effects are routinely conflated by
"tool name accuracy" metrics; §2.5 separates them.

Everything below is measured on one model (`Qwen/Qwen2.5-1.5B-Instruct`), one
dataset, and one held-out repository. Numbers are reproducible from
`results/` with the commands in [README.md](README.md).

---

## 1. Protocol

| | |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Adaptation | LoRA r=16, 2 epochs, 23 optimizer steps, lr 5e-5, max_len 12,288, accum 8 |
| Loss | assistant tokens only; `--calls_only` (narration on call turns masked); tool-call tokens weighted by call frequency (`--tool_alpha 0.5`); tool-name tokens ×4 (`--name_weight 4`); repo-balanced sampling (`--repo_alpha 0.5`) |
| Train / val / test | 24 / 5 / 14 episodes, `packaging` held out entirely |
| Tool eval | 30 probes stratified over the five target tools, teacher-forced next action, plus a forced-choice metric that scores every schema name's full-token log-prob at the call site (no generation involved) |
| Code eval | EvalPlus HumanEval(+), MBPP(+); GSM8K and IFEval as retention checks |
| External | BFCL V4 single-turn, prompting mode, official CLI + checker |

Two prior runs are included for context: `exp1` (lr 1e-4, no tool weighting) and
`exp2` (lr 5e-5, tool weighting). `exp3` is the main run described above.

**Not measured:** whether an agent *fixes the repo*. That needs an execution
harness and the seeded tests. Everything here is next-action imitation and AST
scoring.

---

## 2. Results

### 2.1 Code retention

| run | config | HumanEval | HE+ | MBPP | MBPP+ | GSM8K | IFEval |
|---|---|---|---|---|---|---|---|
| base | — | 52.4 | 47.0 | 56.1 | 48.7 | 56.5 | 44.5 |
| exp1 | lr 1e-4 | 47.6 | 39.6 | 54.5 | 48.7 | 58.2 | 45.3 |
| exp2 | lr 5e-5, tool_α 0.5 | 48.8 | 43.3 | 55.0 | 46.6 | 57.5 | 45.5 |
| exp3 | + name×4, calls_only | **50.6** | **45.7** | 54.5 | 47.6 | 56.8 | 44.2 |

Paired McNemar on HE+ vs base: exp1 −7.4 (p=0.023, real), exp2 −3.7 (p=0.24),
exp3 −1.3 (p=0.82). MBPP+ for exp3: −1.1 (p=0.61). GSM8K and IFEval are flat or up.

Two recipe details account for the recovery from −7.4 to −1.3:

1. **lr 5e-5, not 1e-4.** 24 episodes at 1e-4 is enough to damage code ability.
2. **No global loss renormalisation.** An earlier weighting scheme rescaled the
   whole loss by the tool-weight mean (`mean_weight≈1.02`), which halved the
   effective learning rate on every non-name token. Removing it restored the
   nominal 5e-5 everywhere.

### 2.2 Tool calling on the held-out repo

| | base | exp3 |
|---|---|---|
| emits a parseable call | 10/30 (33.3%) | **28/30 (93.3%)** |
| correct tool name | 3/30 (10.0%) | **11/30 (36.7%)**, p=0.039 |
| forced-choice top-1 | 12/30 (40.0%) | 12/30 (40.0%) |
| forced-choice mean rank | 2.43 | 2.10 |
| recovery subset (n=7) | 1/7 | 2/7 |

### 2.3 External benchmark: BFCL V4 single-turn

Full 3,641 cases, prompting mode, official checker.

| | base | exp3 | Δ |
|---|---|---|---|
| overall | 64.2% | 63.2% | **−1.0** |
| non-live | 74.1% | 73.2% | −0.9 |
| live | 58.1% | 57.0% | −1.1 |
| macro over 13 categories | 63.5% | 61.8% | −1.7 |

Paired over cases: 51 fixed, 89 broken, **McNemar p=0.0017**. This is a real,
small regression — not noise. The loss concentrates in `irrelevance` (−2.1),
`live_irrelevance` (−2.6), `simple_javascript` (−6.0) and `simple_java` (−4.0);
it is flat or positive where a call is clearly required (`multiple` 0.0,
`parallel_multiple` +2.5) and near-flat on `simple_python` (−1.0). Per-category
table and reading: `results/bfcl_full.md`.

The 456-case subsample used during development showed −1.7 at p=0.077; the full
run shows a smaller gap with much higher confidence. The subsample overstated the
effect and understated the certainty — a good argument for not quoting it.

### 2.4 Does the gain transfer?

Same 30 probes, three conditions (A and B are the controls for "it only learned
the format" and "it only memorized the cases"):

| condition | model | parse | name | forced-choice |
|---|---|---|---|---|
| native schema, held-out repo | base | 10/30 | 3/30 | 12/30 |
| native schema, held-out repo | exp3 | 28/30 | 11/30 | 12/30 |
| **A:** schema as plain system text | base | 14/30 | 3/30 | 10/30 |
| **A:** schema as plain system text | exp3 | 24/30 | 8/30 | 10/30 |
| **B:** native schema, **training** repo (`click`) | base | 7/26 | 2/26 | 8/26 |
| **B:** native schema, **training** repo (`click`) | exp3 | 22/26 | 8/26 | 11/26 |

- **A (format):** a different schema rendering costs exp3 four probes of emission
  and leaves forced-choice untouched. It does not collapse toward base. The
  external regression is not a formatting artifact.
- **B (memorization):** on a repo it *was* trained on, exp3 is slightly worse
  (84.6% parse, 30.8% name) than on the held-out repo (93.3%, 36.7%). If it had
  memorized the dataset's episodes, the training repo would be visibly better.
  It isn't. Conditional name accuracy is 36.4% vs 39.3% — the same.

### 2.5 Where the +26.7-point "tool name" gain comes from

| | base | exp3 |
|---|---|---|
| P(correct name \| a call was emitted) | 3/10 = 30% | 11/28 = 39% |
| P(correct name, forced choice, no emission) | 12/30 = 40% | 12/30 = 40% |

The gain is mostly emission. At base's 30% conditional accuracy, exp3's 28 calls
would yield ~8.4 correct names; exp3 actually gets 11. So ~5.4 of the 8-point gain
is "it called at all", and ~2.6 could be selection — on 10 vs 28 samples that
difference is not significant. The forced-choice metric, which never generates
anything and is therefore immune to formatting, is identical for base and tuned
under both schema renderings.

This is the central finding: **the fine-tune taught the model to act, not to
choose.**

---

## 3. The dataset: pros

1. **Real executions, not simulations.** 66 episodes, 2,311 published tool-call
   records, every call ran in a sandbox, and all 66 sessions end with passing
   tests. There is no synthetic replay to discount.
2. **Failure paths are preserved.** 221 calls were restored from failed attempts;
   malformed commands, rejected calls, failing tests and the recovery that follows
   are in the data. That is the part most public trajectory corpora drop, and it
   is why the corpus is worth studying at all.
3. **Production tool schemas.** The eight tools (`read`, `glob`, `grep`, `edit`,
   `write`, `bash`, `todo_write`, `todoread`) are the opencode tool set, with
   descriptions that state defaults, limits and failure modes ("whitespace must
   match exactly", "200 KB+ files are cut with an explicit marker"). The same
   vocabulary appears in Claude Code, Cursor and opencode, so an adapter trained
   here targets a real interface rather than an invented one.
4. **Directly trainable.** Chat-template round trip is clean: 0 mismatches across
   66 episodes. No format conversion, no lost tool calls.
5. **Documented token budget.** 1.82 M tokens total, 312 K supervised (17%);
   median episode 24.7 K tokens, prefix ~3.3 K. Only 6 of 66 fit in 12,288, and
   chunking at turn boundaries works (366 chunks at 8 K).
6. **A real generalization split.** Holding out `packaging` entirely gives a
   genuine unseen-repo test; the tool probes and the code benchmarks all use it.
7. **Cheap to train.** 23 steps, ~13 minutes on a 12 GB card, 71 MB adapter.
8. **No near-duplicate tickets**, so a held-out episode is not a near-copy of a
   training one.

## 4. The dataset: cons

These are the reasons the ceiling is low, and they are structural — no
hyperparameter fixes them.

1. **It is small.** 43 of 66 episodes are eligible for SFT; 24 go to train, from
   three repos. That is 117 K supervised tokens (312 K across the whole corpus) and
   23 optimizer steps. Enough to shift style and format; not enough to add a
   capability.
2. **Three of eight tools are untaught.** In the 43 eligible episodes: `glob`
   **0 calls** (2 in the full 66-episode corpus), `todoread` **1**, `write` **12**.
   You cannot learn a selection policy over tools with no positive examples, and
   you can see the hole: no model, base or tuned, ever predicts `glob`, and
   "find files" intent collapses into `read`/`grep`.
3. **No schema variety at all.** Exactly one distinct schema per tool across all
   43 episodes. The model cannot learn to *read* a schema, only to use these eight
   names. This is why BFCL's different tool names show no transfer: there was
   never anything to transfer.
4. **No "don't call" signal.** 1,140 assistant turns contain a call; **43** do not
   (26.5:1). Restraint is unlearnable, and the cost is visible externally: BFCL
   `live_irrelevance` fell 95% → 90% after tuning (`irrelevance` stayed at 65%). A
   model taught to always act is wrong when the right answer is silence.
5. **Half of all tool transitions repeat the previous tool** (727/1,454;
   `bash→bash` 387, `read→read` 229). "Predict the next tool" in this corpus is
   mostly "do the same thing again", which the base model already does at 40%.
   That is the mechanical reason the 40% decision accuracy is a ceiling.
6. **Arguments are narrow.** The common path is a few fields: `bash` is 86%
   `command`+`description`, `read` uses `limit`/`offset` in under half of calls,
   `grep` concentrates on `pattern`/`path`/`output_mode`/`context`. Never used at
   all: `edit.replace_all`, `grep.multiline`, `grep.file_type`, `grep.offset`, every
   `glob` parameter; `bash.background` appears **1/599**. An adapter trained here
   will not handle the unused surface.
7. **Dialect drift inside the corpus.** 7 of 1,497 calls carry arguments outside
   the published schema (`grep -n` ×3, `grep -i` ×1, `read.start_line/end_line`
   ×2, a malformed `todo_write` with `item`/`title` ×1). They cluster in
   `tenacity`: 3/129 train calls and 2/12 val calls, versus 2/369 in the
   `packaging` test split. Training on them teaches calls the current schema
   rejects.
8. **The loop is incomplete for background work.** `bash background=true` returns
   a task id and no tool in the set can read that task's output. It is used once
   and cannot be verified.
9. **Recovery is the advertised feature and the thinnest signal.** The held-out
   repo yields 7 recovery probes. 2/7 vs 1/7 is not evidence. The corpus's main
   differentiator is, at this size, unmeasurable.
10. **Python only**, single language, one ticket style, two dominant teacher
    models (33 and 32 of 66 episodes).

---

## 5. The fine-tune: pros

1. **It fixes the failure mode it was aimed at.** Parseable-call rate on a
   held-out repo: 33% → 93%. This is the difference between an agent that acts and
   one that describes acting.
2. **That behavior transfers.** 85% parse on a second repo, 80% under a different
   schema rendering. It is not tied to one repo or one prompt layout.
3. **Code ability survives.** HE+ −1.3 (p=0.82), MBPP+ −1.1 (p=0.61), GSM8K and
   IFEval flat. Compare exp1's −7.4 HE+ (p=0.023) on the same data.
4. **Held-out NLL improves** on `packaging`: overall 0.916 → 0.825, call tokens
   0.808 → 0.711, prose 1.488 → 1.434.
5. **It is cheap.** 13 minutes, 12 GB, 71 MB adapter, no data cleaning needed.
6. **The recipe is now known.** `lr 5e-5`, `--calls_only`, frequency-based tool
   weighting, and *no* global loss rescale. Each of those was necessary; the
   ablations are in `results/`.

## 6. The fine-tune: cons

1. **Selection did not improve.** Forced-choice 40% before and after; conditional
   accuracy 30% → 39% on 10 vs 28 samples. The "+27 points of tool-name accuracy"
   headline is emission, not judgment. Any report that quotes it without the
   decomposition is misleading.
2. **External tool calling is slightly but significantly worse.** BFCL full run:
   64.2% → 63.2%, 51 fixed / 89 broken, **p=0.0017**. The losses are exactly where
   the mechanism predicts: `live_irrelevance` (restraint), `simple_javascript` and
   `simple_java` (unseen tool names).
3. **The extra knobs did not beat the simple run on name accuracy.** exp3 36.7%
   vs exp1 40.0%. `name_weight 4` and `calls_only` bought code retention, not
   selection.
4. **It is fragile to the learning rate.** 1e-4 costs 7.4 HE+ points on 24
   episodes. There is no margin to "train a bit harder".
5. **It is name-bound, almost certainly.** Untested, but given (a) one schema set
   in the data and (b) no schema-reading signal, an agent that renames the tools
   should not be assumed to benefit. The rename experiment is the one cheap test
   that would settle this.
6. **The evaluation is small.** 30 probes, 4–6 per tool. Per-tool differences of
   one or two probes are noise; only the aggregate parse/name moves are stable.

---

## 7. Verdict

**Use it when:** you ship a coding agent with these eight tool names (or the same
names with cosmetic differences), your failure mode is narration instead of
action, and you do not depend on `glob`, background bash, `replace_all`, or the
unused grep parameters. Then this is a 13-minute, 71 MB adapter that raises
parseable-call rate from ~1 in 3 to ~14 in 15 and leaves code benchmarks inside
noise, at the cost of ~1 point of external tool-calling accuracy (BFCL 64.2% →
63.2%, p=0.0017) — a trade worth taking only if narration is your failure mode.

**Do not use it when:** you need better tool *choice*, a different tool vocabulary,
multi-tool/parallel calls, restraint when no call is warranted, or demonstrated
recovery from errors. None of those are in the data, and the measurements say so.

**Cheaper substitute for the format half:** constrained/grammar decoding plus a
retry on parse failure gets ~100% valid calls for free. Keep the fine-tune only
for the act-vs-narrate prior, which decoding cannot give you.

**If selection is the goal,** the data needs two things it does not have: schema
variety (so the model learns to read tools, not memorize eight names) and no-call
examples (so it learns restraint). Within this corpus the only lever is
oversampling the 43 prose turns and the confusable decision turns
(`todo_write→bash` 5/6, `grep→read` 3/6); that can nudge an in-vocabulary metric,
not create the capability.

---

## 8. Limitations

- One model, one dataset, one seed, one held-out repo. No error bars on anything
  except the paired McNemar tests quoted.
- BFCL is prompting-mode single-turn only; multi-turn/agentic/memory categories
  need an execution loop and were excluded.
- Tool quality is measured as next-action imitation. A model can score well here
  and still fail to complete a task.
- The 30-probe set is stratified over five tools, so it deliberately over-weights
  rare tools (`todo_write`, `grep`) relative to their natural frequency. The
  aggregate is a diagnostic, not a production estimate.
- `exp3`'s held-out NLL is computed over the `calls_only` token set and is not
  comparable to `exp1`/`exp2`; the comparable comparison is base vs tuned within
  the same run.

## Appendix: files

| file | contents |
|---|---|
| `results/eval_exp3.md` / `.json` | full base-vs-exp3 eval report (code, retention, tool) |
| `results/tool_compare.md` / `.json` | four-model tool + BFCL comparison on the 30-probe set |
| `results/bfcl_full.md` | full 3,641-case BFCL, per category |
| `results/bfcl_full_generated.md` / `.json` | the raw eval_suite report + summary for that run |
| `results/probeA.json`, `results/probeB.json` | format-shift and training-repo controls |
| `results/train_results_exp3.json` | NLL before/after, per repo and per token class |
| `results/train_log_exp3.jsonl` | per-step loss |
| `results/split.json` | episode ids per split |
| `tool_analysis.json` | coverage / drift / transition counts behind §4 |
| `eda_report.json` | token and loss budget behind §3.5 |

`eval_exp3.md` and `tool_compare.md` were generated before the full BFCL run, so
their BFCL rows are the 456-case subsample; `bfcl_full.md` supersedes both.
