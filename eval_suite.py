#!/usr/bin/env python3
"""Run the megabit eval suite for one or more models and write one report.

What it runs
  code       EvalPlus HumanEval(base+plus) and MBPP(base+plus)
  retention  lm-eval gsm8k and ifeval
  tool       teacher-forced next-action accuracy on held-out episodes:
             parse rate, tool-name match, exact-call match, recovery subset
  bfcl       Berkeley Function Calling Leaderboard V4, single-turn categories
             (non-live + live), scored by the official CLI and checker

Adapters are merged automatically into <out>/<label>/merged, so the same path
works for EvalPlus, lm-eval, the tool check and BFCL.

Examples
  python eval_suite.py --model tuned=runs/exp1/merged --out runs/exp1/eval
  python eval_suite.py \
      --model base=Qwen/Qwen2.5-1.5B-Instruct \
      --model tuned=runs/exp1/merged \
      --out runs/exp1/eval
  python eval_suite.py --model tuned=runs/exp1/best --tasks tool
  python eval_suite.py --model tuned=runs/exp1/merged --tasks bfcl --bfcl_per_category 20
  python eval_suite.py --model tuned=runs/exp1/merged --tasks code --dry_run

BFCL needs its own environment (once):
  uv venv .venv-bfcl && uv pip install --python .venv-bfcl/bin/python bfcl-eval soundfile

Notes
  * The tool check is imitation, not execution. It tells you whether the model
    issues the right next call, not whether it fixes the repo. For task success,
    run the held-out episodes through an agent harness and the seeded tests.
  * EvalPlus/lm-eval results already include +/strict variants; no extra flags.
  * Pass --force to delete <out>/<label> and rerun from scratch.
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TASKS = ("code", "retention", "tool", "bfcl")


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "model"


def parse_model_arg(value):
    if "=" in value:
        label, path = value.split("=", 1)
        return label.strip() or Path(path).name, path
    return Path(value).name, value


def run_cmd(cmd, log_path, dry_run=False, env=None):
    cmd = [str(x) for x in cmd]
    print("$", " ".join(cmd))
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        rc = proc.wait()
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)


def _torch_dtype(dtype):
    import torch

    return getattr(torch, dtype)


def merge_adapter(path, out_dir, base_model, dtype, attn, force=False, dry_run=False):
    """Return a full-model path. Merge a PEFT adapter if needed."""
    src = Path(path)
    cfg = src / "adapter_config.json"
    if not cfg.exists():
        return str(src)

    target = out_dir / "merged"
    if (target / "config.json").exists() and not force:
        return str(target)
    if target.exists():
        shutil.rmtree(target)

    config = json.loads(cfg.read_text())
    base = base_model or config.get("base_model_name_or_path")
    if not base:
        raise SystemExit(f"{src} is an adapter but no base_model_name_or_path was found; pass --base_model")
    if dry_run:
        print(f"[dry-run] merge {src} -> {target} (base={base})")
        return str(target)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"merging {src} into {target} (base={base})")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base, dtype=_torch_dtype(dtype), attn_implementation=attn
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=_torch_dtype(dtype), attn_implementation=attn
        )
    model = PeftModel.from_pretrained(model, str(src)).merge_and_unload()
    model.save_pretrained(target)
    tok_path = src if (src / "tokenizer_config.json").exists() else base
    AutoTokenizer.from_pretrained(tok_path).save_pretrained(target)
    del model
    torch.cuda.empty_cache()
    return str(target)


def evalplus_cmd(model, dataset, root, args):
    return [
        sys.executable, "-m", "evalplus.evaluate",
        "--model", model,
        "--dataset", dataset,
        "--backend", "hf",
        "--greedy",
        "--attn_implementation", args.attn,
        "--dtype", args.dtype,
        "--root", str(root),
    ]


def lm_eval_cmd(model, output_path, args):
    cmd = [
        sys.executable, "-m", "lm_eval", "run",
        "--model", "hf",
        "--model_args", f"pretrained={model},dtype={args.dtype},attn_implementation={args.attn}",
        "--tasks", *[t.strip() for t in args.retention_tasks.split(",") if t.strip()],
        "--apply_chat_template",
        "--batch_size", str(args.batch_size),
        "--device", args.device,
        "--gen_kwargs", "temperature=0",
        "--seed", str(args.seed),
        "--output_path", str(output_path),
    ]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.log_samples:
        cmd += ["--log_samples"]
    return cmd


# --------------------------------------------------------------------------- bfcl
BFCL_CATEGORIES = (
    "simple_python", "simple_java", "simple_javascript", "multiple",
    "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel",
    "live_parallel_multiple", "live_irrelevance", "live_relevance",
)


def bfcl_ids(py, categories, per_category):
    """First N case ids per category, picked by bfcl's own loader so ids always match."""
    code = (
        "import json,sys;from bfcl_eval.utils import load_dataset_entry as L;"
        "c=sys.argv[1].split(',');n=int(sys.argv[2]);"
        "print(json.dumps({k:[e['id'] for e in L(k)][:n or None] for k in c}))"
    )
    out = subprocess.run([py, "-c", code, ",".join(categories), str(per_category)],
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"bfcl id selection failed: {out.stderr.strip()[-500:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def bfcl_run(model, args, model_dir):
    """Generate and score BFCL with the official CLI and checker.

    Prompting mode: tool schemas go into the system prompt. bfcl_local.py adapts
    the model's native <tool_call> JSON to the AST-call form the checker parses.
    """
    py = args.bfcl_python or str(Path(args.root) / ".venv-bfcl" / "bin" / "python")
    if not Path(py).exists():
        raise SystemExit(
            f"bfcl not found at {py}; install once with:\n"
            "  uv venv .venv-bfcl && uv pip install --python .venv-bfcl/bin/python "
            "bfcl-eval soundfile"
        )
    root = model_dir / "bfcl"
    if args.dry_run:
        print(f"[dry-run] bfcl: serve {model}, categories={args.bfcl_categories}")
        return
    # the server is a separate process; release any in-process cache so it fits
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    root.mkdir(parents=True, exist_ok=True)
    cats = [c.strip() for c in args.bfcl_categories.split(",") if c.strip()]
    (root / "test_case_ids_to_generate.json").write_text(
        json.dumps(bfcl_ids(py, cats, args.bfcl_per_category)))
    key = sanitize(model_dir.name)
    # keep an HF id as-is; only local paths can be resolved
    model_path = str(Path(model).resolve()) if Path(model).exists() else str(model)
    env = dict(
        os.environ,
        BFCL_PROJECT_ROOT=str(root.resolve()),
        BFCL_MODEL_KEY=key,
        BFCL_MODEL_PATH=model_path,
        REMOTE_OPENAI_BASE_URL=f"http://127.0.0.1:{args.bfcl_port}/v1",
        LOCAL_SERVER_ENDPOINT="127.0.0.1",
        LOCAL_SERVER_PORT=str(args.bfcl_port),
    )
    log = (root / "server.log").open("w")
    server = subprocess.Popen(
        [sys.executable, str(Path(args.root) / "bfcl_server.py"),
         "--model", str(model), "--port", str(args.bfcl_port)],
        stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.bfcl_port}/v1/models", timeout=2)
                break
            except Exception:
                if server.poll() is not None:
                    raise RuntimeError(f"bfcl_server exited; see {root / 'server.log'}")
                time.sleep(2)
        else:
            raise RuntimeError("bfcl_server did not come up within 6 min")
        helper = [py, str(Path(args.root) / "bfcl_local.py")]
        run_cmd(helper + ["generate", "--model", key, "--skip-server-setup",
                          "--num-threads", str(args.bfcl_threads), "--run-ids"],
                root / "generate.log", env=env)
        run_cmd(helper + ["evaluate", "--model", key, "--partial-eval"],
                root / "evaluate.log", env=env)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()


# --------------------------------------------------------------------------- tool eval
ERR = re.compile(
    r"(?i)\b(traceback|exception|error|failed|failure|not found|no such file|"
    r"permission denied|command not found|exit code [1-9]|invalid)\b"
)


def _looks_like_error(text):
    return bool(ERR.search((text or "")[:1200]))


def _norm_call(call):
    fn = call.get("function") if isinstance(call.get("function"), dict) else None
    name = fn.get("name") if fn else call.get("name")
    args = fn.get("arguments") if fn else call.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return {"name": name, "arguments": args}


def _norm_calls(calls):
    return [_norm_call(c) for c in calls]


def _call_key(call):
    return json.dumps(_norm_call(call), sort_keys=True, ensure_ascii=False, default=str)


def _parse_tool_calls(text):
    calls = []
    for blob in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text or "", re.S):
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        if isinstance(obj, list):
            calls.extend(x for x in obj if isinstance(x, dict))
        elif isinstance(obj, dict):
            calls.append(obj)
    return calls


def _prompt_tools_text(tools):
    """Schema as plain system text, in a different rendering than Qwen's native block.

    Used to test whether the learned call policy depends on the exact wrapper text
    it was trained with (native `tools=`) rather than on the decision itself.
    """
    lines = ["You are a helpful assistant.", "", "# Tools", "",
             "You may call one or more functions to assist with the user query.", "",
             "Available functions:"]
    for t in tools:
        f = t["function"]
        lines.append(json.dumps({
            "name": f["name"],
            "description": f.get("description", ""),
            "parameters": f.get("parameters", {}),
        }))
    lines += ["", "For each function call, return a json object with function name "
              "and arguments within <tool_call></tool_call> XML tags:",
              "<tool_call>", '{"name": <function-name>, "arguments": <args-json-object>}',
              "</tool_call>"]
    return "\n".join(lines)


def _load_for_tool_eval(path, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = Path(path)
    cfg = src / "adapter_config.json"
    is_adapter = cfg.exists()
    base = path
    if is_adapter:
        base = args.base_model or json.loads(cfg.read_text()).get("base_model_name_or_path")
        if not base:
            raise SystemExit(f"{src} is an adapter but no base_model_name_or_path was found; pass --base_model")
    tok_path = path if (src / "tokenizer_config.json").exists() else base
    tok = AutoTokenizer.from_pretrained(tok_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base, dtype=_torch_dtype(args.dtype), attn_implementation=args.attn
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=_torch_dtype(args.dtype), attn_implementation=args.attn
        )
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    model.to(args.device).eval()
    return model, tok


def tool_eval(path, args, out_path):
    import torch
    import train  # local dataset loader

    repos = {r.strip() for r in args.tool_repos.split(",") if r.strip()}
    eps = [e for e in train.load_episodes(args.root) if e["repo"] in repos]
    if not eps:
        return {"error": f"no eligible episodes for repos={sorted(repos)}"}
    rng = random.Random(args.seed)
    rng.shuffle(eps)
    eps = eps[: args.n_tool_episodes]

    model, tok = _load_for_tool_eval(path, args)
    tok.padding_side = "left"
    chats = [(e, train.to_chat(e["sample"]["messages"], merge=True)) for e in eps]
    selected = []
    if args.probes_per_tool:
        # stratify by target tool: first-actions sampling otherwise yields mostly `read`
        pool = collections.defaultdict(list)
        for e, chat in chats:
            for idx, m in enumerate(chat):
                if m["role"] == "assistant" and m.get("tool_calls"):
                    pool[m["tool_calls"][0]["function"]["name"]].append((e, chat, idx))
        for name in sorted(pool):
            items = pool[name][:]
            rng.shuffle(items)
            selected += items[: args.probes_per_tool]
        selected.sort(key=lambda x: (x[0]["tid"], x[2]))
        print(f"tool probes: up to {args.probes_per_tool} per tool across {len(pool)} tools: {sorted(pool)}")
    else:
        for e, chat in chats:
            targets = [
                i for i, m in enumerate(chat)
                if m["role"] == "assistant" and m.get("tool_calls")
            ]
            recovery = [
                i for i in targets
                if i > 0 and chat[i - 1]["role"] == "tool"
                and _looks_like_error(chat[i - 1].get("content"))
            ][: args.n_recovery]
            selected += [(e, chat, i) for i in sorted(set(targets[: args.n_actions] + recovery))]

    probes = []
    for e, chat, idx in selected:
        is_recovery = idx > 0 and chat[idx - 1]["role"] == "tool" \
            and _looks_like_error(chat[idx - 1].get("content"))
        tools = e["sample"]["tools"]
        if args.tool_format == "prompt":
            body = [{"role": "system", "content": _prompt_tools_text(tools)}] + [
                m for m in chat[:idx] if m["role"] != "system"
            ]
            prompt = tok.apply_chat_template(body, tokenize=False, add_generation_prompt=True)
        else:
            prompt = tok.apply_chat_template(
                chat[:idx], tools=tools,
                tokenize=False, add_generation_prompt=True,
            )
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
        n_prompt = ids["input_ids"].shape[1]
        if n_prompt > args.max_prompt_tokens:
            continue
        ids = {k: v.to(args.device) for k, v in ids.items()}
        # forced-choice tool selection: score every schema name by its full-token
        # log-prob right after the call opens, so multi-token names stay distinct
        avail = [t["function"]["name"] for t in e["sample"]["tools"]]
        pre = tok(prompt + '<tool_call>\n{"name": "', add_special_tokens=False)["input_ids"]
        scores = {}
        with torch.inference_mode():
            for n in avail:
                nid = tok.encode(n, add_special_tokens=False)
                row = torch.tensor([pre + nid], device=args.device)
                # keep k+1 positions: row j predicts name token j
                logits = model(input_ids=row, logits_to_keep=len(nid) + 1).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1)
                scores[n] = float(sum(lp[j, t] for j, t in enumerate(nid)))
        choice_pred = max(scores, key=scores.get)
        order = sorted(scores, key=scores.get, reverse=True)
        target = _norm_calls(chat[idx]["tool_calls"])
        target_names = [c.get("name") for c in target]
        with torch.inference_mode():
            generated = model.generate(
                **ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        gen_ids = generated[0, n_prompt:]
        text = tok.decode(gen_ids, skip_special_tokens=False)
        text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        pred = _norm_calls(_parse_tool_calls(text))
        pred_names = [c.get("name") for c in pred]
        probe = {
            "id": f"{e['tid']}:{idx}",
            "repo": e["repo"],
            "recovery": is_recovery,
            "prompt_tokens": n_prompt,
            "gen_tokens": int(gen_ids.numel()),
            "pred_names": pred_names,
            "target_names": target_names,
            "gen_text": text[:2000],
            "choice_pred": choice_pred,
            "choice_top1": bool(target_names and choice_pred == target_names[0]),
            "choice_rank": (order.index(target_names[0]) + 1
                            if target_names and target_names[0] in order else None),
            "parsed": bool(pred),
            "name_match": bool(pred and pred_names[0] == target_names[0]),
            "any_name_match": bool(set(pred_names) & set(target_names)),
            "exact": [_call_key(c) for c in pred] == [_call_key(c) for c in target],
        }
        probes.append(probe)
        print(
            f"  tool {probe['id']:<32} parse={int(probe['parsed'])} "
            f"name={int(probe['name_match'])} choice={int(probe['choice_top1'])} "
            f"exact={int(probe['exact'])}"
        )
    del model
    torch.cuda.empty_cache()

    def rate(items, key):
        n = len(items)
        k = sum(1 for x in items if x.get(key))
        return {"n": n, "k": k, "rate": (k / n if n else None)}

    rec = [p for p in probes if p["recovery"]]
    by_repo = {}
    for repo in sorted({p["repo"] for p in probes}):
        items = [p for p in probes if p["repo"] == repo]
        by_repo[repo] = {
            "n": len(items),
            "parse": rate(items, "parsed"),
            "name_match": rate(items, "name_match"),
            "exact": rate(items, "exact"),
        }
    by_tool = collections.defaultdict(lambda: {"n": 0, "name": 0, "choice": 0, "exact": 0})
    for p in probes:
        if not p["target_names"]:
            continue
        b = by_tool[p["target_names"][0]]
        b["n"] += 1
        b["name"] += int(p["name_match"])
        b["choice"] += int(p.get("choice_top1") or False)
        b["exact"] += int(p["exact"])
    for b in by_tool.values():
        b["name_rate"] = b["name"] / max(1, b["n"])
        b["choice_rate"] = b["choice"] / max(1, b["n"])
        b["exact_rate"] = b["exact"] / max(1, b["n"])
    # macro average: frequent tools like `read` otherwise swamp the aggregate
    macro = {
        k: (sum(b[k] for b in by_tool.values()) / len(by_tool) if by_tool else None)
        for k in ("name_rate", "choice_rate", "exact_rate")
    }
    ranks = [p["choice_rank"] for p in probes if p.get("choice_rank")]

    result = {
        "repos": sorted(repos),
        "format": args.tool_format,
        "episodes": [e["tid"] for e in eps],
        "n_probes": len(probes),
        "parse": rate(probes, "parsed"),
        "name_match": rate(probes, "name_match"),
        "any_name_match": rate(probes, "any_name_match"),
        "exact": rate(probes, "exact"),
        "choice": {
            "top1": rate(probes, "choice_top1"),
            "mean_rank": (sum(ranks) / len(ranks) if ranks else None),
            "macro": macro.get("choice_rate"),
        },
        "recovery": {
            "parse": rate(rec, "parsed"),
            "name_match": rate(rec, "name_match"),
            "exact": rate(rec, "exact"),
        },
        "by_repo": by_repo,
        "by_tool": dict(by_tool),
        "macro": macro,
        "avg_prompt_tokens": sum(p["prompt_tokens"] for p in probes) / max(1, len(probes)),
        "avg_gen_tokens": sum(p["gen_tokens"] for p in probes) / max(1, len(probes)),
        "probes": probes,
    }
    out_path.write_text(json.dumps(result, indent=2))
    return result


# --------------------------------------------------------------------------- read results
def read_evalplus(model_dir):
    out = {}
    for dataset in ("humaneval", "mbpp"):
        files = glob.glob(str(model_dir / "evalplus" / dataset / "*_eval_results.json"))
        if not files:
            continue
        path = max(files, key=os.path.getmtime)
        data = json.loads(Path(path).read_text()).get("eval", {})
        tasks = {}
        for tid, samples in data.items():
            tasks[tid] = {
                "base": any(s.get("base_status") == "pass" for s in samples),
                "plus": any(s.get("plus_status") == "pass" for s in samples),
            }
        total = len(tasks)
        out[dataset] = {
            "total": total,
            "base_pass": sum(t["base"] for t in tasks.values()),
            "plus_pass": sum(t["plus"] for t in tasks.values()),
            "base_pass@1": sum(t["base"] for t in tasks.values()) / total if total else None,
            "plus_pass@1": sum(t["plus"] for t in tasks.values()) / total if total else None,
            "tasks": tasks,
            "file": path,
        }
    return out


def read_lm_eval(model_dir):
    files = glob.glob(str(model_dir / "lm_eval" / "**" / "results_*.json"), recursive=True)
    if not files:
        return {}
    path = max(files, key=os.path.getmtime)
    raw = json.loads(Path(path).read_text()).get("results", {})
    gsm = raw.get("gsm8k", {})
    ife = raw.get("ifeval", {})
    metrics = {
        "gsm8k_strict": gsm.get("exact_match,strict-match"),
        "gsm8k_flexible": gsm.get("exact_match,flexible-extract"),
        "ifeval_prompt_strict": ife.get("prompt_level_strict_acc,none"),
        "ifeval_prompt_loose": ife.get("prompt_level_loose_acc,none"),
        "ifeval_inst_strict": ife.get("inst_level_strict_acc,none"),
        "ifeval_inst_loose": ife.get("inst_level_loose_acc,none"),
    }
    return {"metrics": metrics, "raw": raw, "file": path}


def read_tool_eval(model_dir):
    path = model_dir / "tool_eval.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def read_bfcl(model_dir):
    files = glob.glob(str(model_dir / "bfcl" / "score" / "*" / "*" / "BFCL_v4_*_score.json"))
    if not files:
        return {}
    cats = {}
    for path in files:
        # the first line is the category aggregate; later lines are per-case details
        head = next((x for x in Path(path).read_text().splitlines() if x.strip()), "{}")
        d = json.loads(head)
        cats[Path(path).name[len("BFCL_v4_"):-len("_score.json")]] = {
            "accuracy": d.get("accuracy"),
            "correct": d.get("correct_count") or 0,
            "total": d.get("total_count") or 0,
        }

    def agg(names):
        k = sum(cats[n]["correct"] for n in names)
        t = sum(cats[n]["total"] for n in names)
        return {"correct": k, "total": t, "rate": (k / t if t else None)}

    non_live = [n for n in cats if not n.startswith("live_")]
    live = [n for n in cats if n.startswith("live_")]
    scores = [c["accuracy"] for c in cats.values() if c["accuracy"] is not None]
    return {
        "categories": cats,
        "overall": agg(list(cats)),
        "non_live": agg(non_live),
        "live": agg(live),
        # macro over categories so a big category cannot swamp the rest
        "macro": (sum(scores) / len(cats) if scores else None),
    }


# --------------------------------------------------------------------------- report
def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def frac(k, n):
    return "n/a" if not n else f"{k}/{n}"


def mcnemar(down, up):
    n = down + up
    if n == 0:
        return 1.0
    k = min(down, up)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report_md(records):
    lines = ["# Eval report", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines += ["## Summary", ""]
    header = (
        "| model | HumanEval | HE+ | MBPP | MBPP+ | GSM8K | IFEval | BFCL | "
        "tool parse | tool name | tool choice | recovery name |"
    )
    lines += [header, "|---|" + "---|" * 11]
    for r in records:
        ep = r.get("evalplus", {})
        lm = r.get("lm_eval", {}).get("metrics", {})
        te = r.get("tool_eval", {})
        he, mb = ep.get("humaneval", {}), ep.get("mbpp", {})

        def te_rate(key):
            x = te.get(key, {})
            return pct(x.get("rate"))

        rec = te.get("recovery", {}).get("name_match", {})
        lines.append(
            f"| {r['label']} | {pct(he.get('base_pass@1'))} | {pct(he.get('plus_pass@1'))} | "
            f"{pct(mb.get('base_pass@1'))} | {pct(mb.get('plus_pass@1'))} | "
            f"{pct(lm.get('gsm8k_flexible'))} | {pct(lm.get('ifeval_prompt_loose'))} | "
            f"{pct(r.get('bfcl', {}).get('overall', {}).get('rate'))} | "
            f"{te_rate('parse')} | {te_rate('name_match')} | "
            f"{pct(te.get('choice', {}).get('top1', {}).get('rate'))} | "
            f"{pct(rec.get('rate'))} |"
        )
    lines += ["", "## Details", ""]
    for r in records:
        ep = r.get("evalplus", {})
        lm = r.get("lm_eval", {})
        te = r.get("tool_eval", {})
        lines.append(f"### {r['label']}")
        lines.append(f"- path: `{r['path']}`")
        if r.get("merged_path") and r["merged_path"] != r["path"]:
            lines.append(f"- merged: `{r['merged_path']}`")
        for ds in ("humaneval", "mbpp"):
            if ds in ep:
                x = ep[ds]
                lines.append(
                    f"- {ds}: base {frac(x['base_pass'], x['total'])} ({pct(x['base_pass@1'])}), "
                    f"plus {frac(x['plus_pass'], x['total'])} ({pct(x['plus_pass@1'])})"
                )
        if lm.get("metrics"):
            m = lm["metrics"]
            lines.append(
                f"- gsm8k: flexible {pct(m.get('gsm8k_flexible'))}, "
                f"strict {pct(m.get('gsm8k_strict'))}"
            )
            lines.append(
                f"- ifeval: prompt loose {pct(m.get('ifeval_prompt_loose'))}, "
                f"prompt strict {pct(m.get('ifeval_prompt_strict'))}"
            )
        bf = r.get("bfcl", {})
        if bf.get("overall"):
            ov = bf["overall"]
            lines.append(
                f"- BFCL V4 single-turn: {frac(ov['correct'], ov['total'])} ({pct(ov['rate'])}); "
                f"non-live {pct(bf['non_live']['rate'])}, live {pct(bf['live']['rate'])}, "
                f"macro over {len(bf['categories'])} categories {pct(bf['macro'])}"
            )
            per = ", ".join(
                f"{c} {pct(x['accuracy'])}" for c, x in sorted(bf["categories"].items())
            )
            lines.append(f"  - per category: {per}")
        if te and not te.get("error"):
            lines.append(
                f"- tool eval: {te['n_probes']} probes on {', '.join(te['repos'])}; "
                f"parse {pct(te['parse']['rate'])}, "
                f"name {pct(te['name_match']['rate'])}, "
                f"choice {pct(te.get('choice', {}).get('top1', {}).get('rate'))}"
            )
            ch = te.get("choice", {})
            if ch.get("top1", {}).get("n"):
                per = " ".join(
                    f"{t} {b.get('choice', 0)}/{b['n']}"
                    for t, b in sorted(te.get("by_tool", {}).items())
                )
                rank = ch.get("mean_rank")
                rank_txt = "n/a" if rank is None else f"{rank:.2f}"
                lines.append(
                    f"- forced-choice tool name (one batched forward per probe, "
                    f"full-name log-prob): "
                    f"top-1 {pct(ch['top1']['rate'])}, macro {pct(ch.get('macro'))}, "
                    f"mean rank {rank_txt}; per tool: {per}"
                )
            for repo, x in te.get("by_repo", {}).items():
                lines.append(
                    f"- tool eval {repo}: {x['n']} probes; parse {pct(x['parse']['rate'])}, "
                    f"name {pct(x['name_match']['rate'])}, exact {pct(x['exact']['rate'])}"
                )
            macro = te.get("macro", {})
            lines.append(
                f"- macro over tools (equal weight per tool): "
                f"name {pct(macro.get('name_rate'))}, choice {pct(macro.get('choice_rate'))}, "
                f"exact {pct(macro.get('exact_rate'))}"
            )
            rec = te.get("recovery", {})
            lines.append(
                f"- recovery subset: {rec.get('name_match', {}).get('n', 0)} probes; "
                f"parse {pct(rec.get('parse', {}).get('rate'))}, "
                f"name {pct(rec.get('name_match', {}).get('rate'))}, "
                f"exact {pct(rec.get('exact', {}).get('rate'))}"
            )
        elif te.get("error"):
            lines.append(f"- tool eval: skipped ({te['error']})")
        if r.get("errors"):
            lines.append(f"- errors: {'; '.join(r['errors'])}")
        lines.append("")

    if len(records) > 1:
        lines += ["## Comparisons (first model = baseline)", ""]
        base = records[0]
        for r in records[1:]:
            lines.append(f"### {r['label']} vs {base['label']}")
            for ds in ("humaneval", "mbpp"):
                a = base.get("evalplus", {}).get(ds)
                b = r.get("evalplus", {}).get(ds)
                if not a or not b:
                    continue
                for split in ("base", "plus"):
                    keys = set(a["tasks"]) & set(b["tasks"])
                    down = sum(1 for k in keys if a["tasks"][k][split] and not b["tasks"][k][split])
                    up = sum(1 for k in keys if not a["tasks"][k][split] and b["tasks"][k][split])
                    lines.append(
                        f"- {ds} {split}: down {down}, up {up}, "
                        f"McNemar p={mcnemar(down, up):.3f}"
                    )
            ta = base.get("tool_eval", {}).get("probes", [])
            tb = r.get("tool_eval", {}).get("probes", [])
            if ta and tb:
                amap = {p["id"]: p for p in ta}
                bmap = {p["id"]: p for p in tb}
                keys = set(amap) & set(bmap)
                down = sum(1 for k in keys if amap[k]["name_match"] and not bmap[k]["name_match"])
                up = sum(1 for k in keys if not amap[k]["name_match"] and bmap[k]["name_match"])
                lines.append(
                    f"- tool name: down {down}, up {up}, "
                    f"McNemar p={mcnemar(down, up):.3f} (n={len(keys)})"
                )
            lines.append("")

    lines += [
        "## Notes",
        "",
        "- The tool check is teacher-forced next-action imitation, not execution. "
        "Use an agent harness plus the seeded tests for task success.",
        "- BFCL runs in prompting mode (schemas in the system prompt) and is scored by "
        "the official checker; only the model's `<tool_call>` JSON is normalized to the "
        "AST-call form the checker parses.",
        "- HumanEval/MBPP pass@1 is greedy, one sample. With 164 HumanEval tasks the "
        "noise floor is around 4 points; treat small deltas as directional.",
        "- Suggested gate: tool success up, HumanEval+/MBPP+ non-inferior, gsm8k/ifeval non-inferior.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=PATH",
                    help="repeatable; label=path or just path")
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--root", default=".")
    ap.add_argument("--base_model", default=None, help="base model for adapter merging")
    ap.add_argument("--tasks", default="code,retention,tool",
                    help="comma list from: code,retention,tool,bfcl")
    ap.add_argument("--retention_tasks", default="gsm8k,ifeval")
    ap.add_argument("--tool_repos", default="packaging")
    ap.add_argument("--tool_format", default="native", choices=("native", "prompt"),
                    help="native: schemas via apply_chat_template(tools=); "
                         "prompt: schemas as plain system text")
    ap.add_argument("--n_tool_episodes", type=int, default=10)
    ap.add_argument("--n_actions", type=int, default=2)
    ap.add_argument("--n_recovery", type=int, default=2)
    ap.add_argument("--probes_per_tool", type=int, default=0,
                    help="if >0, sample up to this many probes per target tool instead of first-actions")
    ap.add_argument("--bfcl_categories", default=",".join(BFCL_CATEGORIES),
                    help="BFCL single-turn categories to run")
    ap.add_argument("--bfcl_per_category", type=int, default=40,
                    help="cases per BFCL category (0 = the full dataset)")
    ap.add_argument("--bfcl_python", default=None,
                    help="python with bfcl installed (default: <root>/.venv-bfcl/bin/python)")
    ap.add_argument("--bfcl_port", type=int, default=8199)
    ap.add_argument("--bfcl_threads", type=int, default=4)
    ap.add_argument("--max_prompt_tokens", type=int, default=30000)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", default=None, help="lm-eval --limit (int or fraction)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_samples", action="store_true")
    ap.add_argument("--no_merge", action="store_true", help="do not merge PEFT adapters")
    ap.add_argument("--force", action="store_true", help="delete <out>/<label> and rerun")
    ap.add_argument("--fail_fast", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="skip a task whose result files already exist")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    bad = tasks - set(TASKS)
    if not tasks:
        raise SystemExit(f"--tasks is empty; choose from {TASKS}")
    if bad:
        raise SystemExit(f"unknown tasks: {sorted(bad)}; choose from {TASKS}")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    records = []

    for raw in args.model:
        label, path = parse_model_arg(raw)
        model_dir = out_root / sanitize(label)
        if args.force and model_dir.exists() and not args.dry_run:
            print(f"removing {model_dir}")
            shutil.rmtree(model_dir)
        if not args.force and not args.dry_run and model_dir.exists() and any(model_dir.iterdir()):
            print(f"note: reusing existing results in {model_dir}; pass --force to rerun")
        model_dir.mkdir(parents=True, exist_ok=True)
        rec = {"label": label, "path": path, "errors": []}
        records.append(rec)

        is_adapter = (Path(path) / "adapter_config.json").exists()
        if is_adapter and args.no_merge:
            if tasks & {"code", "retention"}:
                rec["errors"].append("adapter path used with --no_merge; EvalPlus/lm-eval need a merged model")
                print(f"WARNING: {rec['errors'][-1]}")
            use_path = path
        else:
            use_path = merge_adapter(
                path, model_dir, args.base_model, args.dtype, args.attn,
                force=args.force, dry_run=args.dry_run,
            )
        rec["merged_path"] = use_path

        if "code" in tasks:
            if args.reuse and len(read_evalplus(model_dir)) == 2:
                print(f"reusing EvalPlus results in {model_dir}")
            else:
                try:
                    for dataset in ("humaneval", "mbpp"):
                        cmd = evalplus_cmd(use_path, dataset, model_dir / "evalplus", args)
                        run_cmd(cmd, model_dir / f"evalplus_{dataset}.log", args.dry_run)
                except Exception as e:
                    rec["errors"].append(f"code: {e}")
                    print(f"ERROR code: {e}")
                    if args.fail_fast:
                        raise

        if "retention" in tasks:
            if args.reuse and read_lm_eval(model_dir):
                print(f"reusing lm-eval results in {model_dir}")
            else:
                try:
                    cmd = lm_eval_cmd(use_path, model_dir / "lm_eval", args)
                    run_cmd(cmd, model_dir / "lm_eval.log", args.dry_run)
                except Exception as e:
                    rec["errors"].append(f"retention: {e}")
                    print(f"ERROR retention: {e}")
                    if args.fail_fast:
                        raise

        if "tool" in tasks:
            if args.dry_run:
                print(f"[dry-run] tool eval: {use_path} on repos={args.tool_repos}")
            elif args.reuse and (model_dir / "tool_eval.json").exists():
                print(f"reusing tool eval in {model_dir}")
            else:
                try:
                    rec["tool_eval"] = tool_eval(use_path, args, model_dir / "tool_eval.json")
                except Exception as e:
                    rec["errors"].append(f"tool: {e}")
                    rec["tool_eval"] = {"error": str(e)}
                    print(f"ERROR tool: {e}")
                    if args.fail_fast:
                        raise

        if "bfcl" in tasks:
            if args.reuse and read_bfcl(model_dir):
                print(f"reusing bfcl results in {model_dir}")
            else:
                try:
                    bfcl_run(use_path, args, model_dir)
                except Exception as e:
                    rec["errors"].append(f"bfcl: {e}")
                    print(f"ERROR bfcl: {e}")
                    if args.fail_fast:
                        raise

        if args.dry_run:
            continue
        # always read whatever exists, so a partial run still writes a full report
        rec["evalplus"] = read_evalplus(model_dir)
        rec["lm_eval"] = read_lm_eval(model_dir)
        rec["bfcl"] = read_bfcl(model_dir)
        if "tool_eval" not in rec:
            rec["tool_eval"] = read_tool_eval(model_dir)

    if args.dry_run:
        return

    (out_root / "summary.json").write_text(json.dumps(records, indent=2, default=str))
    (out_root / "REPORT.md").write_text(report_md(records))
    print(f"\nwrote {out_root / 'summary.json'} and {out_root / 'REPORT.md'}")


if __name__ == "__main__":
    main()
