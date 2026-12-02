#!/usr/bin/env python3
"""LoRA SFT on megabit-trajectories (run from the repo root).

Design
  * loss only on assistant tokens (content, <tool_call> blocks, <|im_end|>); system prompt, tool schemas,
    user ticket, tool results and role headers are masked
  * episodes longer than --max_len are cut at turn boundaries into windows; every window is prefixed with
    the system+tools+ticket prefix (masked), so each chunk looks like the start of a real episode
  * repo-balanced sampling: chunk weight = N_repo ** -repo_alpha (0 = natural mix, 1 = equal per repo)
  * tool-balanced loss: tokens inside <tool_call> blocks are weighted by tool frequency ** -tool_alpha,
    normalised so call tokens keep their total mass (0 = natural, 0.5 = rarer tools count more)
  * --name_weight adds extra loss on the tool-name tokens (the actual selection decision)
  * --calls_only masks agent narration on turns that contain a tool call, keeping the call and <|im_end|>
  * loss normalised per supervised token across each optimizer step
  * splits: whole held-out repo(s) = test; a few stratified episodes = val; rest = train
  * final report: base vs tuned NLL on val/test, overall, on <tool_call> tokens, on prose, and per repo

    python train.py --dry_run                 # data stats only, no GPU
    python train.py --smoke                   # 3 steps + tiny eval, to check memory/speed
    python train.py --out runs/exp1
"""
import argparse, collections, json, math, random, re, time
from pathlib import Path

# ----------------------------------------------------------------------------- data
def load_episodes(root, include_ineligible=False):
    eps = []
    for d in sorted(Path(root, "episodes").iterdir()):
        files = list(d.glob("*.sample.jsonl")) if d.is_dir() else []
        if not files:
            continue
        s = json.loads(files[0].open().readline())
        bp = d / "evidence" / "briefing_policy.json"
        eligible = bool(json.loads(bp.read_text()).get("sft_eligible")) if bp.exists() else False
        ok = eligible and s["metadata"].get("split") == "action_only"
        if ok or include_ineligible:
            eps.append(dict(tid=s["provenance"]["task_id"], repo=s["provenance"]["repo_name"],
                            teacher=s["provenance"]["model"], clean=ok, sample=s))
    return eps


def to_chat(msgs, merge=True):
    """Dataset messages -> HF chat format. The dataset stores narration and the tool calls that follow it as
    separate assistant messages; with merge=True they become ONE assistant turn (text + <tool_call> blocks),
    so the model never learns to end its turn (<|im_end|>) after narration."""
    out = []
    for m in msgs:
        if m["role"] == "assistant":
            tcs = []
            for t in m.get("tool_calls") or []:
                a = t["arguments"]
                a = json.loads(a) if isinstance(a, str) else a
                tcs.append({"type": "function", "function": {"name": t["name"], "arguments": a}})
            text = m.get("content") or ""
            if merge and out and out[-1]["role"] == "assistant":
                prev = out[-1]
                prev["content"] = "\n\n".join(x for x in (prev["content"], text) if x)
                if tcs:
                    prev.setdefault("tool_calls", []).extend(tcs)
                continue
            d = {"role": "assistant", "content": text}
            if tcs:
                d["tool_calls"] = tcs
            out.append(d)
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m.get("content") or ""})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def segments(text):
    segs = []
    for part in re.split(r"(?=<\|im_start\|>)", text):
        if not part:
            continue
        role = part[len("<|im_start|>"):].split("\n", 1)[0]
        body = part[len("<|im_start|>") + len(role) + 1:]
        kind = "tool_result" if role == "user" and body.lstrip().startswith("<tool_response>") else role
        segs.append((kind, part))
    return segs


def tokenize_episode(tok, ep, special, merge=True, calls_only=False):
    """-> list of units {kind, ids, lab, call, tool, nt}; lab=-100 where no loss."""
    s = ep["sample"]
    text = tok.apply_chat_template(to_chat(s["messages"], merge), tools=s["tools"], tokenize=False)
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    im_end, c_open, c_close = special
    hdr = len(enc("<|im_start|>assistant\n"))
    units = []
    for kind, part in segments(text):
        ids = enc(part)
        lab, call = [-100] * len(ids), [False] * len(ids)
        tool, nt, names = [None] * len(ids), [False] * len(ids), []
        if kind == "assistant":
            end = max(i for i, x in enumerate(ids) if x == im_end)  # train on <|im_end|>, not the "\n" after it
            for i in range(hdr, end + 1):
                lab[i] = ids[i]
            offs = tok(part, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            inside, start, buf = False, 0, []
            for i, x in enumerate(ids):
                if x == c_open:
                    inside, start, buf = True, i, []
                    call[i] = True
                elif x == c_close:
                    inside, call[i] = False, True
                    try:
                        name = json.loads(tok.decode(buf).strip()).get("name")
                    except Exception:
                        name = None
                    for j in range(start, i + 1):
                        tool[j] = name
                    if name:
                        names.append(name)
                    c0, c1 = offs[start][0], offs[i][1]
                    m = re.search(r'"name"\s*:\s*"([^"]*)"', part[c0:c1])
                    if m:
                        a, b = c0 + m.start(1), c0 + m.end(1)
                        for k in range(start, i + 1):
                            if offs[k][0] < b and offs[k][1] > a:
                                nt[k] = True
                elif inside:
                    call[i] = True
                    buf.append(x)
            if calls_only and any(call):
                for i in range(hdr, end + 1):
                    if not call[i] and ids[i] != im_end:
                        lab[i] = -100
        units.append(dict(kind=kind, ids=ids, lab=lab, call=call, tool=tool, nt=nt, names=names))
    flat = [x for u in units for x in u["ids"]]
    return units, flat == enc(text)


def prefix_and_turns(units):
    k = next(i for i, u in enumerate(units) if u["kind"] == "user")
    prefix, turns = units[:k + 1], []
    for u in units[k + 1:]:
        if u["kind"] == "assistant" or not turns:
            turns.append([u])
        else:
            turns[-1].append(u)  # tool results stay with the call that produced them
    return prefix, turns


def make_chunks(ep, prefix, turns, max_len):
    P = sum(len(u["ids"]) for u in prefix)
    budget = max_len - P
    windows, cur, n = [], [], 0
    for t in turns:
        L = sum(len(u["ids"]) for u in t)
        if L > budget:
            continue  # pathological single turn longer than a whole window
        if cur and n + L > budget:
            windows.append(cur); cur, n = [], 0
        cur.append(t); n += L
    if cur:
        windows.append(cur)
    chunks = []
    for w in windows:
        us = prefix + [u for t in w for u in t]
        ids = [x for u in us for x in u["ids"]]
        lab = [x for u in us for x in u["lab"]]
        call = [x for u in us for x in u["call"]]
        tool = [x for u in us for x in u["tool"]]
        nt = [x for u in us for x in u["nt"]]
        names = [x for u in us for x in u["names"]]
        n_sup = sum(1 for x in lab if x != -100)
        if n_sup:
            chunks.append(dict(tid=ep["tid"], repo=ep["repo"], ids=ids, lab=lab, call=call,
                               tool=tool, nt=nt, names=names, n_sup=n_sup))
    return chunks


def make_splits(eps, test_repos, n_val, seed):
    rng = random.Random(seed)
    test = [e for e in eps if e["repo"] in test_repos]
    pool = [e for e in eps if e["repo"] not in test_repos]
    by = collections.defaultdict(list)
    for e in pool:
        by[e["repo"]].append(e)
    for v in by.values():
        rng.shuffle(v)
    val, order = [], sorted(by)
    while len(val) < n_val and any(by.values()):
        for r in order:
            if by[r] and len(val) < n_val:
                val.append(by[r].pop())
    train = [e for v in by.values() for e in v]
    return train, val, test


def prepare(args, tok):
    eps = load_episodes(args.root, args.include_ineligible)
    special = tuple(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<tool_call>", "</tool_call>"))
    train, val, test = make_splits(eps, set(args.test_repo.split(",")), args.n_val, args.seed)
    out, bad = {}, 0
    for name, group in (("train", train), ("val", val), ("test", test)):
        chunks = []
        for e in group:
            units, same = tokenize_episode(tok, e, special, not args.no_merge_assistant, args.calls_only)
            bad += (not same)
            prefix, turns = prefix_and_turns(units)
            chunks += make_chunks(e, prefix, turns, args.max_len)
        out[name] = chunks
    out["episodes"] = {n: [(e["tid"], e["repo"]) for e in g] for n, g in (("train", train), ("val", val), ("test", test))}
    out["tokenization_mismatches"] = bad
    return out


def print_stats(args, data):
    print(f"\nEpisodes: " + ", ".join(f"{k}={len(v)}" for k, v in data["episodes"].items()))
    for name in ("train", "val", "test"):
        ch = data[name]
        repos = collections.Counter(c["repo"] for c in ch)
        sup = sum(c["n_sup"] for c in ch)
        lens = sorted(len(c["ids"]) for c in ch) or [0]
        print(f"{name:5s} chunks={len(ch):4d} supervised_tokens={sup:8,d} chunk_len median={lens[len(lens)//2]} max={lens[-1]}  by repo={dict(repos)}")
    n = collections.Counter(c["repo"] for c in data["train"])
    tot = sum(v ** (1 - args.repo_alpha) for v in n.values()) or 1
    print("train sampling mass per repo (repo_alpha=%.2f):" % args.repo_alpha,
          {r: f"{v ** (1 - args.repo_alpha) / tot:.0%}" for r, v in n.items()}, " natural:",
          {r: f"{v / max(1, len(data['train'])):.0%}" for r, v in n.items()})
    if data["tokenization_mismatches"]:
        print(f"WARNING: {data['tokenization_mismatches']} episodes tokenize differently segment-wise vs whole")


# ----------------------------------------------------------------------------- model
def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    return m.to("cuda")


def sup_hidden(core, c, dev):
    import torch
    ids = torch.tensor(c["ids"], device=dev)[None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = core.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    lab = torch.tensor(c["lab"], device=dev)
    keep = (lab[1:] != -100).nonzero().squeeze(1)  # position t predicts token t+1
    return h[keep], lab[1:][keep], keep


def _ce_sum(h, w, t, wt=None):
    import torch.nn.functional as F
    l = F.cross_entropy(F.linear(h, w).float(), t, reduction="none")
    if wt is not None:
        l = l * wt
    return l.sum()


def tool_weights(chunks, alpha, cap=4.0):
    """Inverse-frequency weight per tool name, by call count; token-weighted mean kept at 1."""
    cnt = collections.Counter(t for c in chunks for t in c["names"])
    if not cnt or alpha == 0:
        return {t: 1.0 for t in cnt}
    total = sum(cnt.values())
    raw = {t: min(cap, (n / total) ** -alpha) for t, n in cnt.items()}  # cap: one rare call must not dominate
    mass = collections.Counter(t for c in chunks for t in c["tool"] if t)
    mean = sum(mass[t] * w for t, w in raw.items()) / max(1, sum(mass.values()))
    return {t: w / mean for t, w in raw.items()}


def evaluate(core, chunks, dev):
    import torch, torch.nn.functional as F
    core.eval()
    w = core.lm_head.weight
    acc = collections.defaultdict(lambda: [0.0, 0])
    with torch.no_grad():
        for c in chunks:
            hk, tgt, keep = sup_hidden(core, c, dev)
            callm = torch.tensor(c["call"], device=dev)[1:][keep]
            for i in range(0, hk.size(0), 1024):
                l = F.cross_entropy(F.linear(hk[i:i + 1024], w).float(), tgt[i:i + 1024], reduction="none")
                cm = callm[i:i + 1024]
                for key, s_, n_ in (("all", l.sum(), l.numel()), ("call", l[cm].sum(), int(cm.sum())),
                                    ("prose", l[~cm].sum(), int((~cm).sum())), ("repo:" + c["repo"], l.sum(), l.numel())):
                    acc[key][0] += float(s_); acc[key][1] += n_
    return {k: dict(nll=v[0] / max(1, v[1]), tokens=v[1]) for k, v in sorted(acc.items())}


def fmt(r):
    return "  ".join(f"{k}={v['nll']:.3f}({v['tokens']})" for k, v in r.items())


def train_and_eval(args, tok, data):
    import torch
    from torch.utils.checkpoint import checkpoint
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import get_cosine_schedule_with_warmup
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(data["episodes"], open(out / "split.json", "w"), indent=1)
    dev = "cuda"
    random.seed(args.seed); torch.manual_seed(args.seed)
    train, val, test = data["train"], data["val"], data["test"]
    if args.smoke:
        val, test = val[:2], test[:2]
    model = load_model(args.model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    core = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = 3 if args.smoke else math.ceil(args.epochs * len(train) / args.accum)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    n_repo = collections.Counter(c["repo"] for c in train)
    weights = [n_repo[c["repo"]] ** -args.repo_alpha for c in train]
    toolw = tool_weights(train, args.tool_alpha)
    for c in train:
        w = [toolw.get(t, 1.0) if t else 1.0 for t in c["tool"]]
        if args.name_weight != 1.0:
            w = [x * (args.name_weight if nt else 1.0) for x, nt in zip(w, c["nt"])]
        c["w"] = w
    # no renormalisation: tool weights already average 1 over call tokens, so every
    # non-name token keeps the same per-token gradient as a plain run at this lr.
    mean = sum(x for c in train for x, l in zip(c["w"], c["lab"]) if l != -100)
    mean /= max(1, sum(c["n_sup"] for c in train))
    print("tool loss weights (tool_alpha=%.2f):" % args.tool_alpha,
          {t: round(w, 2) for t, w in sorted(toolw.items())},
          f"| name_weight={args.name_weight} calls_only={args.calls_only} "
          f"mean_weight={mean:.2f}")
    rng = random.Random(args.seed)
    log = open(out / "log.jsonl", "w")
    best, t0 = float("inf"), time.time()
    print(f"\nTraining {steps} steps x {args.accum} chunks (max_len={args.max_len}, lr={args.lr}, r={args.r})")
    for step in range(1, steps + 1):
        group = rng.choices(train, weights=weights, k=args.accum)
        ntok = sum(c["n_sup"] for c in group)
        model.train()
        run = 0.0
        for c in group:
            hk, tgt, keep = sup_hidden(core, c, dev)
            tw = torch.tensor(c["w"], device=dev)[1:][keep]
            w = core.lm_head.weight
            loss = sum(checkpoint(_ce_sum, hk[i:i + 1024], w, tgt[i:i + 1024], tw[i:i + 1024],
                                  use_reentrant=False)
                       for i in range(0, hk.size(0), 1024)) / ntok
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        rec = dict(step=step, loss=run, lr=sched.get_last_lr()[0], sup_tokens=ntok,
                   gb=torch.cuda.max_memory_allocated() / 2**30, sec=time.time() - t0)
        if step % args.eval_every == 0 or step == steps:
            v = evaluate(core, val, dev)
            rec["val"] = v
            if v["all"]["nll"] < best:
                best = v["all"]["nll"]; model.save_pretrained(out / "best")
            print(f"  val: {fmt({k: x for k, x in v.items() if not k.startswith('repo:')})}")
        print(f"step {step}/{steps} loss={run:.4f} mem={rec['gb']:.1f}GB t={rec['sec']:.0f}s")
        log.write(json.dumps(rec) + "\n"); log.flush()
    model.save_pretrained(out / "last")
    del model, core, opt
    torch.cuda.empty_cache()
    # final report: base vs best adapter on val and test
    base = load_model(args.model)
    res = {"base": {"val": evaluate(base, val, dev), "test": evaluate(base, test, dev)}}
    tuned = PeftModel.from_pretrained(base, out / "best")
    res["tuned"] = {"val": evaluate(tuned.get_base_model(), val, dev), "test": evaluate(tuned.get_base_model(), test, dev)}
    json.dump(dict(results=res, args=vars(args)), open(out / "results.json", "w"), indent=1)
    for split in ("val", "test"):
        print(f"\n== {split} NLL per supervised token (tokens) ==")
        print(" base :", fmt(res["base"][split])); print(" tuned:", fmt(res["tuned"][split]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="."); ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--test_repo", default="packaging", help="comma-separated repos held out entirely")
    ap.add_argument("--n_val", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include_ineligible", action="store_true", help="also use episodes flagged not-clean")
    ap.add_argument("--max_len", type=int, default=12288); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2.0); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--repo_alpha", type=float, default=0.5)
    ap.add_argument("--tool_alpha", type=float, default=0.5, help="rarer <tool_call> tokens get more loss weight (0 = off)")
    ap.add_argument("--name_weight", type=float, default=1.0, help="extra loss weight on the tool-name tokens inside a call")
    ap.add_argument("--calls_only", action="store_true", help="mask narration on assistant turns that contain a tool call")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--no_merge_assistant", action="store_true", help="keep narration and tool calls as separate assistant turns")
    ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    data = prepare(args, tok)
    print_stats(args, data)
    if not args.dry_run:
        train_and_eval(args, tok, data)


if __name__ == "__main__":
    main()
