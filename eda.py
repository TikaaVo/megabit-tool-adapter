#!/usr/bin/env python3
"""Tokenizer-based EDA for megabit-trajectories (run from the repo root).

    python eda.py                      # uses Qwen/Qwen2.5-1.5B-Instruct's tokenizer
    python eda.py --show 1             # also print head/tail of one rendered episode

What it reports
  1. token budget: per-episode length, prefix (system+tools+first user) length, fit at 4k..32k
  2. loss budget: tokens per role and the share that assistant-only masking would supervise
  3. chat-template round trip: every tool call must survive render -> parse unchanged
  4. skews: per repo / teacher model / tool name, plus near-duplicate tickets
Token counts per role are approximate (each <|im_start|> segment is tokenized on its own).
"""
import argparse, collections, json, math, re, statistics as st
from pathlib import Path

WINDOWS = (4096, 8192, 12288, 16384, 24576, 32768)


def load_episodes(root):
    eps = []
    for f in sorted(Path(root).glob("episodes/*/*.sample.jsonl")):
        for line in f.open():
            if line.strip():
                s = json.loads(line)
                p = s["provenance"]
                eps.append(dict(tid=p["task_id"], repo=p["repo_name"], model=p["model"],
                                split=s["metadata"].get("split"), sample=s))
    return eps


def to_chat(msgs):
    """Dataset messages -> HF chat format (flat tool_calls -> OpenAI-style, tool role kept)."""
    out = []
    for m in msgs:
        if m["role"] == "assistant":
            d = {"role": "assistant", "content": m.get("content") or ""}
            tcs = []
            for t in m.get("tool_calls") or []:
                a = t["arguments"]
                a = json.loads(a) if isinstance(a, str) else a
                tcs.append({"type": "function", "function": {"name": t["name"], "arguments": a}})
            if tcs:
                d["tool_calls"] = tcs
            out.append(d)
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m.get("content") or ""})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def segments(text):
    """Split a rendered Qwen conversation into (kind, text) by <|im_start|> blocks."""
    segs = []
    for part in re.split(r"(?=<\|im_start\|>)", text):
        if not part:
            continue
        role = part[len("<|im_start|>"):].split("\n", 1)[0]
        body = part[len("<|im_start|>") + len(role) + 1:]
        kind = "tool_result" if role == "user" and body.lstrip().startswith("<tool_response>") else role
        segs.append((kind, part))
    return segs


def shingles(text, n=5):
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def pct(v, qs=(0, 25, 50, 75, 90, 100)):
    v = sorted(v)
    return {f"p{q}": v[min(len(v) - 1, int(q / 100 * (len(v) - 1) + 0.5))] for q in qs}


def analyze(root, tok, show=0):
    eps = load_episodes(root)
    ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    hdr = ntok("<|im_start|>assistant\n")
    rows, mism_eps = [], []
    for e in eps:
        s = e["sample"]
        chat = to_chat(s["messages"])
        text = tok.apply_chat_template(chat, tools=s["tools"], tokenize=False)
        segs = segments(text)
        by = collections.Counter()
        for kind, part in segs:
            by[kind] += ntok(part)
        sup = sum(max(0, ntok(p) - hdr) for k, p in segs if k == "assistant")
        first_user = next(i for i, (k, _) in enumerate(segs) if k == "user")
        prefix = sum(ntok(p) for _, p in segs[:first_user + 1])
        # round trip: tool calls parsed back out of the rendered text must equal the originals
        want = [(t["name"], t["arguments"] if isinstance(t["arguments"], dict) else json.loads(t["arguments"]))
                for m in s["messages"] if m["role"] == "assistant" for t in (m.get("tool_calls") or [])]
        got = []
        for k, p in segs:
            if k == "assistant":
                for blob in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", p, re.S):
                    try:
                        j = json.loads(blob); got.append((j["name"], j["arguments"]))
                    except Exception:
                        got.append(("<unparseable>", blob))
        if got != want:
            mism_eps.append((e["tid"], len(want), len(got)))
        rows.append(dict(e, total=sum(by.values()), prefix=prefix, sup=sup, by=by, ncalls=len(want),
                         ticket=s["messages"][1]["content"]))
        if show and len(rows) == show:
            print("=" * 30, "rendered head", "=" * 30); print(text[:1800])
            print("=" * 30, "rendered tail", "=" * 30); print(text[-900:])

    R = {}
    tot = [r["total"] for r in rows]
    R["episodes"] = len(rows)
    R["total_tokens"] = sum(tot)
    R["tokens_per_episode"] = pct(tot)
    R["prefix_tokens"] = pct([r["prefix"] for r in rows])
    R["fit"] = {L: sum(t <= L for t in tot) for L in WINDOWS}
    agg = collections.Counter()
    for r in rows:
        agg.update(r["by"])
    R["tokens_by_role"] = dict(agg)
    sup = sum(r["sup"] for r in rows)
    R["supervised_tokens"] = sup
    R["supervised_share"] = sup / max(1, R["total_tokens"])
    R["supervised_per_episode"] = pct([r["sup"] for r in rows])
    # windowed training: prefix prepended to every chunk
    R["chunking"] = {}
    for L in (8192, 16384):
        n = used = 0
        for r in rows:
            body = r["total"] - r["prefix"]
            if L <= r["prefix"] + 512:
                continue
            c = max(1, math.ceil(body / (L - r["prefix"])))
            n += c; used += c * r["prefix"] + body
        R["chunking"][L] = dict(chunks=n, tokens_processed=used)
    R["roundtrip_mismatches"] = mism_eps
    R["unique_system_prompts"] = len({r["sample"]["messages"][0]["content"] for r in rows})
    R["by_repo"] = {k: dict(n=len(v), median_tokens=int(st.median(x["total"] for x in v)),
                            supervised=sum(x["sup"] for x in v))
                    for k, v in _group(rows, "repo").items()}
    R["by_model"] = {k: len(v) for k, v in _group(rows, "model").items()}
    R["by_split_label"] = {str(k): len(v) for k, v in _group(rows, "split").items()}
    tools = collections.Counter(t["name"] for r in rows for m in r["sample"]["messages"]
                                for t in (m.get("tool_calls") or []))
    R["tool_calls"] = dict(tools.most_common())
    # near-duplicate tickets inside one repo
    dups = []
    for repo, v in _group(rows, "repo").items():
        sh = [shingles(x["ticket"]) for x in v]
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                jac = len(sh[i] & sh[j]) / max(1, len(sh[i] | sh[j]))
                if jac >= 0.4:
                    dups.append((repo, v[i]["tid"], v[j]["tid"], round(jac, 2)))
    R["near_duplicate_tickets"] = dups
    return R


def _group(rows, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


def report(R):
    print(f"\nEpisodes: {R['episodes']}   total tokens: {R['total_tokens']:,}")
    print("Tokens per episode:", R["tokens_per_episode"])
    print("Prefix (system+tools+first user):", R["prefix_tokens"])
    print("Episodes that fit whole:", {f"<={k}": f"{v}/{R['episodes']}" for k, v in R["fit"].items()})
    print("Tokens by role:", {k: f"{v:,}" for k, v in R["tokens_by_role"].items()})
    print(f"Supervised (assistant-only) tokens: {R['supervised_tokens']:,} "
          f"= {R['supervised_share']:.1%} of all tokens;  per episode: {R['supervised_per_episode']}")
    print("Chunking with prefix prepended:", R["chunking"])
    print("Unique system prompts:", R["unique_system_prompts"])
    print("By repo:", R["by_repo"]); print("By teacher model:", R["by_model"])
    print("By split label:", R["by_split_label"]); print("Tool calls:", R["tool_calls"])
    mm = R["roundtrip_mismatches"]
    print(f"Round-trip: {'OK, all tool calls survive' if not mm else f'{len(mm)} episodes MISMATCH (tid, want, got): {mm[:5]}'}")
    d = R["near_duplicate_tickets"]
    print(f"Near-duplicate tickets (5-gram Jaccard >= 0.4): {len(d)}", d[:8])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--show", type=int, default=0, help="print head/tail of the Nth rendered episode")
    ap.add_argument("--out", default="eda_report.json")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    R = analyze(a.root, tok, a.show)
    report(R)
    json.dump(R, open(a.out, "w"), indent=2, default=str)
    print(f"\nFull report written to {a.out}")


if __name__ == "__main__":
    main()
