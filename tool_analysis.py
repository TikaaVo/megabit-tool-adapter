#!/usr/bin/env python3
"""Tool-level EDA: what this corpus can and cannot teach about tool calling.

    python tool_analysis.py --root ../megabit-trajectories

Reports, over the same eligible episodes the trainer uses:
  1. calls per tool, and assistant turns without a call (the "should I call?" signal)
  2. argument coverage against each tool's declared schema
  3. calls whose arguments are not in the published schema (dialect drift)
  4. tool -> tool transitions and how many simply repeat the previous tool
  5. split sizes
Writes tool_analysis.json next to this script.
"""
import argparse
import collections
import json
from pathlib import Path

import train

HERE = Path(__file__).resolve().parent


def calls_of(chat):
    for m in chat:
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                args = c["function"].get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                yield c["function"]["name"], args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--test_repo", default="packaging")
    ap.add_argument("--n_val", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    eps = train.load_episodes(args.root)
    test_repos = {r.strip() for r in args.test_repo.split(",") if r.strip()}
    tr, va, te = train.make_splits(eps, test_repos, args.n_val, args.seed)
    split = {e["tid"]: name for name, group in (("train", tr), ("val", va), ("test", te)) for e in group}

    declared = {}
    for e in eps:
        for t in e["sample"]["tools"]:
            f = t["function"]
            declared[f["name"]] = sorted((f.get("parameters") or {}).get("properties") or {})

    calls = collections.Counter()
    used = collections.defaultdict(collections.Counter)
    bad = collections.Counter()
    bad_total = collections.Counter()
    turns_call = turns_prose = 0
    trans = collections.Counter()
    for e in eps:
        chat = train.to_chat(e["sample"]["messages"], merge=True)
        prev = None
        for m in chat:
            if m["role"] != "assistant":
                continue
            if not m.get("tool_calls"):
                turns_prose += 1
                continue
            turns_call += 1
            for name, a in calls_of([m]):
                calls[name] += 1
                used[name].update(a.keys())
                key = (split.get(e["tid"], "?"), e["repo"])
                bad_total[key] += 1
                if set(a) - set(declared.get(name, [])):
                    bad[key] += 1
                if prev:
                    trans[(prev, name)] += 1
                prev = name

    n_trans = sum(trans.values())
    self_rep = sum(v for (a, b), v in trans.items() if a == b)
    out = {
        "episodes": {"eligible": len(eps), "train": len(tr), "val": len(va), "test": len(te),
                     "by_repo": dict(collections.Counter(e["repo"] for e in eps))},
        "assistant_turns": {"with_call": turns_call, "prose": turns_prose},
        "calls": dict(calls.most_common()),
        "args_used": {k: dict(v.most_common()) for k, v in used.items()},
        "declared_params": declared,
        "unused_params": {k: [p for p in v if used[k][p] == 0] for k, v in declared.items()},
        "out_of_schema": {f"{s}:{r}": f"{bad[(s, r)]}/{bad_total[(s, r)]}"
                          for s, r in sorted(bad_total) if bad[(s, r)]},
        "transitions": {f"{a}->{b}": n for (a, b), n in trans.most_common(15)},
        "self_repeat_share": (self_rep / n_trans if n_trans else None),
    }
    (HERE / "tool_analysis.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"eligible episodes {len(eps)}: train {len(tr)}, val {len(va)}, test {len(te)} "
          f"({dict(out['episodes']['by_repo'])})")
    print(f"assistant turns: {turns_call} with a call, {turns_prose} without "
          f"({turns_call / max(1, turns_prose):.1f}:1)")
    print(f"\n{'tool':11s} {'calls':>6s} {'declared':>9s}  unused params")
    for name in sorted(declared, key=lambda x: -calls[x]):
        print(f"{name:11s} {calls[name]:6d} {len(declared[name]):9d}  "
              f"{', '.join(out['unused_params'][name]) or '-'}")
    if out["out_of_schema"]:
        print("\ncalls with args outside the published schema:")
        for k, v in out["out_of_schema"].items():
            print(f"  {k:24s} {v}")
    print(f"\ntool transitions: {n_trans}, repeating the previous tool "
          f"{self_rep} ({self_rep / max(1, n_trans):.0%})")
    for k, v in list(out["transitions"].items())[:8]:
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
