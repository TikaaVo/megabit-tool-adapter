#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/completions server so BFCL can score a local HF model.

BFCL's local-model path expects a vLLM/SGLang server. This serves the same endpoint
with plain transformers, which is enough for single-turn BFCL categories.

  python bfcl_server.py --port 1053
  python bfcl_server.py --model runs/exp2/eval/tuned/merged --port 1053

Only greedy decoding and one prompt per request are supported.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="optional PEFT adapter to merge")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=1053)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.to(args.device).eval()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            print("server:", fmt % a, flush=True)

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                return self._json(200, {"object": "list", "data": [
                    {"id": args.model, "object": "model"}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/completions"):
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("content-length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            prompt = req.get("prompt") or ""
            if isinstance(prompt, list):
                prompt = prompt[0]
            max_new = min(int(req.get("max_tokens") or args.max_new_tokens),
                          args.max_new_tokens)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
            n_prompt = ids["input_ids"].shape[1]
            ids = {k: v.to(args.device) for k, v in ids.items()}
            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(
                    **ids,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            gen = out[0, n_prompt:]
            text = tok.decode(gen, skip_special_tokens=False)
            text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
            print(f"  {n_prompt} -> {gen.numel()} tok in {time.time() - t0:.1f}s",
                  flush=True)
            self._json(200, {
                "id": f"cmpl-{int(t0)}",
                "object": "text_completion",
                "created": int(t0),
                "model": args.model,
                "choices": [{"text": text, "index": 0,
                             "logprobs": None, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": n_prompt,
                          "completion_tokens": int(gen.numel()),
                          "total_tokens": n_prompt + int(gen.numel())},
            })

    print(f"serving {args.model} on :{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
