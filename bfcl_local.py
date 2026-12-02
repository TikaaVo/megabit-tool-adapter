#!/usr/bin/env python3
"""Run the bfcl CLI with a locally registered HF model (prompt mode).

  BFCL_PROJECT_ROOT=runs/bfcl BFCL_MODEL_KEY=local-qwen25 \\
  BFCL_MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct \\
  .venv-bfcl/bin/python bfcl_local.py generate --model local-qwen25 \\
      --test-category simple_python --skip-server-setup --num-threads 1

Then evaluate the same key. The model is served by bfcl_server.py, not vLLM.

The checker only parses Python-call text, so a model that answers in
`<tool_call>{"name": .., "arguments": ..}</tool_call>` form is normalized to
`name(arg=value)` here. Everything else stays the official BFCL path.
"""
import json
import os
import re

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.local_inference.quick_testing_oss import (
    QuickTestingOSSHandler,
)
from bfcl_eval.model_handler.utils import (
    default_decode_ast_prompting,
    default_decode_execute_prompting,
)
from bfcl_eval.__main__ import cli
from overrides import override


def to_ast_call(text):
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not blocks:
        return text
    dec = json.JSONDecoder()
    items = []
    for block in blocks:
        rest = block.strip()
        while rest:
            try:
                item, end = dec.raw_decode(rest)
            except ValueError:
                return text  # not JSON after all: leave it to the checker
            items.extend(item if isinstance(item, list) else [item])
            rest = rest[end:].lstrip()
    calls = [f"{i['name']}({', '.join(f'{k}={v!r}' for k, v in (i.get('arguments') or {}).items())})"
             for i in items]
    if not calls:
        return text
    return "[" + ", ".join(calls) + "]" if len(calls) > 1 else calls[0]


class MegabitHandler(QuickTestingOSSHandler):
    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        return default_decode_ast_prompting(to_ast_call(result), language, False)

    @override
    def decode_execute(self, result, has_tool_call_tag):
        return default_decode_execute_prompting(to_ast_call(result), False)


key = os.environ.get("BFCL_MODEL_KEY", "local-model")
path = os.environ.get("BFCL_MODEL_PATH")
if not path:
    raise SystemExit("set BFCL_MODEL_PATH to the HF id or local model directory")
MODEL_CONFIG_MAPPING[key] = ModelConfig(
    model_name=path,
    display_name=key,
    url="",
    org="local",
    license="apache-2.0",
    model_handler=MegabitHandler,
    is_fc_model=False,
    underscore_to_dot=False,
)
cli()
