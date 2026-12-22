"""Render sky examples with the Qwen3.5 chat template (tokenizer only).
Run: uv run --with transformers --with jinja2 python sky/check_template.py
"""
import json
from pathlib import Path

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
rows = [json.loads(l) for l in (Path(__file__).resolve().parent.parent / "data" / "sky_examples.jsonl").open()]
for row in rows:  # every row must render; tool rows must show the call and the tool response
    text = tok.apply_chat_template(row["messages"], tools=row["tools"], tokenize=False)
    if row["category"] == "sky_tool":
        assert "<function=whats_up>" in text and "<parameter=lat>" in text and "<tool_response>" in text, text
first = next(r for r in rows if r["category"] == "sky_tool")
print(tok.apply_chat_template(first["messages"], tools=first["tools"], tokenize=False)[-2500:])
print(f"\nrendered {len(rows)} rows OK")
