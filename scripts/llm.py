"""Tiny OpenRouter client with a hard spend cap shared by every script.

Every call's cost is appended to out/spend.jsonl; once the total reaches CAP_USD, calls raise.
"""
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "out" / "spend.jsonl"
CAP_USD = float(os.environ.get("SPEND_CAP_USD", "3.0"))
_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY missing: put it in astro-slm/.env")
    return key


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(l)["cost"] for l in LEDGER.read_text().splitlines() if l.strip())


def chat(model: str, messages: list, tag: str, retries: int = 4, **params) -> str:
    """One chat completion. `tag` names the job in the ledger (e.g. 'qa-gen', 'judge')."""
    with _lock:
        if spent() >= CAP_USD:
            raise BudgetExceeded(f"spend cap ${CAP_USD} reached")
    body = json.dumps({"model": model, "messages": messages, "usage": {"include": True}, **params}).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.load(r)
            break
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    usage = data.get("usage", {})
    with _lock:
        LEDGER.parent.mkdir(exist_ok=True)
        with LEDGER.open("a") as f:
            f.write(json.dumps({"t": time.time(), "tag": tag, "model": model,
                                "in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0),
                                "cost": usage.get("cost", 0.0)}) + "\n")
    return data["choices"][0]["message"]["content"]


if __name__ == "__main__":
    print(f"spent ${spent():.4f} of ${CAP_USD}")
