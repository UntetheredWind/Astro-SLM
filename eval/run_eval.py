"""Evaluate one GGUF model (base or tuned) through llama-server, same settings for both.

  uv run eval/run_eval.py --suite mmlu --tag base --model models/Qwen3.5-9B-Q4_K_M.gguf
  uv run eval/run_eval.py --suite heldout --tag tuned --model models/Qwen3.5-9B-Q4_K_M.gguf --lora models/astro-lora-f16.gguf

Suites: mmlu (cais/mmlu astronomy, 152 MCQ), heldout (data/final/test.jsonl, judged), beginner
(data/beginner_eval.jsonl, judged), sky (20 place/time tool-call cases, judged), speed (llama-bench).
Starts its own llama-server (temperature 0, non-thinking), writes out/eval/<tag>/<suite>.jsonl and merges
the suite's numbers into out/eval/<tag>/summary.json. Judging goes through scripts/llm.py and stops once
judge spend in the shared ledger reaches JUDGE_BUDGET_USD (default $0.50).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import llm  # noqa: E402

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen/qwen3-235b-a22b-2507")  # Apache-2.0, ~$0.0001 per grade
JUDGE_BUDGET = float(os.environ.get("JUDGE_BUDGET_USD", "0.50"))
PORT = 8089
SLOTS = 4  # parallel requests; llama-server batches them
SYS_FILE = Path(os.environ.get("SYS_FILE", ROOT / "data" / "system_prompt.txt"))  # override for prompt-only baselines

# (place, lat, lon, local time with UTC offset). Spread over latitudes, both hemispheres, day and night.
SKY_CASES = [
    ("Ahmedabad, India", 23.03, 72.58, "2026-12-13T20:00:00+05:30"),
    ("Mumbai, India", 19.08, 72.88, "2026-12-14T05:30:00+05:30"),
    ("Delhi, India", 28.61, 77.21, "2026-12-20T19:00:00+05:30"),
    ("Bengaluru, India", 12.97, 77.59, "2027-01-05T21:30:00+05:30"),
    ("Leh, India", 34.15, 77.58, "2027-02-10T22:00:00+05:30"),
    ("London, UK", 51.51, -0.13, "2026-12-13T18:30:00+00:00"),
    ("Reykjavik, Iceland", 64.15, -21.94, "2026-12-21T12:00:00+00:00"),
    ("Paris, France", 48.86, 2.35, "2027-03-15T21:00:00+01:00"),
    ("Cairo, Egypt", 30.04, 31.24, "2027-04-01T20:00:00+02:00"),
    ("Nairobi, Kenya", -1.29, 36.82, "2026-12-25T19:30:00+03:00"),
    ("Cape Town, South Africa", -33.92, 18.42, "2027-01-15T22:00:00+02:00"),
    ("Sydney, Australia", -33.87, 151.21, "2026-12-31T23:00:00+11:00"),
    ("Auckland, New Zealand", -36.85, 174.76, "2027-02-14T21:30:00+13:00"),
    ("Tokyo, Japan", 35.68, 139.69, "2027-01-20T04:30:00+09:00"),
    ("Singapore", 1.35, 103.82, "2026-12-15T20:00:00+08:00"),
    ("New York, USA", 40.71, -74.01, "2026-12-13T19:00:00-05:00"),
    ("Denver, USA", 39.74, -104.99, "2027-03-01T21:00:00-07:00"),
    ("Mexico City, Mexico", 19.43, -99.13, "2027-05-10T22:00:00-06:00"),
    ("Santiago, Chile", -33.45, -70.67, "2027-01-10T23:00:00-03:00"),
    ("Sao Paulo, Brazil", -23.55, -46.63, "2027-06-20T20:00:00-03:00"),
]


# ---------- llama-server ----------

def start_server(model, lora):
    cmd = ["llama-server", "-m", model, "--port", str(PORT), "-c", str(4096 * SLOTS), "-np", str(SLOTS),
           "-ngl", "99", "--jinja", "--reasoning", "off"] + (["--lora", lora] if lora else [])
    log = open(ROOT / "out" / "eval" / "llama-server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            if proc.poll() is not None:
                sys.exit("llama-server exited, see out/eval/llama-server.log")
        time.sleep(1)
    proc.kill()
    sys.exit("llama-server did not become healthy in 300 s")


def ask(messages, tools=None, max_tokens=512):
    """One chat completion from the local model. Returns the assistant message dict."""
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]


def system_msgs():
    return [{"role": "system", "content": SYS_FILE.read_text().strip()}] if SYS_FILE.exists() else []


# ---------- judge ----------

def judge_spent():
    if not llm.LEDGER.exists():
        return 0.0
    rows = (json.loads(l) for l in llm.LEDGER.read_text().splitlines() if l.strip())
    return sum(r["cost"] for r in rows if r["tag"].startswith("judge"))


def judge(question, reference, answer, tag):
    """Returns (grade, reason); grade is correct|partial|wrong, or None when the judge budget is used up."""
    if judge_spent() >= JUDGE_BUDGET:
        return None, f"judge budget ${JUDGE_BUDGET} reached"
    prompt = (f"You grade an astronomy assistant.\nQUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\n"
              f"ANSWER:\n{answer}\n\nGrade the ANSWER against the REFERENCE. correct = matches the key facts; "
              "partial = some key facts right, some missing or wrong; wrong = key facts wrong or no answer. "
              'Reply with JSON only: {"grade": "correct|partial|wrong", "reason": "<one line>"}')
    out = llm.chat(JUDGE_MODEL, [{"role": "user", "content": prompt}], tag=tag, temperature=0, max_tokens=120)
    m = re.search(r"\{.*\}", out, re.S)
    try:
        g = json.loads(m.group(0))
        if g["grade"] in ("correct", "partial", "wrong"):
            return g["grade"], g.get("reason", "")
    except Exception:
        pass
    return "wrong", f"unparseable judge reply: {out[:200]}"


def grade_counts(results):
    graded = [r for r in results if r.get("grade")]
    n = len(graded)
    c = {g: sum(r["grade"] == g for r in graded) for g in ("correct", "partial", "wrong")}
    return {"n": n, **c, "accuracy": round(c["correct"] / n, 4) if n else None,
            "score": round((c["correct"] + 0.5 * c["partial"]) / n, 4) if n else None,
            "ungraded": len(results) - n}


# ---------- suites ----------

def mmlu_rows():
    cache = ROOT / "out" / "eval" / "mmlu_astronomy.json"
    if not cache.exists():
        rows = []
        while True:  # HF datasets-server: plain JSON over HTTP, no `datasets` dependency
            url = ("https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=astronomy"
                   f"&split=test&offset={len(rows)}&length=100")
            with urllib.request.urlopen(url, timeout=60) as r:
                page = json.load(r)
            rows += [x["row"] for x in page["rows"]]
            if len(rows) >= page["num_rows_total"]:
                break
        cache.write_text(json.dumps(rows))
    return json.loads(cache.read_text())


def parse_letter(text):
    t = (text or "").strip()
    for pat in (r"^\(?([ABCD])\b", r"answer(?: is)?\s*[:\-]?\s*\(?([ABCD])\b", r"\b([ABCD])\b"):
        m = re.search(pat, t, re.I if "answer" in pat else 0)
        if m:
            return m.group(1).upper()
    return None


def suite_mmlu(args):
    rows = mmlu_rows()[: args.limit or None]

    def one(i_row):
        i, r = i_row
        opts = "\n".join(f"{'ABCD'[j]}. {c}" for j, c in enumerate(r["choices"]))
        q = f"{r['question']}\n\n{opts}\n\nAnswer with only the letter (A, B, C or D) of the correct option."
        out = ask(system_msgs() + [{"role": "user", "content": q}], max_tokens=16)["content"]
        pred, gold = parse_letter(out), "ABCD"[r["answer"]]
        return {"i": i, "question": r["question"], "choices": r["choices"], "gold": gold, "pred": pred,
                "raw": out, "correct": pred == gold}

    with ThreadPoolExecutor(SLOTS) as ex:
        results = list(ex.map(one, enumerate(rows)))
    n = len(results)
    return results, {"n": n, "accuracy": round(sum(r["correct"] for r in results) / n, 4),
                     "unparsed": sum(r["pred"] is None for r in results)}


def suite_judged(path, args, tag):
    rows = [json.loads(l) for l in open(path) if l.strip()][: args.limit or None]

    def one(i_row):
        i, r = i_row
        msgs = r.get("messages") or [{"role": "user", "content": r["question"]},
                                     {"role": "assistant", "content": r.get("answer") or r["reference_answer"]}]
        prompt, ref = msgs[:-1], msgs[-1]["content"]
        if "SYS_FILE" in os.environ and prompt[0]["role"] == "system":
            prompt = prompt[1:]  # prompt-only baseline: swap the stored system prompt for the override
        if prompt[0]["role"] != "system":
            prompt = system_msgs() + prompt
        # sky_tool rows keep the gold call + tool output, so they test explaining the result. The data stores
        # tool-call arguments as a dict; the OpenAI API wants a JSON string.
        for m in prompt:
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc["function"]["arguments"], str):
                    tc["function"]["arguments"] = json.dumps(tc["function"]["arguments"])
        ans = ask(prompt, tools=r.get("tools"))["content"]
        q = next(m["content"] for m in reversed(prompt) if m["role"] == "user")
        grade, reason = judge(q, ref, ans, tag)
        return {"i": i, "category": r.get("category"), "question": q, "reference": ref, "answer": ans,
                "grade": grade, "reason": reason}

    with ThreadPoolExecutor(SLOTS) as ex:
        results = list(ex.map(one, enumerate(rows)))
    return results, grade_counts(results)


def sky_args_ok(args, lat, lon, when):
    try:
        ok_pos = abs(float(args["lat"]) - lat) <= 1.0 and abs(float(args["lon"]) - lon) <= 1.0
        # the question names a time, so when_iso is required; sky.py reads a naive time as local time
        ref, t = datetime.fromisoformat(when), datetime.fromisoformat(args["when_iso"].replace("Z", "+00:00"))
        t = t.replace(tzinfo=ref.tzinfo) if t.tzinfo is None else t
        return ok_pos and abs(t - ref) <= timedelta(hours=1)
    except Exception:
        return False


def suite_sky(args):
    from sky.sky import TOOL_SCHEMA, whats_up
    tool = TOOL_SCHEMA if "function" in TOOL_SCHEMA else {"type": "function", "function": TOOL_SCHEMA}

    def one(i_case):
        i, (place, lat, lon, when) = i_case
        local = datetime.fromisoformat(when)
        q = f"I'm in {place}. What planets can I see on {local:%d %B %Y} at {local:%H:%M} local time (UTC{local:%z})?"
        msgs = system_msgs() + [{"role": "user", "content": q}]
        first = ask(msgs, tools=[tool])
        calls = first.get("tool_calls") or []
        call = next((c for c in calls if c["function"]["name"] == "whats_up"), None)
        rec = {"i": i, "place": place, "question": q, "called_tool": call is not None, "args": None, "args_ok": False}
        if call is None:
            rec.update(answer=first.get("content"), grade="wrong", reason="did not call whats_up")
            return rec
        try:
            targs = json.loads(call["function"]["arguments"])
        except Exception:
            targs = {}
        rec["args"], rec["args_ok"] = targs, sky_args_ok(targs, lat, lon, when)
        try:  # feed real Skyfield output for whatever the model asked for; fall back to the true place/time
            data = whats_up(**{k: targs[k] for k in ("lat", "lon", "when_iso", "tz") if k in targs})
        except Exception:
            data = whats_up(lat, lon, when)
        tool_json = json.dumps(data, default=str)
        final = ask(msgs + [first, {"role": "tool", "tool_call_id": call.get("id", ""), "content": tool_json}],
                    tools=[tool])["content"]
        grade, reason = judge(q, "Skyfield tool output (ground truth; the answer must agree with it on which "
                              f"planets are visible, where, and sun/moon state):\n{tool_json}", final, "judge-sky")
        rec.update(tool_output=data, answer=final, grade=grade, reason=reason)
        return rec

    with ThreadPoolExecutor(SLOTS) as ex:
        results = list(ex.map(one, enumerate(SKY_CASES[: args.limit or None])))
    return results, {**grade_counts(results), "tool_called": sum(r["called_tool"] for r in results),
                     "args_ok": sum(r["args_ok"] for r in results)}


def suite_speed(args):
    model = args.model
    cmd = ["/usr/bin/time", "-l", "llama-bench", "-m", model, "-p", "512", "-n", "128", "-ngl", "99", "-o", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    bench = json.loads(p.stdout)
    rss = int(re.search(r"(\d+)\s+maximum resident set size", p.stderr).group(1))  # bytes on macOS
    tps = {("prompt_tok_s" if b["n_prompt"] else "gen_tok_s"): round(b["avg_ts"], 1) for b in bench}
    summary = {"file_gb": round(os.path.getsize(model) / 1e9, 2), "peak_rss_gb": round(rss / 1e9, 2), **tps,
               "bench": "llama-bench pp512 / tg128, -ngl 99", "build": bench[0].get("build_commit")}
    if args.lora:
        summary["note"] = "llama-bench ran the base GGUF only; LoRA adds a small per-token cost"
    return bench, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["mmlu", "heldout", "beginner", "sky", "speed"])
    ap.add_argument("--tag", required=True, help="model label, e.g. base or tuned")
    ap.add_argument("--model", required=True, help="GGUF path")
    ap.add_argument("--lora", help="optional LoRA GGUF applied on top of --model")
    ap.add_argument("--limit", type=int, help="only the first N items")
    ap.add_argument("--file", help="override the heldout/beginner input jsonl (for testing)")
    args = ap.parse_args()
    out = ROOT / "out" / "eval" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    t = time.time()
    if args.suite == "speed":
        results, summary = suite_speed(args)
    else:
        server = start_server(args.model, args.lora)
        try:
            results, summary = {
                "mmlu": lambda: suite_mmlu(args),
                "heldout": lambda: suite_judged(args.file or ROOT / "data" / "final" / "test.jsonl", args, "judge-heldout"),
                "beginner": lambda: suite_judged(args.file or ROOT / "data" / "beginner_eval.jsonl", args, "judge-beginner"),
                "sky": lambda: suite_sky(args),
            }[args.suite]()
        finally:
            server.terminate()
    summary.update(model=args.model, lora=args.lora, minutes=round((time.time() - t) / 60, 1))

    with open(out / f"{args.suite}.jsonl", "w") as f:
        f.writelines(json.dumps(r, default=str) + "\n" for r in results)
    sp = out / "summary.json"
    allsum = json.loads(sp.read_text()) if sp.exists() else {}
    allsum[args.suite] = summary
    sp.write_text(json.dumps(allsum, indent=1))
    print(json.dumps({args.suite: summary}, indent=1))
    if args.suite != "speed" and args.suite != "mmlu":
        print(f"judge spend so far: ${judge_spent():.4f} of ${JUDGE_BUDGET}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        assert parse_letter("B") == "B" and parse_letter("(C) Mars") == "C" and parse_letter(" d.") is None
        assert parse_letter("The answer is D.") == "D" and parse_letter("I think A is right") == "A"
        assert sky_args_ok({"lat": 23.0, "lon": 72.6, "when_iso": "2026-12-13T14:30:00Z"}, 23.03, 72.58,
                           "2026-12-13T20:00:00+05:30")
        assert not sky_args_ok({"lat": 23.0, "lon": 72.6, "when_iso": "2026-12-13T20:00:00Z"}, 23.03, 72.58,
                               "2026-12-13T20:00:00+05:30")
        assert sky_args_ok({"lat": 23.0, "lon": 72.6, "when_iso": "2026-12-13T20:30"}, 23.03, 72.58,
                           "2026-12-13T20:00:00+05:30")
        assert not sky_args_ok({"lat": 23.0, "lon": 72.6}, 23.03, 72.58, "2026-12-13T20:00:00+05:30")
        assert not sky_args_ok({"lat": "x"}, 1, 1, "2026-12-13T20:00:00+05:30")
        print("selftest OK")
    else:
        main()
