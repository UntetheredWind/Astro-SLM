"""Markdown comparison of every model under out/eval/ (base vs tuned) plus the wrong answers.

  uv run eval/report.py [tag ...]     # default: all tags, base first; writes out/eval/report.md
"""
import json
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "out" / "eval"
METRICS = [  # (suite, key, label)
    ("mmlu", "accuracy", "MMLU astronomy accuracy"),
    ("heldout", "accuracy", "Held-out Q&A: correct"),
    ("heldout", "score", "Held-out Q&A: score (partial = 0.5)"),
    ("beginner", "accuracy", "Beginner set: correct"),
    ("beginner", "score", "Beginner set: score (partial = 0.5)"),
    ("sky", "tool_called", "Sky: tool called (of 20)"),
    ("sky", "args_ok", "Sky: sane tool args (of 20)"),
    ("sky", "accuracy", "Sky: answer matches tool"),
    ("speed", "file_gb", "File size (GB)"),
    ("speed", "peak_rss_gb", "Peak RSS in llama-bench (GB; weights are mmapped)"),
    ("speed", "prompt_tok_s", "Prompt tok/s"),
    ("speed", "gen_tok_s", "Generation tok/s"),
]


def fmt(v, key):
    if v is None:
        return "-"
    return f"{v * 100:.1f}%" if key in ("accuracy", "score") else str(v)


def main():
    tags = sys.argv[1:] or sorted((p.name for p in EVAL.iterdir() if (p / "summary.json").exists()),
                                  key=lambda t: (t != "base", t))
    sums = {t: json.loads((EVAL / t / "summary.json").read_text()) for t in tags}
    lines = ["| Metric | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for suite, key, label in METRICS:
        if any(suite in s for s in sums.values()):
            n = next((s[suite].get("n") for s in sums.values() if suite in s and s[suite].get("n")), None)
            cells = [fmt(sums[t].get(suite, {}).get(key), key) for t in tags]
            lines.append(f"| {label}{f' (n={n})' if n and key in ('accuracy', 'score') else ''} | "
                         + " | ".join(cells) + " |")

    for t in tags:
        lines += ["", f"## Wrong answers: {t}"]
        for suite in ("mmlu", "heldout", "beginner", "sky"):
            f = EVAL / t / f"{suite}.jsonl"
            if not f.exists():
                continue
            rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            bad = [r for r in rows if r.get("correct") is False or r.get("grade") == "wrong"]
            lines += ["", f"### {suite}: {len(bad)} of {len(rows)} wrong", ""]
            for r in bad:
                if suite == "mmlu":
                    lines.append(f"- {r['question'][:160]} — gold {r['gold']}, model {r['pred']} (`{r['raw'][:40]!r}`)")
                else:
                    lines.append(f"- **Q:** {r['question'][:200]}  \n  **A:** {(r.get('answer') or '')[:300]}  \n"
                                 f"  **Judge:** {r.get('reason')}")
    md = "\n".join(lines) + "\n"
    (EVAL / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
