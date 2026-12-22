"""Turn data/raw/*.jsonl into grounded Q&A pairs with a Qwen3 teacher on OpenRouter.

Writes one line per source chunk to data/qa_raw.jsonl (empty "pairs" = teacher skipped it), so re-runs resume.
A small set of beginner-topic docs is held out of training and used only for data/beginner_eval.jsonl.

  uv run scripts/generate_qa.py --limit 0          # dry run: chunk + cost estimate, no API calls
  uv run scripts/generate_qa.py --limit 20         # small paid test
  uv run scripts/generate_qa.py                    # full run (resumes)
  uv run scripts/generate_qa.py --beginner-eval    # build data/beginner_eval.jsonl from the held-out docs
"""
import argparse
import hashlib
import json
import random
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "qa_raw.jsonl"
EVAL_OUT = ROOT / "data" / "beginner_eval.jsonl"
MODEL = "qwen/qwen3-235b-a22b-2507"  # Qwen3-235B-A22B-Instruct-2507, Apache-2.0 weights
CATEGORIES = ["planets", "stars", "deep_sky", "missions", "cosmology", "observing", "telescopes", "astrophotography"]
BEGINNER = {"observing", "telescopes", "astrophotography"}
N_HOLDOUT_DOCS = 32  # x2 questions each, minus skips -> ~50 beginner eval items
BEGINNER_WORDS = ["telescope", "eyepiece", "binocular", "naked eye", "naked-eye", "amateur", "magnification", "aperture",
                  "mount", "exposure", "camera", "light pollution", "dark sky", "stargaz", "filter", "focal", "observer"]
CHUNK_CHARS = 3500
OUT_TOKENS_PER_PAIR = 150  # for the cost estimate only

PROMPT = """Source title: {title}
Source text:
<<<
{text}
>>>

Write {n} question-answer pairs grounded ONLY in the source text above. They will train a small astronomy assistant.
Rules:
{mix}
- Questions must stand alone: name the object or topic explicitly. Never mention "the text", "the article" or "the passage".
- Answers: 2 to 6 sentences, accurate, self-contained, friendly and plain. Never write "according to the text". Use only facts stated in the source; do not add numbers that are not in it.
- Give each pair one category from: planets, stars, deep_sky, missions, cosmology, observing, telescopes, astrophotography.
  observing = practical stargazing (when/where/how to see things, sky conditions, coordinates, eclipses, meteor showers); telescopes = how telescopes, eyepieces, mounts, binoculars and optics work or are chosen; astrophotography = imaging the sky; deep_sky = galaxies, nebulae, clusters, constellations; missions = spacecraft, space telescopes, observatories and what they did. A research result that merely used a telescope is NOT "telescopes": file it under its subject.
- If the source is not about astronomy, space or the night sky, return {{"pairs": []}}.
- If the source is mostly a bare list, a stub, a disambiguation page or references with no real explanation, return {{"pairs": []}}. Tables of physical data are fine.
Return only JSON: {{"pairs": [{{"question": "...", "answer": "...", "category": "..."}}]}}"""

MIX = """- Mix the questions: at least one factual, one explanatory ("why" or "how"), and one a curious beginner stargazer might ask.
- If the text says anything about seeing, finding, observing or photographing something (brightness, visibility, naked eye, binoculars, telescopes, cameras), make one question about that practical side."""
ARXIV_MIX = """- This is a research abstract. Ask one question about what the study found and one about why it matters or how it was done.
  Answer for an interested non-expert, explaining concepts only as far as the abstract supports. No questions about amateur observing."""

EVAL_PROMPT = """Source title: {title}
Source text:
<<<
{text}
>>>

Write 2 questions a complete beginner might ask about stargazing, telescopes or astrophotography that this text answers,
each with a short reference answer (1 to 3 sentences) using only facts from the text. Questions must stand alone and never
mention "the text". Give each a category from: observing, telescopes, astrophotography.
Prefer practical questions (choosing or using equipment, where/when/how to look, taking pictures).
If the text has nothing useful for a beginner, return {{"pairs": []}}.
Return only JSON: {{"pairs": [{{"question": "...", "answer": "...", "category": "..."}}]}}"""

BAD = re.compile(r"\b(the|this) (text|article|passage|source|abstract)\b|according to", re.I)


def load_docs() -> list[dict]:
    docs = []
    for f in sorted(RAW.glob("*.jsonl")):
        docs += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return docs


def beginner_holdout(docs: list[dict]) -> set[str]:
    """Doc ids reserved for beginner_eval.jsonl; never used for training. Deterministic."""
    # Category trees drift (deepcat pulls in biographies, dated eclipses...), so also demand beginner vocabulary.
    beg = sorted((d for d in docs if d.get("hint") in BEGINNER
                  and sum(w in d["text"][:CHUNK_CHARS].lower() for w in BEGINNER_WORDS) >= 4),
                 key=lambda d: hashlib.sha1(d["id"].encode()).hexdigest())
    return {d["id"] for d in beg[:N_HOLDOUT_DOCS]}


def chunks(text: str, max_chunks: int) -> list[str]:
    out, cur = [], ""
    for para in text.split("\n"):
        if cur and len(cur) + len(para) > CHUNK_CHARS:
            out.append(cur)
            if len(out) == max_chunks:
                return out
            cur = ""
        cur += para[:CHUNK_CHARS] + "\n"
    return out + [cur] if cur.strip() and len(out) < max_chunks else out


def parse_pairs(raw: str, fallback_cat: str | None, allowed=CATEGORIES) -> list[dict]:
    """Pull {"pairs":[...]} out of the reply; drop malformed or 'according to the text' pairs. Raises on bad JSON."""
    m = re.search(r"\{.*\}", raw, re.S)
    data = json.loads(m.group(0) if m else raw)
    good = []
    for p in data.get("pairs", []):
        q, a, c = (str(p.get(k, "")).strip() for k in ("question", "answer", "category"))
        c = c if c in allowed else fallback_cat
        if len(q) >= 10 and len(a) >= 40 and c in allowed and not BAD.search(q + " " + a):
            good.append({"question": q, "answer": a, "category": c})
    return good


def ask(prompt: str, tag: str) -> str:
    return llm.chat(MODEL, [{"role": "system", "content": "You write training data for an astronomy assistant. Reply with JSON only."},
                            {"role": "user", "content": prompt}], tag=tag, temperature=0.7, max_tokens=1500)


def price() -> tuple[float, float]:
    req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"User-Agent": "astro-slm"})
    for m in json.load(urllib.request.urlopen(req, timeout=30))["data"]:
        if m["id"] == MODEL:
            return float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])
    raise SystemExit(f"{MODEL} not listed on OpenRouter any more; pick another Qwen3 model")


def check_cost_logged():
    last = json.loads(llm.LEDGER.read_text().splitlines()[-1])
    if last["cost"] <= 0 and last["out"] > 0:
        raise SystemExit("OpenRouter reply had no usage.cost: the $ cap would not work. Stop and fix llm.py.")
    print(f"probe call ok: {last['in']} in / {last['out']} out tokens, ${last['cost']:.5f}")


def build_jobs(docs, holdout, chunks_per_doc):
    jobs = []
    for d in docs:
        if d["id"] in holdout:
            continue
        arxiv = d["id"].startswith("arxiv:")
        n = 2 if arxiv else 4 if d.get("hint") in BEGINNER else 3
        # arXiv: one abstract. NSSDCA: 26 dense fact sheets, use them all. Beginner topics: one extra chunk.
        max_chunks = 1 if arxiv else 4 if d["id"].startswith("nssdc:") else chunks_per_doc + (d.get("hint") in BEGINNER)
        for i, c in enumerate(chunks(d["text"], max_chunks)):
            jobs.append({"chunk_id": f"{d['id']}#{i}", "doc_id": d["id"], "title": d["title"],
                         "source_url": d["source_url"], "license": d["license"], "hint": d.get("hint"),
                         "prompt": PROMPT.format(title=d["title"], text=c.strip(), n=n, mix=ARXIV_MIX if arxiv else MIX),
                         "n": n})
    return jobs


def estimate(jobs, p_in, p_out) -> float:
    return sum(len(j["prompt"]) / 4 * p_in + j["n"] * OUT_TOKENS_PER_PAIR * p_out for j in jobs)


def run_qa(args):
    docs = load_docs()
    holdout = beginner_holdout(docs)
    jobs = build_jobs(docs, holdout, args.chunks_per_doc)
    done = {json.loads(l)["chunk_id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    todo = [j for j in jobs if j["chunk_id"] not in done]
    # Beginner topics first so a budget trim never cuts them.
    random.Random(0).shuffle(todo)
    todo.sort(key=lambda j: j["hint"] not in BEGINNER)
    p_in, p_out = price()
    est = estimate(todo, p_in, p_out)
    print(f"{len(docs)} docs ({len(holdout)} held out for beginner eval), {len(jobs)} chunks, {len(done)} done, "
          f"{len(todo)} to do. {MODEL} ${p_in*1e6:.3f}/M in, ${p_out*1e6:.3f}/M out -> est ${est:.2f}")
    if est > args.budget:
        keep = int(len(todo) * args.budget / est)
        print(f"estimate over ${args.budget}: trimming to {keep} chunks")
        todo = todo[:keep]
    if args.limit is not None:
        todo = todo[:args.limit]
    if not todo:
        print("nothing to do")
        return
    stop_at = llm.spent() + args.budget
    lock = threading.Lock()

    def work(j):
        if llm.spent() >= stop_at:
            return j, None
        for _ in range(2):  # one retry on unparseable JSON
            try:
                return j, parse_pairs(ask(j["prompt"], "qa-gen"), j["hint"])
            except (json.JSONDecodeError, AttributeError, TypeError):
                continue
        return j, None

    def save(j, pairs):
        rec = {k: j[k] for k in ("chunk_id", "doc_id", "title", "source_url", "license", "hint")} | {"pairs": pairs}
        with lock, OUT.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    j, pairs = work(todo[0])  # probe: proves the key works and that usage.cost is reported
    check_cost_logged()
    if pairs is not None:
        save(j, pairs)
    n_ok = n_pairs = n_fail = 0
    with ThreadPoolExecutor(args.threads) as ex:
        futs = [ex.submit(work, j) for j in todo[1:]]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                j, pairs = fut.result()
            except llm.BudgetExceeded as e:
                print(e)
                break
            except Exception as e:  # network error after retries: leave undone, next run retries
                n_fail += 1
                print(f"  fail: {e}")
                continue
            if pairs is None:
                n_fail += 1
                continue
            save(j, pairs)
            n_ok += 1
            n_pairs += len(pairs)
            if i % 100 == 0:
                print(f"  {i}/{len(futs)}  pairs {n_pairs}  spent ${llm.spent():.3f}", flush=True)
    print(f"done: {n_ok} chunks, {n_pairs} pairs, {n_fail} failed/unfinished. Total spent ${llm.spent():.3f}")


def run_eval(args):
    docs = load_docs()
    holdout = beginner_holdout(docs)
    items = []
    for d in docs:
        if d["id"] not in holdout:
            continue
        text = chunks(d["text"], 1)[0]
        try:
            pairs = parse_pairs(ask(EVAL_PROMPT.format(title=d["title"], text=text), "beginner-eval"), d["hint"],
                                allowed=sorted(BEGINNER))
        except (json.JSONDecodeError, AttributeError, TypeError):
            continue
        items += [{"question": p["question"], "reference_answer": p["answer"], "category": p["category"],
                   "source_title": d["title"], "source_url": d["source_url"], "license": d["license"],
                   "needs_human_review": True} for p in pairs]
    EVAL_OUT.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    print(f"wrote {len(items)} beginner eval items from {len(holdout)} held-out docs. Total spent ${llm.spent():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="process at most N chunks (0 = dry run, no API calls)")
    ap.add_argument("--budget", type=float, default=2.0, help="max $ this run may spend")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunks-per-doc", type=int, default=1)
    ap.add_argument("--beginner-eval", action="store_true")
    a = ap.parse_args()
    run_eval(a) if a.beginner_eval else run_qa(a)
