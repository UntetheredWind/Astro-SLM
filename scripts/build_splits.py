"""data/qa_raw.jsonl (+ data/sky_examples.jsonl if present) -> data/final/{train,valid,test}.jsonl.

Q&A is split by source document, so no test question shares an article with train.
Sky-tool examples (owned by sky/) are merged 90/5/5 as-is; they must already follow the data contract.
  uv run scripts/build_splits.py
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from generate_qa import beginner_holdout, load_docs

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
N_TEST, N_VALID = 300, 200
STOP = set("a an the of in on at to is are was were be by for and or what why how does do did which who when where "
           "it its this that with from as can about".split())


def qkey(q: str) -> frozenset:
    # ponytail: exact match on content-word sets, catches reworded duplicates only; MinHash if paraphrases slip through
    return frozenset(w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in STOP)


def main():
    system = (DATA / "system_prompt.txt").read_text().strip()
    holdout = beginner_holdout(load_docs())  # docs behind data/beginner_eval.jsonl never enter any split
    by_doc, seen, dupes = defaultdict(list), set(), 0
    for line in (DATA / "qa_raw.jsonl").read_text().splitlines():
        c = json.loads(line)
        if c["doc_id"] in holdout or "astrolog" in c["title"].lower():  # deepcat:Constellations drags in star signs
            continue
        for p in c["pairs"]:
            k = qkey(p["question"])
            if k in seen:
                dupes += 1
                continue
            seen.add(k)
            by_doc[c["doc_id"]].append({
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": p["question"]},
                             {"role": "assistant", "content": p["answer"]}],
                "tools": None, "category": p["category"], "source_url": c["source_url"], "license": c["license"]})

    docs = sorted(by_doc)
    random.Random(0).shuffle(docs)
    splits, doc_split = {"test": [], "valid": [], "train": []}, {}
    for d in docs:
        name = "test" if len(splits["test"]) < N_TEST else "valid" if len(splits["valid"]) < N_VALID else "train"
        splits[name] += by_doc[d]
        doc_split[d] = name

    sky = DATA / "sky_examples.jsonl"  # hook: written by the sky/ implementer
    if sky.exists():
        ex = [json.loads(l) for l in sky.read_text().splitlines() if l.strip()]
        random.Random(1).shuffle(ex)
        a, b = int(len(ex) * 0.05), int(len(ex) * 0.10)
        splits["test"] += ex[:a]
        splits["valid"] += ex[a:b]
        splits["train"] += ex[b:]
    else:
        print("note: data/sky_examples.jsonl not found, splits have no sky_tool examples yet; re-run when it lands")

    # Self-check: a source document never appears in two splits.
    urls = {n: {r["source_url"] for r in rows if r["category"] != "sky_tool"} for n, rows in splits.items()}
    assert not (urls["train"] & urls["test"]) and not (urls["train"] & urls["valid"]) and not (urls["valid"] & urls["test"])

    (DATA / "final").mkdir(exist_ok=True)
    for name, rows in splits.items():
        random.Random(2).shuffle(rows)
        (DATA / "final" / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        cats = Counter(r["category"] for r in rows)
        print(f"{name}: {len(rows)}  " + "  ".join(f"{k}={v}" for k, v in sorted(cats.items())))
    print(f"dropped {dupes} near-duplicate questions; {len(docs)} source docs")


if __name__ == "__main__":
    main()
