"""uv run scripts/test_generate_qa.py — checks chunking and teacher-reply parsing (no network)."""
from generate_qa import chunks, parse_pairs

c = chunks("\n".join(["x" * 1000] * 10), 2)
assert len(c) == 2 and all(len(x) <= 3600 for x in c), [len(x) for x in c]
assert chunks("short text", 1) == ["short text\n"]

reply = """```json
{"pairs": [
 {"question": "Why is Mars red?", "answer": "Iron oxide dust covers the surface of Mars and makes it look red.", "category": "planets"},
 {"question": "What does the text say about Mars?", "answer": "It says many things about Mars, enough words to pass.", "category": "planets"},
 {"question": "How big is Olympus Mons?", "answer": "Olympus Mons is the largest known volcano in the Solar System.", "category": "bogus"}
]}
```"""
assert [p["category"] for p in parse_pairs(reply, "stars")] == ["planets", "stars"]  # leak dropped, bad cat -> hint
assert parse_pairs('{"pairs": []}', None) == []
print("ok")
