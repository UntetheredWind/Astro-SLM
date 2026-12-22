"""uv run app/test_serve.py   (no model needed)"""
import json

import serve
from serve import answer, find_place, home_place, recent, route, run_tool, wiki_context, wiki_query

# the model's real guess for Udaipur was 200 km off; the table fixes it, and picks the big Udaipur of three
assert find_place("Is Saturn visible from Udaipur at 9 pm?", 25.2, 75.6)[1:3] == (24.586, 73.713)
assert find_place("Compare Mumbai and Pune", 18.52, 73.86)[0] == "Pune, India"
assert find_place("Is the Moon up over Mars?", 22.57, 88.36) is None  # towns named Moon or Mars are far away
assert find_place("I'm in New York, USA", 40.71, -74.01)[0] == "New York City, United States"
assert find_place("What about Shantiniketan?", 23.68, 87.68) is None

sky, place = run_tool('{"lat": 25.2, "lon": 75.6, "tz": "Asia/Kolkata", "when_iso": "2026-12-20T21:00"}', "from Udaipur")
assert place == "Udaipur, India" and sky["location"]["lat"] == 24.586
assert sky["moon"]["next_full_moon"] == "2026-12-24" and sky["local_time"] == "2026-12-20 21:00", sky["moon"]
here = home_place({"lat": 22.72222, "lon": 88.48111})  # rounded to about 1 km, named after the nearest town
assert here[1:] == (22.72, 88.48, "Asia/Kolkata") and here[0].startswith("Near "), here
assert home_place()[0] == "Kolkata, India"
assert run_tool('{"lat": 22.72, "lon": 88.48}', "What's up tonight?", "", here)[1] == here[0]
assert run_tool('{"lat": 18.5, "lon": 73.8}', "Is Mars up in Pune?", "", here)[1] == "Pune, India"
for bad in ('{"lat": 999, "lon": 0}', '{"lat": 1}', "not json", '{"lat":1,"lon":1,"tz":"Mars/Base"}',
            '{"lat":1,"lon":1,"when_iso":"soon"}', '{"lat":1,"lon":1,"when_iso":"2500-01-01T00:00"}'):
    assert "error" in run_tool(bad, "")[0], bad

for kind, questions in {
    "sky": ["What's up tonight?", "When is the next full moon?", "What time does the Sun set in Pune?", "Is Mars up at 9 pm?",
            "Is Jupiter up right now?", "When does Saturn rise in Delhi?", "What is the phase of the moon today?",
            "I'm in Leh. What planets can I see on 10 February 2027 at 22:00 local time?", "Is Mars up on December 25th?", "aaj raat ko kaunse planets dikhenge?"],
    "no_dates": ["When is the next solar eclipse?", "Is there a meteor shower tonight?", "Can I see the ISS tonight?"],
    "model": ["What is a black hole?", "Why are sunsets red?", "When did Apollo 11 land?", "How many moons does Mars have?",
              "Where is the James Webb telescope right now?", "What causes an eclipse?", "When was Pluto discovered?",
              "Who walked on the Moon on 20 July 1969, and how was it done?"],
}.items():
    for q in questions:
        assert route(q) == kind, (q, route(q))

turn = [{"role": "user"}, {"role": "assistant"}, {"role": "tool"}, {"role": "assistant"}]
assert recent(turn * 9) == turn * 4 and recent([]) == []
json.dumps(sky)

# Internet switch: off means Wikipedia is never asked; on and failing falls back to the fixed reply, no crash
calls = []
def boom(question):
    calls.append(question)
    raise OSError("no network")
serve.wiki_lookup = boom
iss = [{"role": "user", "content": "Can I see the ISS tonight?"}]
off = list(answer(iss, None, False))
assert len(off) == 2 and off[-1]["fixed"] and not calls, (off, calls)
on = list(answer(iss, None, True))
assert on[0] == {"wiki_failed": "unreachable"} and on[-1]["fixed"] and len(calls) == 1, on
serve.LLAMA = "http://127.0.0.1:9"  # nothing listens there: the model step fails at once, after the Wikipedia decision
fu = [{"role": "user", "content": "Is Jupiter visible from London tomorrow at 10 pm?"},
      {"role": "assistant", "content": "Yes."}, {"role": "user", "content": "from Kolkata?"}]
try:
    list(answer(fu, None, True))
except OSError:
    pass
assert len(calls) == 1, calls  # a short sky follow-up never goes to Wikipedia
assert wiki_query("Why do stars twinkle but planets mostly don't?") == "stars twinkle planets"
assert wiki_query("What did Chandrayaan-3 find?") == "chandrayaan-3" and wiki_query("What is?") == "What is?"
ctx = wiki_context([("A", "u", "x" * 3000), ("B", "u", "short")], "Q?")
assert ctx.startswith("Wikipedia says (article: A):\n" + "x" * 1250 + "\n\n") and "(article: B):\nshort" in ctx and ctx.endswith("Question: Q?")
assert route("Detect my location and tell me whether I can see Saturn") == "sky"  # "my location" means right now
print("ok")
