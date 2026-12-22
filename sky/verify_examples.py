"""Filter data/sky_examples.jsonl in place: keep only rows whose final answer agrees with the tool output.

1. Rule check: per sentence, every planet/Moon named there must match the tool on visibility claims,
   compass directions, times, degrees, magnitudes; Moon phase names must match.
2. Judge: the Qwen3 teacher reads tool JSON + answer and returns {"consistent": bool, "issue": str}.
3. General (no-tool) rows with time-stamped claims ("as of 2024", "currently") are dropped.

Run: uv run python sky/verify_examples.py
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sky"), str(ROOT / "scripts")]
from make_examples import OUT, TEACHER, numbers_ok  # noqa: E402
from sky import COMPASS, PHASES  # noqa: E402

JUDGE_BUDGET = 0.10
BODIES = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Moon"]
DIR_WORD = re.compile(r"\b(north|south|east|west)((?:-?(?:north|south|east|west)){0,2})\b", re.I)
DIR_ABBR = re.compile(r"\b(NNE|NE|ENE|ESE|SE|SSE|SSW|SW|WSW|WNW|NW|NNW)\b")
TIME = re.compile(r"\b\d\d:\d\d\b")
DEG = re.compile(r"(\d+)°")
MAG = re.compile(r"magnitude (-?\d+(?:\.\d+)?)")
RISE = re.compile(r"\bris(?:e|es|ing|en)\b(?: \w+){0,3}? (?:at |by |around )?(\d\d:\d\d)")
SET = re.compile(r"\bsets?\b(?: \w+){0,3}? (?:at |by |around )?(\d\d:\d\d)")
SAYS_VISIBLE = re.compile(r"\b(?:is|are)(?: also| now| still)? visible\b|already visible|visible (?:now|right now)|"
                          r"\bcan (?:see|spot)\b|currently visible")
SAYS_ABOVE = re.compile(r"\b(?:is|are)(?: already| still)? up\b|above the horizon|in the sky (?:now|right now)|"
                        r"currently up")
FUTURE = re.compile(r"\b(?:will|later|best|rises?|rising|until|after|before|wait|morning|dawn|by \d|around \d)",
                    re.I)
NEGATION = re.compile(r"\bnot\b|n't\b|\bno\b", re.I)
SAYS_DOWN = re.compile(r"not visible|isn't visible|below the horizon|isn't up|not up|has set|already set")
DATED = re.compile(r"\bas of\b|\bcurrently\b|\bto date\b|\bso far\b(?! away)|\bat present\b|\bknown moons\b|"
                   r"\bconfirmed moons\b", re.I)


def compass_az(d: str) -> float:
    return COMPASS.index(d) * 22.5


def dirs_in(s: str) -> list[str]:
    out = [m.group(0) for m in DIR_ABBR.finditer(s)]
    for m in DIR_WORD.finditer(s):
        parts = [m.group(1)] + re.findall(r"north|south|east|west", m.group(2), re.I)
        d = "".join(p[0].upper() for p in parts)
        if d in COMPASS:
            out.append(d)
    return out


def facts(tool, name):
    """Allowed directions, times, degrees, magnitudes and up-state for one body."""
    if name == "Moon":
        m = tool["moon"]
        f = {"dirs": {m["direction"]}, "times": {m["next_rise"], m["next_set"]}, "rise": {m["next_rise"]},
             "set": {m["next_set"]}, "degs": {m["altitude_deg"]}, "mags": set(), "up": m["above_horizon"],
             "above": m["above_horizon"]}
    else:
        f = planet_facts(tool, name)
    for k in ("times", "rise", "set"):  # 'YYYY-MM-DD HH:MM' -> 'HH:MM'
        f[k] = {t[-5:] for t in f[k] if t}
    return f


def planet_facts(tool, name):
    p = next(x for x in tool["planets"] if x["name"] == name)
    f = {"dirs": {p["direction"]}, "times": {p["next_rise"], p["next_set"]}, "rise": {p["next_rise"]},
         "set": {p["next_set"]}, "degs": {p["altitude_deg"]}, "mags": {p.get("magnitude")}, "up": p["visible"],
         "above": p["altitude_deg"] > 0}
    m = re.match(r"around (\d\d:\d\d), (-?\d+)° up in the (\w+)", p["best_time_tonight"])
    if m:
        f["times"].add(m.group(1))
        f["degs"].add(int(m.group(2)))
        f["dirs"].add(m.group(3))
    return f


def rule_check(answer: str, tool: dict) -> str | None:
    """Return the first problem found, or None if the answer agrees with the tool."""
    if not numbers_ok(answer, json.dumps(tool, ensure_ascii=False)):
        return "number not in tool output"
    if re.search(r"\b(\d\d:\d\d)\b[^.]{0,30}?\b\1\b", answer):
        return "same time repeated (garbled sentence)"
    low = answer.lower()
    for m in re.finditer(r"(\w+ )?(" + "|".join(PHASES) + r")", low):
        if m.group(2) != tool["moon"]["phase"] and m.group(1) not in ("mostly ", "nearly ", "almost "):
            return f"phase '{m.group(2)}' vs {tool['moon']['phase']}"
    sun = tool["sun"]
    context_times = {tool["local_time"][-5:]} | {s[-5:] for s in (sun["next_sunset"], sun["next_sunrise"]) if s}
    prev = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", answer):
        named = [b for b in BODIES if re.search(rf"\b{b}\b", sent, re.I)]
        if not named and re.match(r"(it|it's|it’s)\b", sent, re.I):
            named = prev  # "It sets at 08:35" refers to the last body named
        if not named:
            continue
        prev = named
        fs = [facts(tool, b) for b in named]
        dirs = set().union(*(f["dirs"] for f in fs))
        for d in dirs_in(sent):
            if all(min(abs(compass_az(d) - compass_az(a)), 360 - abs(compass_az(d) - compass_az(a))) > 45
                   for a in dirs):
                return f"{named}: direction {d} vs {sorted(dirs)}"
        times = set().union(*(f["times"] for f in fs)) | context_times
        for t in TIME.findall(sent):
            if t not in times:
                return f"{named}: time {t} not theirs"
        for pat, key, sun_key in ((RISE, "rise", "next_sunrise"), (SET, "set", "next_sunset")):
            for t in pat.findall(sent):
                ok = set().union(*(f[key] for f in fs)) | ({sun[sun_key][-5:]} if sun[sun_key] else set())
                if t not in ok:
                    return f"{named}: {key} time {t} vs {sorted(ok)}"
        degs = set().union(*(f["degs"] for f in fs))
        for d in DEG.findall(sent):
            if int(d) not in degs:
                return f"{named}: {d}° not theirs"
        mags = set().union(*(f["mags"] for f in fs))
        for x in MAG.findall(sent):
            if float(x) not in mags:
                return f"{named}: magnitude {x} not theirs"
        if not FUTURE.search(sent) and not NEGATION.search(sent):
            if SAYS_VISIBLE.search(sent) and not all(f["up"] for f in fs):
                return f"{named}: says visible now but tool says not"
            if SAYS_ABOVE.search(sent) and not all(f["above"] for f in fs):
                return f"{named}: says above the horizon but tool says below"
        if SAYS_DOWN.search(sent) and len(named) == 1 and fs[0]["up"]:
            return f"{named}: says not visible/down but tool says visible"
    return None


JUDGE_SYS = ("You check an astronomy answer against JSON from a sky tool. How to read the JSON: local_time is "
             "now. 'visible', altitude_deg and direction describe right now only; visible=false does NOT mean "
             "the object can't be seen later. best_time_tonight is when it is best seen later tonight, with its "
             "altitude and direction then; that time may be after midnight or before sunrise. next_rise and "
             "next_set may fall on the next calendar day. A claim like 'best seen around 05:20, 39 degrees up in "
             "the ESE' is correct if best_time_tonight says so. Mark the answer inconsistent only if a claim "
             "clearly contradicts the JSON: wrong object, wrong time for that object, wrong direction, says "
             "visible now when visible is false, wrong phase or brightness. Ignore style and vagueness. "
             'Reply with ONLY compact JSON: {"consistent": true|false, "issue": "<= 15 words"}')
CACHE = Path(__file__).resolve().parent / "judge_cache.jsonl"  # answer hash -> verdict, so reruns cost nothing
_cache = {}


def judge_spent() -> float:
    from llm import LEDGER
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(l)["cost"] for l in LEDGER.read_text().splitlines() if '"sky-judge"' in l)


def judge(row):
    from llm import chat
    key = hashlib.sha1((row["messages"][3]["content"] + row["messages"][-1]["content"]).encode()).hexdigest()
    if key in _cache:
        return _cache[key]
    if judge_spent() >= JUDGE_BUDGET:  # cumulative over all runs
        return False, "judge budget reached"
    try:
        out = chat(TEACHER, [{"role": "system", "content": JUDGE_SYS},
                             {"role": "user", "content": f"Tool JSON: {row['messages'][3]['content']}\n\n"
                                                         f"Answer: {row['messages'][-1]['content']}"}],
                   tag="sky-judge", max_tokens=200, temperature=0)
        v = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
        verdict = bool(v["consistent"]), v.get("issue", "")
    except Exception as e:  # bad JSON or failed call -> drop, not cached
        return False, f"judge error: {e}"
    _cache[key] = verdict
    with CACHE.open("a") as f:
        f.write(json.dumps({"key": key, "verdict": verdict}) + "\n")
    return verdict


def main():
    if CACHE.exists():
        _cache.update((d["key"], tuple(d["verdict"])) for d in map(json.loads, CACHE.open()))
    rows = [json.loads(l) for l in OUT.open()]
    sky = [r for r in rows if r["category"] == "sky_tool"]
    general = [r for r in rows if r["category"] != "sky_tool"]

    rule_pass = []
    for r in sky:
        why = rule_check(r["messages"][-1]["content"], json.loads(r["messages"][3]["content"]))
        if why:
            print("RULE DROP:", r["messages"][1]["content"], "->", why)
        else:
            rule_pass.append(r)
    with ThreadPoolExecutor(8) as ex:
        verdicts = list(ex.map(judge, rule_pass))
    judged = []
    for r, (ok, issue) in zip(rule_pass, verdicts):
        if ok:
            judged.append(r)
        else:
            print("JUDGE DROP:", r["messages"][1]["content"], "->", issue)
    general_ok = [r for r in general if not DATED.search(r["messages"][-1]["content"])]
    for r in general:
        if r not in general_ok:
            print("DATED DROP:", r["messages"][1]["content"])

    keep = set(map(id, judged + general_ok))
    final = [r for r in rows if id(r) in keep]  # keep original order
    with OUT.open("w") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"sky: {len(sky)} in, rule check dropped {len(sky) - len(rule_pass)}, "
          f"judge dropped {len(rule_pass) - len(judged)}, kept {len(judged)}")
    print(f"general: {len(general)} in, dated dropped {len(general) - len(general_ok)}, kept {len(general_ok)}")
    print(f"final rows: {len(final)}; judge spend so far ${judge_spent():.4f} (cap ${JUDGE_BUDGET})")


if __name__ == "__main__":
    # Warsaw case from the first run: Saturn is 8° up in the E and not visible yet; answer claims it is.
    warsaw = {"local_time": "2027-09-13 21:00", "sun": {"next_sunset": "2027-09-14 18:54",
              "next_sunrise": "2027-09-14 06:08"},
              "moon": {"phase": "waxing gibbous", "illumination_pct": 96, "altitude_deg": 21, "direction": "SSE",
                       "above_horizon": True, "next_rise": "2027-09-14 18:10", "next_set": "2027-09-14 04:19"},
              "planets": [{"name": n, "altitude_deg": 8, "direction": "E", "visible": False, "magnitude": 0.3,
                           "next_rise": "2027-09-14 20:01", "next_set": "2027-09-14 09:31",
                           "best_time_tonight": "around 02:50, 46° up in the S"} for n in ["Saturn"]]}
    for n in ["Mercury", "Venus", "Mars", "Jupiter"]:
        warsaw["planets"].append({**warsaw["planets"][0], "name": n, "best_time_tonight": "not well placed tonight"})
    bad = "At 21:00 you can see Saturn, which is already visible low in the south, shining at magnitude 0.3."
    good = "Saturn is best seen around 02:50, 46° up in the south, at magnitude 0.3. It sets at 09:31."
    assert rule_check(bad, warsaw), "Warsaw false-visibility claim must fail"
    assert rule_check(good, warsaw) is None, rule_check(good, warsaw)
    assert rule_check("The Moon rises at 02:50.", warsaw)  # Saturn's time, not the Moon's
    assert rule_check("Saturn is 8° up in the west.", warsaw)  # wrong direction
    assert rule_check("Saturn is best around 02:50, when it will be 02:50, 46° up.", warsaw)  # garbled
    main()
