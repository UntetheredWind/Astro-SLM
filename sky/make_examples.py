"""Build data/sky_examples.jsonl: tool-calling examples for whats_up, in the same chat format as data/final.

With OPENROUTER_API_KEY in astro-slm/.env, the Qwen3 teacher writes the final sky answers (any answer
using a number not in the tool output is dropped) plus ~10% general questions answered without the tool.
Without the key, sky answers come from templates and the general questions are skipped.

Run: uv run python sky/make_examples.py
"""
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sky"), str(ROOT / "scripts")]
from sky import TOOL_SCHEMA, whats_up  # noqa: E402

OUT = ROOT / "data" / "sky_examples.jsonl"
N_TOOL, N_GENERAL = 470, 50
TEACHER = "qwen/qwen3-235b-a22b-2507"  # Apache-2.0 open weights
LICENSE = "CC BY-SA 4.0"
FALLBACK_SYSTEM = ("You are AstroSLM, a friendly astronomy assistant for beginners. Answer clearly and "
                   "accurately. For questions about what is in the sky at a place and time, call the "
                   "whats_up tool and explain its result; never invent positions or times.")
SP = ROOT / "data" / "system_prompt.txt"
SYSTEM = SP.read_text().strip() if SP.exists() else FALLBACK_SYSTEM

# (name, lat, lon, IANA tz)
CITIES = [
    ("Kolkata", 22.57, 88.36, "Asia/Kolkata"), ("Mumbai", 19.08, 72.88, "Asia/Kolkata"),
    ("Delhi", 28.61, 77.21, "Asia/Kolkata"), ("Bengaluru", 12.97, 77.59, "Asia/Kolkata"),
    ("Chennai", 13.08, 80.27, "Asia/Kolkata"), ("Hyderabad", 17.39, 78.49, "Asia/Kolkata"),
    ("Pune", 18.52, 73.86, "Asia/Kolkata"), ("Ahmedabad", 23.02, 72.57, "Asia/Kolkata"),
    ("Jaipur", 26.91, 75.79, "Asia/Kolkata"), ("Lucknow", 26.85, 80.95, "Asia/Kolkata"),
    ("Kanpur", 26.45, 80.33, "Asia/Kolkata"), ("Nagpur", 21.15, 79.09, "Asia/Kolkata"),
    ("Indore", 22.72, 75.86, "Asia/Kolkata"), ("Bhopal", 23.26, 77.41, "Asia/Kolkata"),
    ("Patna", 25.59, 85.14, "Asia/Kolkata"), ("Surat", 21.17, 72.83, "Asia/Kolkata"),
    ("Vadodara", 22.31, 73.18, "Asia/Kolkata"), ("Ludhiana", 30.90, 75.86, "Asia/Kolkata"),
    ("Chandigarh", 30.73, 76.78, "Asia/Kolkata"), ("Amritsar", 31.63, 74.87, "Asia/Kolkata"),
    ("Dehradun", 30.32, 78.03, "Asia/Kolkata"), ("Shimla", 31.10, 77.17, "Asia/Kolkata"),
    ("Srinagar", 34.08, 74.80, "Asia/Kolkata"), ("Leh", 34.15, 77.58, "Asia/Kolkata"),
    ("Hanle", 32.78, 78.96, "Asia/Kolkata"), ("Guwahati", 26.14, 91.74, "Asia/Kolkata"),
    ("Shillong", 25.58, 91.89, "Asia/Kolkata"), ("Gangtok", 27.33, 88.61, "Asia/Kolkata"),
    ("Darjeeling", 27.04, 88.26, "Asia/Kolkata"), ("Bhubaneswar", 20.30, 85.82, "Asia/Kolkata"),
    ("Ranchi", 23.34, 85.31, "Asia/Kolkata"), ("Raipur", 21.25, 81.63, "Asia/Kolkata"),
    ("Varanasi", 25.32, 82.97, "Asia/Kolkata"), ("Agra", 27.18, 78.01, "Asia/Kolkata"),
    ("Visakhapatnam", 17.69, 83.22, "Asia/Kolkata"), ("Vijayawada", 16.51, 80.65, "Asia/Kolkata"),
    ("Coimbatore", 11.02, 76.96, "Asia/Kolkata"), ("Madurai", 9.93, 78.12, "Asia/Kolkata"),
    ("Kochi", 9.93, 76.27, "Asia/Kolkata"), ("Thiruvananthapuram", 8.52, 76.94, "Asia/Kolkata"),
    ("Mysuru", 12.30, 76.64, "Asia/Kolkata"), ("Mangaluru", 12.91, 74.86, "Asia/Kolkata"),
    ("Goa", 15.49, 73.83, "Asia/Kolkata"), ("Udaipur", 24.59, 73.71, "Asia/Kolkata"),
    ("Jodhpur", 26.24, 73.02, "Asia/Kolkata"), ("Jaisalmer", 26.92, 70.91, "Asia/Kolkata"),
    ("Mount Abu", 24.59, 72.71, "Asia/Kolkata"), ("Ooty", 11.41, 76.70, "Asia/Kolkata"),
    ("Kodaikanal", 10.24, 77.49, "Asia/Kolkata"), ("Port Blair", 11.62, 92.73, "Asia/Kolkata"),
    ("Siliguri", 26.73, 88.40, "Asia/Kolkata"), ("Durgapur", 23.52, 87.31, "Asia/Kolkata"),
    ("Kharagpur", 22.35, 87.23, "Asia/Kolkata"), ("Nashik", 20.00, 73.79, "Asia/Kolkata"),
    ("Aurangabad", 19.88, 75.34, "Asia/Kolkata"), ("Imphal", 24.82, 93.94, "Asia/Kolkata"),
    ("Kathmandu", 27.72, 85.32, "Asia/Kathmandu"), ("Dhaka", 23.81, 90.41, "Asia/Dhaka"),
    ("Colombo", 6.93, 79.86, "Asia/Colombo"), ("Karachi", 24.86, 67.01, "Asia/Karachi"),
    ("Lahore", 31.55, 74.34, "Asia/Karachi"), ("Thimphu", 27.47, 89.64, "Asia/Thimphu"),
    ("Dubai", 25.20, 55.27, "Asia/Dubai"), ("Riyadh", 24.71, 46.68, "Asia/Riyadh"),
    ("Tehran", 35.69, 51.39, "Asia/Tehran"), ("Istanbul", 41.01, 28.98, "Europe/Istanbul"),
    ("Doha", 25.29, 51.53, "Asia/Qatar"), ("Muscat", 23.59, 58.41, "Asia/Muscat"),
    ("Singapore", 1.35, 103.82, "Asia/Singapore"), ("Kuala Lumpur", 3.14, 101.69, "Asia/Kuala_Lumpur"),
    ("Bangkok", 13.76, 100.50, "Asia/Bangkok"), ("Jakarta", -6.21, 106.85, "Asia/Jakarta"),
    ("Manila", 14.60, 120.98, "Asia/Manila"), ("Hanoi", 21.03, 105.85, "Asia/Ho_Chi_Minh"),
    ("Hong Kong", 22.32, 114.17, "Asia/Hong_Kong"), ("Shanghai", 31.23, 121.47, "Asia/Shanghai"),
    ("Beijing", 39.90, 116.41, "Asia/Shanghai"), ("Seoul", 37.57, 126.98, "Asia/Seoul"),
    ("Tokyo", 35.68, 139.69, "Asia/Tokyo"), ("Sapporo", 43.06, 141.35, "Asia/Tokyo"),
    ("Taipei", 25.03, 121.57, "Asia/Taipei"), ("Ulaanbaatar", 47.89, 106.91, "Asia/Ulaanbaatar"),
    ("Almaty", 43.24, 76.89, "Asia/Almaty"), ("Tashkent", 41.30, 69.24, "Asia/Tashkent"),
    ("London", 51.51, -0.13, "Europe/London"), ("Edinburgh", 55.95, -3.19, "Europe/London"),
    ("Dublin", 53.35, -6.26, "Europe/Dublin"), ("Paris", 48.86, 2.35, "Europe/Paris"),
    ("Berlin", 52.52, 13.40, "Europe/Berlin"), ("Munich", 48.14, 11.58, "Europe/Berlin"),
    ("Amsterdam", 52.37, 4.90, "Europe/Amsterdam"), ("Brussels", 50.85, 4.35, "Europe/Brussels"),
    ("Zurich", 47.38, 8.54, "Europe/Zurich"), ("Vienna", 48.21, 16.37, "Europe/Vienna"),
    ("Prague", 50.08, 14.44, "Europe/Prague"), ("Warsaw", 52.23, 21.01, "Europe/Warsaw"),
    ("Rome", 41.90, 12.50, "Europe/Rome"), ("Milan", 45.46, 9.19, "Europe/Rome"),
    ("Madrid", 40.42, -3.70, "Europe/Madrid"), ("Barcelona", 41.39, 2.17, "Europe/Madrid"),
    ("La Palma", 28.76, -17.89, "Atlantic/Canary"), ("Lisbon", 38.72, -9.14, "Europe/Lisbon"),
    ("Athens", 37.98, 23.73, "Europe/Athens"), ("Stockholm", 59.33, 18.07, "Europe/Stockholm"),
    ("Oslo", 59.91, 10.75, "Europe/Oslo"), ("Tromsø", 69.65, 18.96, "Europe/Oslo"),
    ("Helsinki", 60.17, 24.94, "Europe/Helsinki"), ("Copenhagen", 55.68, 12.57, "Europe/Copenhagen"),
    ("Reykjavik", 64.15, -21.94, "Atlantic/Reykjavik"), ("Moscow", 55.76, 37.62, "Europe/Moscow"),
    ("Kyiv", 50.45, 30.52, "Europe/Kyiv"), ("Budapest", 47.50, 19.04, "Europe/Budapest"),
    ("Bucharest", 44.43, 26.10, "Europe/Bucharest"), ("Cairo", 30.04, 31.24, "Africa/Cairo"),
    ("Nairobi", -1.29, 36.82, "Africa/Nairobi"), ("Lagos", 6.52, 3.38, "Africa/Lagos"),
    ("Accra", 5.60, -0.19, "Africa/Accra"), ("Addis Ababa", 9.03, 38.74, "Africa/Addis_Ababa"),
    ("Johannesburg", -26.20, 28.05, "Africa/Johannesburg"), ("Cape Town", -33.92, 18.42, "Africa/Johannesburg"),
    ("Sutherland", -32.38, 20.81, "Africa/Johannesburg"), ("Casablanca", 33.57, -7.59, "Africa/Casablanca"),
    ("New York", 40.71, -74.01, "America/New_York"), ("Boston", 42.36, -71.06, "America/New_York"),
    ("Washington DC", 38.91, -77.04, "America/New_York"), ("Miami", 25.76, -80.19, "America/New_York"),
    ("Chicago", 41.88, -87.63, "America/Chicago"), ("Houston", 29.76, -95.37, "America/Chicago"),
    ("Denver", 39.74, -104.99, "America/Denver"), ("Phoenix", 33.45, -112.07, "America/Phoenix"),
    ("Tucson", 32.22, -110.97, "America/Phoenix"), ("Los Angeles", 34.05, -118.24, "America/Los_Angeles"),
    ("San Francisco", 37.77, -122.42, "America/Los_Angeles"), ("Seattle", 47.61, -122.33, "America/Los_Angeles"),
    ("Anchorage", 61.22, -149.90, "America/Anchorage"), ("Honolulu", 21.31, -157.86, "Pacific/Honolulu"),
    ("Toronto", 43.65, -79.38, "America/Toronto"), ("Montreal", 45.50, -73.57, "America/Toronto"),
    ("Vancouver", 49.28, -123.12, "America/Vancouver"), ("Mexico City", 19.43, -99.13, "America/Mexico_City"),
    ("Havana", 23.11, -82.37, "America/Havana"), ("Bogotá", 4.71, -74.07, "America/Bogota"),
    ("Lima", -12.05, -77.04, "America/Lima"), ("Quito", -0.18, -78.47, "America/Guayaquil"),
    ("Santiago", -33.45, -70.67, "America/Santiago"), ("San Pedro de Atacama", -22.91, -68.20, "America/Santiago"),
    ("Buenos Aires", -34.60, -58.38, "America/Argentina/Buenos_Aires"), ("São Paulo", -23.55, -46.63, "America/Sao_Paulo"),
    ("Rio de Janeiro", -22.91, -43.17, "America/Sao_Paulo"), ("Sydney", -33.87, 151.21, "Australia/Sydney"),
    ("Melbourne", -37.81, 144.96, "Australia/Melbourne"), ("Perth", -31.95, 115.86, "Australia/Perth"),
    ("Brisbane", -27.47, 153.03, "Australia/Brisbane"), ("Alice Springs", -23.70, 133.88, "Australia/Darwin"),
    ("Auckland", -36.85, 174.76, "Pacific/Auckland"), ("Lake Tekapo", -44.00, 170.48, "Pacific/Auckland"),
]

PLANET_NAMES = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn"]
DIR_WORDS = dict(zip(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split(),
    ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast",
     "south-southeast", "south", "south-southwest", "southwest", "west-southwest", "west",
     "west-northwest", "northwest", "north-northwest"]))

Q_TONIGHT = ["What can I see tonight from {c}?", "what's up in the sky tonight in {c}?",
             "Any planets visible tonight from {c}?", "I'm in {c}. What should I look at in the sky tonight?",
             "going outside in {c} with binoculars tonight, what's worth looking at?",
             "Which planets are out right now over {c}?", "what's in the night sky over {c} right now",
             "Beginner here in {c} - anything bright in the sky tonight?"]
Q_PLANET_NOW = ["Is {p} up right now in {c}?", "can I see {p} from {c} right now?",
                "Where is {p} in the sky right now? I'm in {c}.", "is {p} visible tonight from {c}?",
                "I want to show my kid {p} tonight. We're in {c}. Is it up?", "where do I look for {p} from {c}?"]
Q_WEEKEND = ["Best planet to look at this weekend from {c}?", "what's the best thing to point my new telescope "
             "at this weekend? I'm in {c}", "Which planet is easiest to spot this week from {c}?",
             "planning a stargazing night near {c} this weekend, which planets will be up?"]
Q_MOON = ["Will the Moon spoil stargazing tonight in {c}?", "what phase is the moon tonight in {c}?",
          "When does the moon rise tonight in {c}?", "Is the moon up right now in {c}? How bright is it?"]
Q_AT_TIME = ["What planets can I see from {c} at {t} on {d}?", "I'll be in {c} on {d}. What's in the sky at {t}?",
             "Is {p} visible from {c} on {d} at {t}?", "where will {p} be at {t} on {d}, seen from {c}?",
             "Planning an observing session in {c} on {d} around {t}. What's up?"]

GENERAL = [  # (category, question) -- answered by the teacher without calling the tool
    ("planets", "Why does Venus look so bright?"), ("planets", "Why is Mars red?"),
    ("planets", "How many moons does Jupiter have?"), ("planets", "What are Saturn's rings made of?"),
    ("planets", "Why can't I ever see Mercury at midnight?"), ("planets", "What is the Great Red Spot?"),
    ("planets", "What does 'opposition' mean for a planet?"), ("planets", "Why do planets not twinkle like stars?"),
    ("stars", "What's the difference between a star and a planet in the sky?"),
    ("stars", "Why do stars have different colours?"), ("stars", "What is the North Star and how do I find it?"),
    ("stars", "What is a light-year?"), ("stars", "How far away is the nearest star?"),
    ("stars", "What is apparent magnitude?"), ("stars", "What is a constellation?"),
    ("deep_sky", "What is the Andromeda Galaxy?"), ("deep_sky", "What is a nebula?"),
    ("deep_sky", "What is the Orion Nebula and can I see it without a telescope?"),
    ("deep_sky", "What is a globular cluster?"), ("deep_sky", "What are the Pleiades?"),
    ("missions", "What does the James Webb Space Telescope do?"), ("missions", "What was the Chandrayaan-3 mission?"),
    ("missions", "What is Aditya-L1 studying?"), ("missions", "What did the Voyager probes discover?"),
    ("missions", "What is the Hubble Space Telescope?"), ("missions", "What was the Mars Orbiter Mission (Mangalyaan)?"),
    ("cosmology", "What is the Big Bang?"), ("cosmology", "What is dark matter?"),
    ("cosmology", "What is the cosmic microwave background?"), ("cosmology", "Is the universe expanding?"),
    ("cosmology", "What is a black hole?"),
    ("observing", "Why does the Moon look bigger near the horizon?"),
    ("observing", "What is light pollution and how do I avoid it?"),
    ("observing", "How long do my eyes take to adapt to the dark?"),
    ("observing", "What causes the phases of the Moon?"), ("observing", "What is a meteor shower?"),
    ("observing", "Why should I use a red torch when stargazing?"),
    ("telescopes", "Refractor or reflector: which telescope is better for a beginner?"),
    ("telescopes", "What does aperture mean on a telescope?"), ("telescopes", "What is a Dobsonian telescope?"),
    ("telescopes", "How do I work out the magnification of my telescope?"),
    ("telescopes", "Are binoculars good for astronomy?"), ("telescopes", "What is an equatorial mount?"),
    ("telescopes", "Why does my telescope show things upside down?"),
    ("astrophotography", "Can I photograph the Moon with my phone?"),
    ("astrophotography", "What is the 500 rule in astrophotography?"),
    ("astrophotography", "What camera settings should I use for the Milky Way?"),
    ("astrophotography", "What is image stacking?"), ("astrophotography", "Do I need a tracking mount for astrophotography?"),
    ("astrophotography", "What is a star tracker?"),
]


def hm(stamp: str | None) -> str | None:
    return stamp[-5:] if stamp else None


def where(p) -> str:
    return f"{p['altitude_deg']}° up in the {DIR_WORDS[p['direction']]} ({p['direction']})"


def moon_note(r) -> str:
    m = r["moon"]
    pct, phase = m["illumination_pct"], m["phase"]
    if m["above_horizon"]:
        pos = f"it's up now, {m['altitude_deg']}° high in the {DIR_WORDS[m['direction']]}"
        if m["next_set"]:
            pos += f", and sets at {hm(m['next_set'])}"
    else:
        pos = f"it's below the horizon now and rises at {hm(m['next_rise'])}" if m["next_rise"] else \
            "it stays below the horizon"
    if pct >= 60:
        tail = "Bright moonlight washes out faint stars and galaxies, but planets shine through it fine."
    elif pct <= 25:
        tail = "That's a thin Moon, so it won't brighten the sky much."
    else:
        tail = "It brightens the sky a bit while it's up."
    return f"Moon: {phase}, {pct}% lit; {pos}. {tail}"


def intro(r, city) -> str:
    s = r["sun"]
    now = hm(r["local_time"])
    if s["state"] == "day":
        tail = f" Sunset is at {hm(s['next_sunset'])}." if s["next_sunset"] else ""
        return f"It's still daytime in {city} ({now} local time).{tail}"
    if s["state"] == "dark":
        return f"It's fully dark in {city} right now ({now} local time)."
    return f"It's {s['state']} in {city} right now ({now} local time), so the sky isn't fully dark yet."


def placed(r):
    return [p for p in r["planets"] if p["best_time_tonight"].startswith("around")]


def brightest(ps):
    return min(ps, key=lambda p: p.get("magnitude", 9))


def ans_tonight(r, city, rng) -> str:
    lines = [intro(r, city)]
    up = [p for p in r["planets"] if p["visible"]]
    later = [p for p in placed(r) if not p["visible"]]
    if up:
        lines.append("Visible now: " + "; ".join(f"{p['name']}, {where(p)}" for p in up) + ".")
    if later:
        lines.append(rng.choice(["Later tonight: ", "Coming up: ", "Worth waiting for: "]) +
                     "; ".join(f"{p['name']} is best seen {p['best_time_tonight']}" for p in later) + ".")
    if up or later:
        b = brightest(up + later)
        if "magnitude" in b:
            lines.append(f"Easiest to spot: {b['name']} at magnitude {b['magnitude']} (lower means brighter).")
    else:
        lines.append("None of the bright planets are well placed tonight, so it's a night for the Moon and stars.")
    lines.append(moon_note(r))
    return "\n\n".join(lines)


def ans_planet(r, city, name, rng) -> str:
    p = next(x for x in r["planets"] if x["name"] == name)
    s = r["sun"]
    if p["visible"]:
        out = f"{rng.choice(['Yes!', 'Yes, it is.', 'Good timing: yes.'])} {name} is {where(p)}."
        if p["next_set"]:
            out += f" It sets at {hm(p['next_set'])}, so look before then."
        if "magnitude" in p:
            out += f" At magnitude {p['magnitude']} it looks like a bright, steady star."
    elif p["altitude_deg"] > 0:
        why = f"the sky is still too bright ({s['state']})" if s["state"] != "dark" else "it's too low"
        out = f"{name} is above the horizon ({where(p)}), but {why} to see it well right now."
        if p["best_time_tonight"].startswith("around"):
            out += f" Best chance: {p['best_time_tonight']}."
    else:
        out = f"Not right now: {name} is below the horizon from {city}."
        if p["next_rise"]:
            out += f" It rises at {hm(p['next_rise'])}."
        out += (f" Best time to look: {p['best_time_tonight']}." if p["best_time_tonight"].startswith("around")
                else " It isn't well placed tonight.")
    return out + "\n\n" + moon_note(r)


def ans_weekend(r, city, rng) -> str:
    ps = placed(r)
    if not ps:
        return (f"From {city}, none of the bright planets are well placed tonight, and planets change slowly, "
                "so this weekend looks similar. Try the Moon or bright star clusters instead.\n\n" + moon_note(r))
    b = brightest(ps)
    out = f"From {city}, your best bet is {b['name']}, best seen {b['best_time_tonight']}."
    if "magnitude" in b:
        out += f" It shines at magnitude {b['magnitude']}."
    others = [p for p in ps if p is not b]
    if others:
        out += " Also good: " + "; ".join(f"{p['name']}, best seen {p['best_time_tonight']}" for p in others) + "."
    out += (" These times are for tonight. Planets shift only a little from night to night, so they'll "
            "be a good guide for the weekend too.")
    return out + "\n\n" + moon_note(r)


def ans_moon(r, city, rng) -> str:
    return f"{intro(r, city)}\n\n{moon_note(r)}"


def nice_time(dt, rng) -> str:
    h12 = dt.hour % 12 or 12
    ampm = "am" if dt.hour < 12 else "pm"
    return rng.choice([f"{h12} {ampm}" if dt.minute == 0 else f"{h12}:{dt.minute:02d} {ampm}", dt.strftime("%H:%M")])


def nice_date(d, rng) -> str:
    return rng.choice([f"{d.day} {d:%B %Y}", f"{d:%B} {d.day}, {d.year}", d.isoformat()])


NUM = re.compile(r"-?\d+(?:[.:]\d+)?")


def numbers_ok(answer: str, tool_json: str) -> bool:
    """Every number in the answer must appear in the tool output."""
    return all(n in tool_json for n in NUM.findall(answer))


def tool_example(rng, i):
    city, lat, lon, tz = CITIES[i % len(CITIES)]
    day = date(2026, 1, 1) + timedelta(days=rng.randrange(3 * 365))
    kind = rng.choices(["tonight", "planet", "weekend", "moon", "at_time"], [30, 25, 12, 8, 25])[0]
    planet = rng.choice(PLANET_NAMES)
    if kind == "planet":  # "right now" can be any hour, including daytime
        hour = rng.randrange(24)
    else:
        hour = rng.choice([17, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 0, 1, 2, 4, 5])
    dt = datetime(day.year, day.month, day.day, hour, rng.choice([0, 0, 0, 15, 30, 45]))
    args = {"lat": lat, "lon": lon, "tz": tz}
    tmpl = rng.choice({"tonight": Q_TONIGHT, "planet": Q_PLANET_NOW, "weekend": Q_WEEKEND,
                       "moon": Q_MOON, "at_time": Q_AT_TIME}[kind])
    q = tmpl.format(c=city, p=planet, t=nice_time(dt, rng), d=nice_date(dt.date(), rng))
    if kind == "at_time":
        args["when_iso"] = dt.strftime("%Y-%m-%dT%H:%M")
    if rng.random() < 0.3:
        q = q.lower()
    r = whats_up(lat, lon, dt.strftime("%Y-%m-%dT%H:%M"), tz)  # no when_iso in args means "now" = dt
    if "{p}" in tmpl:
        a = ans_planet(r, city, planet, rng)
    else:
        a = {"tonight": ans_tonight, "weekend": ans_weekend, "moon": ans_moon,
             "at_time": ans_tonight}[kind](r, city, rng)
    tool_json = json.dumps(r, ensure_ascii=False)
    assert numbers_ok(a, tool_json), (a, tool_json)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "whats_up", "arguments": args}}]},
            {"role": "tool", "content": tool_json},
            {"role": "assistant", "content": a},
        ],
        "tools": [TOOL_SCHEMA],
        "category": "sky_tool",
        "source_url": f"generated:sky/make_examples.py#{city}",  # per city, so a split by source holds cities out
        "license": LICENSE,
    }


# The teacher only restyles a fact-checked draft: given the raw JSON alone, it mixed up objects and times.
TEACH_SYS = ("You polish the final reply of a friendly astronomy assistant for beginners. You get the user's "
             "question and a correct draft answer built from sky-tool data. Rewrite the draft as a natural, warm, "
             "concise reply (2-6 short sentences, plain text, no headings, lists or tables) that answers the "
             "question directly. Keep every fact exactly as in the draft: same objects, times (HH:MM), degrees, "
             "directions, magnitudes and percentages. Do not add any fact, number or date that is not in the "
             "draft. You may drop details that don't help answer the question, but keep where to look, when, "
             "and what the Moon is doing. 'Best seen around HH:MM' is the best viewing time, not a rise "
             "time: never call it a rise time. Do not repeat dates from the question.")


def teacher_ok() -> bool:
    try:
        from llm import _key
        _key()
        return True
    except Exception as e:  # missing key
        print(f"no teacher ({e}): template sky answers, no general examples")
        return False


def _teach(messages, tag):
    from llm import chat
    a = chat(TEACHER, messages, tag=tag, max_tokens=400, temperature=0.7)
    return re.sub(r"<think>.*?</think>", "", a, flags=re.S).strip()


def teacher_answer(row):
    """Teacher restyles the template answer; None if the call fails or it uses a number not in the tool output."""
    q, tool_json, draft = (row["messages"][i]["content"] for i in (1, 3, 4))
    try:
        a = _teach([{"role": "system", "content": TEACH_SYS},
                    {"role": "user", "content": f"Question: {q}\n\nDraft answer:\n{draft}"}], "sky-answer")
    except Exception as e:
        print("teacher call failed:", e)
        return None
    return a if a and numbers_ok(a, tool_json) else None


def general_example(item):
    i, (cat, q) = item
    a = _teach([{"role": "system", "content": SYSTEM + " Answer in 2-5 short sentences."},
                {"role": "user", "content": q}], "sky-general")
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q},
                         {"role": "assistant", "content": a}],
            "tools": [TOOL_SCHEMA], "category": cat,
            "source_url": f"generated:sky/make_examples.py#general-{i}", "license": LICENSE}


def main():
    rng = random.Random(42)
    rows = [tool_example(rng, i) for i in range(N_TOOL)]
    if teacher_ok():
        with ThreadPoolExecutor(8) as ex:
            answers = list(ex.map(teacher_answer, rows))
            general = list(ex.map(general_example, enumerate(GENERAL[:N_GENERAL])))
        print(f"teacher sky answers: kept {sum(a is not None for a in answers)}/{len(rows)} "
              "(dropped = failed call or number not in tool output)")
        for row, a in zip(rows, answers):
            row["messages"][-1]["content"] = a
        rows = [r for r in rows if r["messages"][-1]["content"]] + general
    rng.shuffle(rows)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {OUT} (system prompt: {'data/system_prompt.txt' if SP.exists() else 'fallback'})")


if __name__ == "__main__":
    assert numbers_ok("rises at 04:09, 81° up", '{"a": "2026-12-12 04:09", "b": 81}')
    assert not numbers_ok("magnitude -2.7", '{"magnitude": -2.3}')
    main()
