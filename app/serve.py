"""AstroSLM chat window: a local web page in front of the fine-tuned model and the sky calculator.

    uv run app/serve.py                  # opens http://127.0.0.1:8765
    uv run app/serve.py --model X.gguf   # any other GGUF, e.g. the 2B

Everything stays on this machine: it starts llama-server on 127.0.0.1, and the page may only talk to this script.
"""
import argparse
import json
import math
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from skyfield import almanac  # noqa: E402

from sky.sky import TOOL_SCHEMA, eph, ts, whats_up  # noqa: E402

MODEL = ROOT / "models/run2/gguf/astro-slm-Qwen3.5-9B.Q4_K_M.gguf"
PORT, LLAMA_PORT = 8765, 8766
LLAMA = f"http://127.0.0.1:{LLAMA_PORT}"
SYSTEM = (ROOT / "data/system_prompt.txt").read_text(encoding="utf-8").strip()
KEEP_TURNS = 4  # older turns are dropped so a long Q&A never overflows the 8192-token context
HOME = "kolkata"  # used when a question names no place and the page has no location; a key of PLACES
MAX_ROUNDS = 3  # sky-calculator rounds per question, e.g. "compare Delhi and London"


# Questions about the sky at a given moment. Left alone, the model sometimes answers these from memory and invents
# the numbers, so these always go through the calculator: one WHEN word plus one WHAT word.
# ponytail: word lists, they only have to catch what people say out loud; anything else is the model's own choice
WHEN = re.compile(
    r"\b(tonight|tomorrow|today|now|aaj|abhi|currently|my (location|place|position)|where i am|near me|from here|detect my|this (morning|evening|week|weekend)|next|(when|what time)\b.*\b(rise|sets?)"
    r"|what time|\d{1,2}:\d\d|\d{4}-\d\d-\d\d|\d{1,2}(st|nd|rd|th)? (of )?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{1,2}|(at|by|around) \d{1,2}([:.]\d\d)? ?([ap]\.?m\b|o'?clock))", re.I | re.S)
WHAT = re.compile(r"\b(planets?|moon|sun|sunrise|sunset|moonrise|moonset|mercury|venus|mars|jupiter|saturn|sky|up"
                  r"|see|visible|look at|dark)\b", re.I)
# The calculator has no data on these. The model invents dates and times for them even when told not to (tested).
NOT_COVERED = re.compile(r"\b(eclipses?|meteors?|meteor showers?|shooting stars?|comets?|iss|space station"
                         r"|satellites?|starlink|auroras?|conjunctions?)\b", re.I)
NO_DATES = ("I can't look that up offline, and I'd rather not guess. My sky calculator covers the Sun, the Moon and the "
            "planets, but not eclipses, meteor showers, comets, satellites or auroras. I can still explain what they "
            "are and how to watch them.")


def route(question):
    """'sky' = must use the calculator, 'no_dates' = asks when/where for something we can't calculate, else 'model'."""
    if re.search(r"\b(did|was|were)\b", question, re.I):  # history, not tonight's sky
        return "model"
    when = WHEN.search(question) or re.match(r"\s*when\b", question, re.I)
    if when and NOT_COVERED.search(question):
        return "no_dates"
    return "sky" if when and WHAT.search(question) else "model"


NOT_PLACES = set("can of to time best march sunrise sunset jupiter mars moon".split())  # real towns, but never meant


def load_places():
    """Lower-case name -> [(label, lat, lon, tz)], biggest place first. Data: GeoNames, CC BY 4.0."""
    places = {}
    for line in (ROOT / "app/places.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        name, plain, country, lat, lon, tz = line.split("\t")
        for key in {name.lower(), plain.lower().replace("new york city", "new york")} - NOT_PLACES:
            places.setdefault(key, []).append((f"{name}, {country}", float(lat), float(lon), tz))
    return places


PLACES = load_places()


def home_place(here=None):
    """(label, lat, lon, tz) for questions that name no place. `here` is the browser's {lat, lon}, if allowed."""
    if not here:
        return PLACES[HOME][0]
    lat, lon = round(float(here["lat"]), 2), round(float(here["lon"]), 2)  # ~1 km: plenty for the sky, and the
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):                      # screen may be shared
        raise ValueError("bad location")
    near = min((p for ps in PLACES.values() for p in ps),
               key=lambda p: math.hypot(p[1] - lat, (p[2] - lon) * math.cos(math.radians(lat))))
    return f"Near {near[0]}", lat, lon, near[3]


def find_place(text, lat, lon, limit=6):
    """The place named in `text` that the model meant, or None. The model knows roughly where places are but can be
    200 km off, so its guess only picks between names. The limit (degrees) drops towns called Moon or Mars."""
    words = re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", text.lower())
    near, used = [], set()
    for n, i in ((n, i) for n in (3, 2, 1) for i in range(len(words) - n + 1)):
        span = set(range(i, i + n))
        if span & used:  # "New York" must not also match York
            continue
        for p in PLACES.get(" ".join(words[i:i + n]), []):  # biggest first: the big Udaipur beats the small ones
            dist = math.hypot(p[1] - lat, (p[2] - lon) * math.cos(math.radians(lat)))
            if dist < limit:
                near.append((dist, p))
                used |= span
                break
    return min(near)[1] if near else None


def system_message(home, shared=True):
    # The model has no clock: without the date, "tonight" becomes a made-up day. The date goes first because at
    # the end it made the model skip the calculator (tested 2026-12-17).
    where = (f"they are at {home[0]}" if shared else
             f"use {home[0]} as a stand-in, because the user has not shared their location: you do not know where "
             f"they are, so if asked, say so and suggest the Location button or naming their town")
    return {"role": "system", "content": f"Today is {datetime.now():%A %d %B %Y}. {SYSTEM} "
                                         f"If the user names no place, {where} "
                                         f"(latitude {home[1]}, longitude {home[2]}, time zone {home[3]})."}


def recent(messages):
    """Last KEEP_TURNS turns, always cut at a user message so a tool result never loses its call."""
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    return messages[users[-KEEP_TURNS:][0]:] if users else []


def next_moons(when):
    t = ts.from_datetime(when)
    times, phases = almanac.find_discrete(t, t + 31, almanac.moon_phases(eph))
    first = {}
    for ti, p in zip(times, phases):
        first.setdefault(int(p), ti.astimezone(when.tzinfo).strftime("%Y-%m-%d"))
    return {"next_new_moon": first.get(0), "next_full_moon": first.get(2)}


def run_tool(arguments, question, earlier="", home=None):
    """Run the sky calculator on model-written arguments. Returns (result, place label or None).
    Bad input becomes an error the model can read. The user's own words are used to fix the coordinates."""
    try:
        a = json.loads(arguments)
        lat, lon, tz, label = float(a["lat"]), float(a["lon"]), a.get("tz"), None
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"no such place: latitude {lat}, longitude {lon}")
        at_home = home and math.hypot(home[1] - lat, home[2] - lon) < 0.1  # the model copied our coordinates
        if place := find_place(question, lat, lon) or (home if at_home else find_place(earlier, lat, lon, 0.5)):
            label, lat, lon, tz = place
        result = whats_up(lat, lon, a.get("when_iso"), tz)
        local = datetime.fromisoformat(result["local_time"])
        result["moon"].update(next_moons(local.replace(tzinfo=ZoneInfo(tz) if tz else timezone.utc)))
        return result, label
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}, None


# Internet switch: one Wikipedia search per question, only when the page asks for it. Stop words are dropped because
# the search engine matches every word, and "why do ... but ... don't" drowns the topic.
# ponytail: plain keyword search; a question with no distinctive word (e.g. "stars twinkle") can pull a wrong article
WIKI_STOP = set("a an the is are was were do does did don't doesn't can could should would will what what's which who "
                "when where why how of to in on at for with and or but not mostly most i me my you your it its this "
                "that there tell about explain give next find found".split())
WIKI_AGENT = "AstroSLM-demo/1.0 (offline astronomy assistant demo)"


def wiki_query(question):
    words = re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", question.lower())
    return " ".join(w for w in words if w not in WIKI_STOP) or question


def wiki_lookup(question):
    """[(title, url, intro text)] for the two best Wikipedia matches. Raises on any network or format trouble."""
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": wiki_query(question), "gsrlimit": 2,
        "prop": "extracts|info", "inprop": "url", "exintro": 1, "explaintext": 1, "redirects": 1, "format": "json"})
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": WIKI_AGENT}), timeout=8) as r:
        pages = json.load(r).get("query", {}).get("pages", {})
    return [(p["title"], p["fullurl"], p["extract"].strip()) for p in sorted(pages.values(), key=lambda p: p["index"])
            if p.get("extract", "").strip()]


def wiki_context(articles, question, limit=2500):
    """This turn's question with the articles in front of it. The limit (characters) keeps the 8192-token context safe."""
    each = limit // len(articles)
    texts = [f"Wikipedia says (article: {title}):\n{text[:each]}" for title, _, text in articles]
    today = datetime.now().strftime("%d %B %Y")  # the model otherwise reports past events as "next"
    return "\n\n".join(texts) + (f"\n\nToday is {today}: anything dated before today has already happened, so never "
                                   f"call it next or upcoming. Use the text if it helps, and say so. Question: {question}")


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(
        LLAMA + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300)


def prompt_body(messages, tools=True):
    return {"messages": messages, **({"tools": [TOOL_SCHEMA]} if tools else {}),
            "chat_template_kwargs": {"enable_thinking": False}}


def stream_llama(messages, tool_choice="auto", tools=True):
    """Yield parsed chunks of one streamed completion. tools=False: the calculator is not offered at all."""
    with post("/v1/chat/completions", {**prompt_body(messages, tools), **({"tool_choice": tool_choice} if tools else {}),
                                       "temperature": 0, "seed": 0, "max_tokens": 700, "stream": True}) as r:
        for line in r:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                yield json.loads(line[6:])


def forced_call(messages):
    """Make the model call the calculator by writing the start of the call for it. Returns the arguments as JSON.
    (llama-server's own tool_choice="required" lets it ramble first and never stop.)"""
    with post("/apply-template", prompt_body(messages)) as r:
        prompt = json.load(r)["prompt"]
    start = "<tool_call>\n<function=whats_up>\n<parameter=lat>\n"
    with post("/completion", {"prompt": prompt + start, "temperature": 0, "seed": 0, "n_predict": 150,
                              "stop": ["</function>"]}) as r:
        text = "<parameter=lat>\n" + json.load(r)["content"]
    return json.dumps(dict(re.findall(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", text, re.S)))


def answer(history, here=None, online=False, calculator=True):
    """Yield page events: {wiki} or {wiki_failed}, {text}, {sky}, then {done, messages}. `messages` is what this turn
    adds to history. online=False makes no request except to llama-server. calculator=False answers sky questions
    from the model's memory, with the calculator not even offered."""
    added = []
    history = recent(history)
    *earlier, question = [m["content"] for m in history if m["role"] == "user"]
    kind = route(question)
    calc_off = kind == "sky" and not calculator
    wiki, failed = [], None
    # a short follow-up to a sky question ("from Kolkata?", "and Mars?") is still about the sky: Wikipedia would
    # pull the model off the calculator and onto, say, the city's article
    sky_follow_up = bool(earlier) and route(earlier[-1]) == "sky" and len(question.split()) <= 6
    if online and kind != "sky" and not sky_follow_up:  # sky questions use the calculator (or memory if off), not Wikipedia
        try:
            wiki = wiki_lookup(question)
            failed = None if wiki else "no results"
        except Exception:
            failed = "unreachable"
        yield {"wiki": [{"title": t, "url": u} for t, u, _ in wiki]} if wiki else {"wiki_failed": failed}
    if calc_off:
        kind = "model"
    if wiki:  # this turn's prompt only: `added` below is what goes back to the page, and it has no user turn
        history = [*history[:-1], {**history[-1], "content": wiki_context(wiki, question)}]
    elif kind == "no_dates":  # a fixed reply, not the model's
        yield {"text": NO_DATES}
        yield {"done": True, "messages": [{"role": "assistant", "content": NO_DATES}], "fixed": True}
        return
    home = home_place(here)
    system = system_message(home, bool(here))
    tokens, ms = 0, 0.0
    for round_no in range(MAX_ROUNDS + 1):
        text, calls = "", {}
        messages = [system, *history, *added]
        if round_no == 0 and kind == "sky":
            calls[0] = {"id": "sky0", "name": "whats_up", "arguments": forced_call(messages)}
        else:
            for chunk in stream_llama(messages, "none" if round_no == MAX_ROUNDS else "auto", calculator):
                if "timings" in chunk:
                    tokens += chunk["timings"]["predicted_n"]
                    ms += chunk["timings"]["predicted_ms"]
                for part in chunk.get("choices", []):
                    delta = part.get("delta", {})
                    if delta.get("content"):
                        text += delta["content"]
                        yield {"text": delta["content"]}
                    for c in delta.get("tool_calls") or []:
                        call = calls.setdefault(c["index"], {"id": "", "name": "", "arguments": ""})
                        call["id"] = c.get("id") or call["id"]
                        call["name"] = c["function"].get("name") or call["name"]
                        call["arguments"] += c["function"].get("arguments") or ""
        msg = {"role": "assistant", "content": text}
        added.append(msg)
        if not calls:
            break
        msg["tool_calls"] = []
        for c in calls.values():
            args = c["arguments"]
            result, place = run_tool(args, question, " ".join(earlier), home)
            if place:  # keep the corrected coordinates in the history, so "and Mars?" reuses them
                args = json.dumps({**json.loads(args), **result["location"]})
            msg["tool_calls"].append({"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": args}})
            added.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
            yield {"sky": result, "place": place}
    yield {"done": True, "messages": added, "tokens": tokens, "tok_s": round(1000 * tokens / ms, 1) if ms else None,
           "calc_off": calc_off}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def head(self, status, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        # the browser itself blocks the page from contacting anything but this script
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src data:")
        self.end_headers()

    def do_GET(self):
        if self.path != "/":
            return self.head(404, "text/plain")
        self.head(200, "text/html; charset=utf-8")
        self.wfile.write((ROOT / "app/index.html").read_bytes())

    def do_POST(self):
        # requiring JSON stops other websites open in the browser from posting here
        if self.path != "/chat" or self.headers.get("Content-Type") != "application/json":
            return self.head(404, "text/plain")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.head(200, "application/x-ndjson")
        events = answer(body["messages"], body.get("here"), body.get("online") is True, body.get("calculator") is not False)
        try:
            for event in events:
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # Stop was pressed or the tab closed
        except Exception as e:
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            self.wfile.write(json.dumps({"error": f"{type(e).__name__}: {e}"}).encode() + b"\n")
        finally:
            events.close()  # drops the llama-server connection, which stops generation


def start_llama(model):
    exe = shutil.which("llama-server") or sys.exit("llama-server not found. Install llama.cpp first.")
    if not Path(model).exists():
        sys.exit(f"model file not found: {model}")
    with socket.socket() as s:  # otherwise we would silently talk to an old copy, maybe with another model
        if s.connect_ex(("127.0.0.1", LLAMA_PORT)) == 0:
            sys.exit(f"Port {LLAMA_PORT} is already in use, probably by an old llama-server. Stop it first.")
    (ROOT / "out").mkdir(exist_ok=True)
    log = open(ROOT / "out/app-llama.log", "w")
    proc = subprocess.Popen([exe, "-m", str(model), "--host", "127.0.0.1", "--port", str(LLAMA_PORT), "-c", "8192",
                             "-np", "1", "-ngl", "99", "--jinja", "--reasoning", "off"],
                            stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        if proc.poll() is not None:
            sys.exit("llama-server stopped early, see out/app-llama.log")
        try:
            urllib.request.urlopen(f"{LLAMA}/health", timeout=2)
            return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    sys.exit("llama-server did not start in 5 minutes, see out/app-llama.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so `finally` below also runs on kill
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"AstroSLM is already running: http://127.0.0.1:{PORT}")
    server.daemon_threads = True
    print("Loading the model...", flush=True)
    llama = start_llama(args.model)
    try:
        for _ in answer([{"role": "user", "content": "Hello"}]):  # warm up, so the first real question is quick
            pass
        print(f"Ready: http://127.0.0.1:{PORT}   (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(f"http://127.0.0.1:{PORT}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):  # `uv run` passes the signal on twice; don't die before terminate()
            signal.signal(sig, signal.SIG_IGN)
        llama.terminate()


if __name__ == "__main__":
    main()
