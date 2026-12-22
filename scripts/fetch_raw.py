"""Fetch licensed raw text into data/raw/<source>.jsonl.

Each record: {"id","title","text","source_url","license"} (+ "hint": a contract category guess, wiki only).
Usage: uv run scripts/fetch_raw.py [wikipedia nssdc arxiv webb]   (default: all)
Re-running a source overwrites its file.
"""
import html
import html.parser
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mwparserfromhell

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
# Wikimedia allows 10 req/min for UAs without contact info, 200/min with it. Set WIKI_CONTACT (URL or email) for the latter.
UA = f"AstroSLM-dataset-builder/0.1 ({os.environ.get('WIKI_CONTACT', 'open hackathon project; astronomy Q&A dataset')}) python-urllib"

WIKI_LICENSE = "CC BY-SA 4.0"
NASA_LICENSE = "Public domain (US Government work, NASA NSSDCA); no NASA endorsement implied"
ARXIV_LICENSE = "CC0 1.0 (arXiv metadata)"
WEBB_LICENSE = "CC BY 4.0 (ESA/Webb)"

# (category tree, hint, cap) — cap = max articles taken from this root
WIKI_ROOTS = [
    ("Planets of the Solar System", "planets", 120),
    ("Moons", "planets", 120),
    ("Dwarf planets", "planets", 40),
    ("Comets", "planets", 60),
    ("Meteor showers", "observing", 40),
    ("Stars", "stars", 150),
    ("Variable stars", "stars", 60),
    ("Supernovae", "stars", 40),
    ("Black holes", "stars", 40),
    ("Exoplanets", "stars", 80),
    ("Galaxies", "deep_sky", 120),
    ("Nebulae", "deep_sky", 100),
    ("Star clusters", "deep_sky", 60),
    ("Messier objects", "deep_sky", 110),
    ("Constellations", "deep_sky", 90),
    ("Space telescopes", "missions", 100),
    ("Space probes", "missions", 120),
    ("Astronomical observatories", "missions", 40),
    ("Physical cosmology", "cosmology", 120),
    ("Amateur astronomy", "observing", 120),
    ("Observational astronomy", "observing", 80),
    ("Eclipses", "observing", 60),
    ("Light pollution", "observing", 30),
    ("Telescopes", "telescopes", 100),
    ("Telescope types", "telescopes", 60),
    ("Optical telescopes", "telescopes", 40),
    ("Astrophotography", "astrophotography", 60),
    ("Astronomical imaging", "astrophotography", 60),
]
# Beginner topics that categories can miss. Missing titles are skipped.
WIKI_SEEDS = {
    "observing": ["Amateur astronomy", "Bortle scale", "Light pollution", "Dark-sky preserve", "Limiting magnitude",
                  "Averted vision", "Astronomical seeing", "Star party", "Star hopping", "Planisphere", "Star chart",
                  "Apparent magnitude", "Celestial coordinate system", "Horizontal coordinate system", "Ecliptic",
                  "Right ascension", "Declination", "Lunar phase", "Opposition (astronomy)", "Conjunction (astronomy)",
                  "Meteor shower", "Zodiacal light", "Twilight", "Deep-sky object", "Messier object",
                  "Solar eclipse", "Lunar eclipse", "Aurora", "Satellite flare", "Naked eye", "Adaptation (eye)",
                  "Twinkling", "Light-year", "Earthshine", "Supermoon", "Planetary transit", "Occultation"],
    "telescopes": ["Telescope", "Refracting telescope", "Reflecting telescope", "Newtonian telescope",
                   "Dobsonian telescope", "Schmidt–Cassegrain telescope", "Maksutov telescope", "Catadioptric system",
                   "Eyepiece", "Barlow lens", "Telescope mount", "Equatorial mount", "Altazimuth mount",
                   "German equatorial mount", "Computerized telescope mount", "Finderscope", "Red dot sight",
                   "Binoculars", "Magnification", "Aperture", "Focal length", "F-number", "Chromatic aberration",
                   "Apochromat", "Collimator", "Diagonal (optics)", "Optical resolution", "Dawes' limit",
                   "Field of view", "Exit pupil", "Light-gathering power", "Solar telescope", "Solar filter",
                   "Nebula filter", "Coma (optics)", "Spherical aberration", "Telescope dew shield"],
    "astrophotography": ["Astrophotography", "Lucky imaging", "Image stacking", "Autoguider", "Charge-coupled device",
                         "Active-pixel sensor", "Dark-frame subtraction", "Flat-field correction", "Barn door tracker",
                         "Star tracker (astrophotography)", "Star trail", "Hydrogen-alpha", "Narrowband",
                         "Long-exposure photography", "Bias frame", "Hubble palette", "Exposure (photography)",
                         "Image noise", "Bayer filter", "Deep-sky astrophotography", "Planetary imaging"],
}


def get(url: str, params: dict | None = None, tries: int = 7) -> bytes:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 2 ** i + 1
            print(f"  HTTP {e.code}, waiting {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            print(f"  {type(e).__name__}, retrying", flush=True)
            time.sleep(2 ** i + 1)
    raise RuntimeError(f"giving up on {url}")


def wapi(**params) -> dict:
    params |= {"format": "json", "formatversion": 2, "maxlag": 5}
    for i in range(5):
        time.sleep(0.3 if os.environ.get("WIKI_CONTACT") else 6.5)  # 200/min vs 10/min limit
        try:
            return json.loads(get("https://en.wikipedia.org/w/api.php", params))
        except json.JSONDecodeError:  # throttled responses come back as non-JSON
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"wiki api failed: {params}")


def category_titles(cat: str) -> list[str]:
    """Pages in a category tree, best match first, in ONE call (CirrusSearch deepcat walks subcategories)."""
    for q in (f'deepcat:"{cat}"', f'incategory:"{cat}"'):  # deepcat refuses very large trees
        d = wapi(action="query", list="search", srsearch=q, srnamespace=0, srlimit=500, srprop="")
        hits = [h["title"] for h in d.get("query", {}).get("search", [])]
        if hits:
            return hits
    return []


CUT = re.compile(r"\n==\s*(See also|References|External links|Further reading|Notes|Bibliography|Sources|"
                 r"Footnotes|Citations|Gallery)\s*==.*", re.S)


def wikitext_to_text(wt: str) -> str:
    code = mwparserfromhell.parse(CUT.sub("", wt))
    for node in code.filter_wikilinks(recursive=False):  # images/categories leave caption junk behind
        if str(node.title).strip().lower().startswith(("file:", "image:", "category:")):
            code.remove(node)
    for node in code.filter_tags(recursive=False):  # citations and tables
        if str(node.tag).lower() in ("ref", "table", "gallery"):
            code.remove(node)
    text = code.strip_code(normalize=True, collapse=True)
    text = "\n".join(l.strip(" =") for l in text.splitlines())  # "== Orbit ==" -> "Orbit"
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def wiki_batch(titles: list[str], hints: dict) -> list[dict]:
    """Up to 50 articles per call as wikitext (plain-text extracts only allow 1 full page per call)."""
    out, cont = [], {}
    while True:  # big batches come back in parts; pages not yet sent have empty "revisions"
        d = wapi(action="query", prop="revisions", rvprop="content", rvslots="main", redirects=1,
                 titles="|".join(titles), **cont)
        out += _wiki_pages(d.get("query", {}), hints)
        if "continue" not in d:
            return out
        cont = d["continue"]


def _wiki_pages(q: dict, hints: dict) -> list[dict]:
    alias = {r["to"]: r["from"] for r in q.get("normalized", []) + q.get("redirects", [])}
    out = []
    for p in q.get("pages", []):
        if p.get("missing") or not p.get("revisions"):
            continue
        t = p["title"]
        while t not in hints and t in alias:  # follow redirect/normalisation back to the title we asked for
            t = alias[t]
        out.append({"id": f"wiki:{p['pageid']}", "title": p["title"],
                    "text": wikitext_to_text(p["revisions"][0]["slots"]["main"]["content"]),
                    "source_url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_")),
                    "license": WIKI_LICENSE, "hint": hints.get(t)})
    return out


def fetch_wikipedia():
    cache = RAW / "wiki_titles.json"  # the category walk is slow at 10 req/min; delete to re-walk
    want: dict[str, str] = json.loads(cache.read_text()) if cache.exists() else {}  # title -> hint
    if not want:
        for hint, titles in WIKI_SEEDS.items():  # seeds first so beginner topics keep their hint
            for t in titles:
                want.setdefault(t, hint)
        for cat, hint, cap in WIKI_ROOTS:
            titles = [t for t in category_titles(cat) if not t.startswith(("List of", "Lists of", "Timeline of"))]
            new = [t for t in titles if t not in want][:cap]
            for t in new:
                want[t] = hint
            print(f"  {cat}: {len(titles)} found, {len(new)} taken", flush=True)
        RAW.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(want))
    print(f"wikipedia: {len(want)} titles to fetch", flush=True)
    titles, out, ids = list(want), [], set()
    for i in range(0, len(titles), 50):
        try:
            recs = wiki_batch(titles[i:i + 50], want)
        except RuntimeError as e:
            print(f"  skip batch {i}: {e}", flush=True)
            continue
        for rec in recs:
            if rec["id"] not in ids and len(rec["text"]) >= 800:  # drop stubs
                ids.add(rec["id"])
                out.append(rec)
        print(f"  {min(i + 50, len(titles))}/{len(titles)} fetched, {len(out)} kept", flush=True)
    write("wikipedia", out)


class _Text(html.parser.HTMLParser):
    """HTML -> plain text, one line per block/table row, scripts/styles dropped."""
    BLOCK = {"p", "br", "tr", "li", "div", "h1", "h2", "h3", "h4", "table", "pre"}

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag == "sup":  # "10<sup>24</sup> kg" must not become "1024 kg"
            self.parts.append("^")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_text(raw: str) -> str:
    p = _Text()
    p.feed(raw)
    lines = (re.sub(r"[ \t\xa0]+", " ", l).strip(" |") for l in "".join(p.parts).splitlines())
    return "\n".join(l for l in lines if l)


def fetch_nssdc():
    base = "https://nssdc.gsfc.nasa.gov/planetary/"
    links = set()
    for idx in ("factsheet/", "planetfact.html"):
        for h in re.findall(r'href="([^"#]*fact[^"#]*\.html)"', get(base + idx).decode("latin-1")):
            links.add(urllib.parse.urljoin(base + idx, h))
    links = sorted(u for u in links if u.startswith(base + "factsheet/"))
    out = []
    for u in links:
        try:
            raw = get(u).decode("latin-1")
        except Exception as e:
            print(f"  skip {u}: {e}")
            continue
        m = re.search(r"<title>(.*?)</title>", raw, re.S | re.I)
        title = html.unescape(m.group(1).strip()) if m else u.rsplit("/", 1)[1]
        out.append({"id": "nssdc:" + u.rsplit("/", 1)[1].removesuffix(".html"), "title": title,
                    "text": html_text(raw), "source_url": u, "license": NASA_LICENSE})
        time.sleep(0.5)
    write("nssdc", out)


def fetch_arxiv(n: int = 1000, page: int = 200):
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for start in range(0, n, page):
        root = ET.fromstring(get("http://export.arxiv.org/api/query", {
            "search_query": "cat:astro-ph*", "sortBy": "submittedDate", "sortOrder": "descending",
            "start": start, "max_results": page}))
        for e in root.findall("a:entry", ns):
            url = e.find("a:id", ns).text.strip()
            out.append({"id": "arxiv:" + url.rsplit("/abs/", 1)[-1],
                        "title": " ".join(e.find("a:title", ns).text.split()),
                        "text": " ".join(e.find("a:summary", ns).text.split()),
                        "source_url": url, "license": ARXIV_LICENSE})
        print(f"  arxiv {len(out)}", flush=True)
        time.sleep(3.5)  # arXiv asks for >= 3 s between calls
    write("arxiv", out)


def fetch_webb():
    # Release ids are weicYYNN; walk them and skip 404s. ponytail: blind id walk, use the news index if ids go sparse
    out = []
    for yy in range(22, 27):
        misses = 0
        for nn in range(1, 60):
            rid = f"weic{yy}{nn:02d}"
            try:
                raw = get(f"https://esawebb.org/news/{rid}/", tries=2).decode("utf-8", "replace")
            except Exception:
                misses += 1
                if misses >= 3:
                    break
                continue
            misses = 0
            m = re.search(r'<h1 class="pr_title">(.*?)</h1>', raw, re.S)
            if not m:
                continue
            body = raw[m.end():]
            for stop in ("More information", "About the Release"):
                body = body.split(stop, 1)[0]
            paras = [html_text(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", body, re.S)]
            text = "\n\n".join(p for p in paras if p)
            if len(text) >= 500:
                out.append({"id": f"webb:{rid}", "title": html.unescape(html_text(m.group(1))), "text": text,
                            "source_url": f"https://esawebb.org/news/{rid}/", "license": WEBB_LICENSE})
            time.sleep(0.5)
        print(f"  webb 20{yy}: {len(out)} total", flush=True)
    write("webb", out)


def write(name: str, recs: list):
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / f"{name}.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: wrote {len(recs)} records", flush=True)


if __name__ == "__main__":
    jobs = {"wikipedia": fetch_wikipedia, "nssdc": fetch_nssdc, "arxiv": fetch_arxiv, "webb": fetch_webb}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
