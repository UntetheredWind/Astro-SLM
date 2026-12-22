# Data sources

All raw text is in `data/raw/` (gitignored; rebuild with `uv run scripts/fetch_raw.py`). Fetched 2026-12-11.
Every record and every generated Q&A row keeps its `source_url` and `license`.
The released dataset is **CC BY-SA 4.0** (required by the Wikipedia share-alike term).

| Source | Records | License | Credit line |
|---|---|---|---|
| Wikipedia (English), astronomy category trees + hand-picked beginner topics | 2,131 articles | CC BY-SA 4.0 | "Text from Wikipedia (https://en.wikipedia.org), CC BY-SA 4.0. Each row links its source article; authors are listed in that article's history." |
| NASA NSSDCA Planetary Fact Sheets (nssdc.gsfc.nasa.gov/planetary/factsheet/) | 26 pages | Public domain (US Government work) | "Planetary data from NASA Space Science Data Coordinated Archive (NSSDCA) Planetary Fact Sheets, D. R. Williams, NASA GSFC. Use does not imply NASA endorsement." |
| arXiv astro-ph, newest 1,000 submissions, **abstracts only** (arXiv API) | 1,000 abstracts | CC0 1.0 (arXiv metadata) | "Abstracts from arXiv.org (astro-ph) metadata, CC0. Thank you to arXiv for use of its open access interoperability." |
| ESA/Webb science and photo releases weic2201–weic26xx (esawebb.org/news/) | 129 releases | CC BY 4.0 | "Text from ESA/Webb releases (https://esawebb.org), CC BY 4.0, credit ESA/Webb." |
| OpenNGC | not used | CC BY-SA 4.0 | Skipped for time. |

Banned and not used: OpenStax Astronomy, esa.int, NGC 2000.0, full arXiv papers.

## How Wikipedia was collected

- Category trees walked with CirrusSearch `deepcat:` (one search per root, top-ranked pages first), capped per root;
  see `WIKI_ROOTS` and `WIKI_SEEDS` in `scripts/fetch_raw.py`. "List of…" / "Timeline of…" pages and texts under 800
  characters are dropped. Wikitext is converted to plain text with `mwparserfromhell`; references, tables and
  images are removed, and everything from "See also" / "References" onward is cut.
- Wikimedia allows 10 API requests/min for clients without contact info in the User-Agent. The fetcher pauses
  6.5 s per call. Set `WIKI_CONTACT=<url or email>` to identify yourself and get 200/min.

## Q&A generation (teacher model)

- Model: `qwen/qwen3-235b-a22b-2507` on OpenRouter (Qwen3-235B-A22B-Instruct-2507, Apache-2.0 weights).
  Price on 2026-12-11 from `https://openrouter.ai/api/v1/models`: **$0.09 per 1M input tokens, $0.55 per 1M output tokens**.
  Picked as the cheapest strong open-weight Qwen3 instruct model; Qwen "flash/plus/max" API models are not open weights.
- Prompt, chunking and validation: `scripts/generate_qa.py`. Raw output: `data/qa_raw.jsonl`. Spend ledger: `out/spend.jsonl`.
- Beginner eval set (`data/beginner_eval.jsonl`, 52 items) is written from 32 Wikipedia beginner-topic articles
  (26 yielded items) that are excluded from every split. Every item is `needs_human_review: true`.
- Run of 2026-12-11: 3,659 chunks sent, 851 skipped by the teacher (off-topic / list / stub), about 8,000 pairs kept
  after validation. Q&A generation cost $0.99, beginner eval $0.008.
- Known noise: `deepcat:` drifts into loosely related pages (biographies, dated eclipses, some off-topic pages).
  The teacher skips off-topic text; `scripts/build_splits.py` also drops "(astrology)" pages.

## Rows per source in data/final (Q&A only)

| Source | Rows |
|---|---|
| Wikipedia | ~5,500 |
| arXiv abstracts | 1,933 |
| ESA/Webb | 373 |
| NASA NSSDCA | 98 |
