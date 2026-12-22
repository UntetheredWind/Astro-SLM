# AstroSLM

A small astronomy assistant that runs **entirely on your own computer, with no internet**.
Ask it astronomy questions, or what's in your sky tonight. Sky positions are **calculated, not guessed**:
the model hands sky questions to a real sky calculator (Skyfield with NASA JPL planet tables).

- **Laptop:** a fine-tuned Qwen3.5-9B (5.8 GB) in a local chat page. Runs on a 16 GB MacBook Air.
- **Phone:** a fine-tuned Qwen3.5-2B (1.3 GB) that runs offline in PocketPal.

[![Watch the AstroSLM demo](assets/demo.jpg)](https://huggingface.co/Swastidip/astro-slm/resolve/main/demo.mp4)

*Click the picture to watch the 4-minute demo, on a laptop and on a phone.*

Built by team Star Warriors for COSMOTHON 2026 (track: small language model for astronomy).

Models: https://huggingface.co/Swastidip/astro-slm

---

## What it does

| You ask | What happens |
|---|---|
| "Is Saturn visible from Mumbai tonight at 8 pm?" | The model calls the sky calculator for that place and time, then explains the numbers. A card shows the raw data. |
| "What can I see tonight?" | Uses your browser location if you allow it, otherwise a default place (Kolkata). |
| "When is the next meteor shower?" | Says honestly that it can't calculate that offline, instead of inventing a date. |
| "Why is the sky blue?" | Answers from the fine-tuned model. Labelled "from the model's training". |
| Internet switch **On** | Optionally checks Wikipedia for fact questions and names the article it used. Off by default. |

Every answer is labelled with where it came from.

---

## Run it on your laptop

Tested on macOS (Apple Silicon, 16 GB RAM). Linux should work the same way. Windows is not tested yet.

**1. Install the tools**

- [`uv`](https://docs.astral.sh/uv/) (runs the Python code):
  `curl -LsSf https://astral.sh/uv/install.sh | sh`
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (runs the model). On a Mac: `brew install llama.cpp`.
  Elsewhere, download a release from its GitHub page and make sure `llama-server` is on your PATH.

**2. Get the code**

```bash
git clone https://github.com/UntetheredWind/Astro-SLM.git
cd Astro-SLM
```

**3. Download the model (5.8 GB)**

```bash
uvx --from huggingface_hub hf download Swastidip/astro-slm \
  astro-slm-Qwen3.5-9B.Q4_K_M.gguf --local-dir models/run2/gguf
```

**4. Start it**

```bash
uv run app/serve.py
```

The first start downloads the planet tables (17 MB) and loads the model (about 30 s).
Your browser opens http://127.0.0.1:8765. After that, it works with the internet off.

Options: `--model path/to/other.gguf` to run another model, `--no-browser` to skip opening the browser.

**Speed:** about 11–18 tokens per second on a MacBook Air M4 (roughly a sentence every second or two).
Sky answers take about 15 s, because the calculator runs first.

---

## Run it on an Android phone

1. Install [PocketPal](https://github.com/a-ghorbani/pocketpal-ai) from the Play Store.
2. Download `astro-slm-2B-phone.Q4_K_M.gguf` (1.3 GB) from the Hugging Face page onto the phone.
3. In PocketPal: Models → **+** → Add local model → pick the file → **Load**.
4. In the model's settings, set this system prompt:
   > You are AstroSLM, a friendly astronomy assistant. Answer clearly and concisely, in plain language a beginner can follow. If you are not sure of something, say so instead of guessing. You have no live sky data here: if asked what is up tonight or where a planet is right now, say that needs the laptop version, and never invent positions or times.
5. Turn off "thinking" if it's offered. Start a new chat for each question; long chats get slower.

About 13 tokens per second on a Realme P3 Ultra (8 GB RAM). The phone version has **no sky calculator**:
use it for learning, not for "what's up tonight" (it will guess).

---

## Results

| Test | Untrained Qwen3.5-9B | AstroSLM 9B |
|---|---|---|
| Astronomy quiz (MMLU astronomy, 152 questions) | 90.1% | 91.4% |
| Sky questions: calculator filled in correctly (20) | 19/20 | 20/20 |
| Sky answers: right / partly / wrong (20) | 18 / 2 / 0 | 15 / 5 / 0 |

Neither model got a sky question wrong with the calculator. Training fixed the one bad calculator input, but the
untrained model had more fully right answers.

Phone model (Qwen3.5-2B): quiz 57.2% before training, 71.1% after.

**Known mistakes** (it is a small model): it can get dates and counts wrong from memory
(for example Chandrayaan-3 and Aditya-L1 details, the number of Jupiter's moons), and it repeats some myths
(the Great Wall being visible from space). The Internet switch helps with facts. Sky numbers come from the
calculator, not the model.

---

## How it was built

1. **Data.** About 2,100 Wikipedia astronomy articles, NASA's planetary fact sheets and 129 ESA/Webb releases.
   A larger open model (Qwen3-235B, via OpenRouter) read that text and wrote question–answer pairs from it.
   Plus about 300 examples that teach the model when and how to call the sky calculator.
   About 6,000 training examples in all. See [`data/SOURCES.md`](data/SOURCES.md).
2. **Training.** 4-bit QLoRA fine-tuning with Unsloth on a free Kaggle T4 GPU, about 2.2 hours
   ([`train/`](train/)).
3. **App.** llama.cpp runs the model; a small Python server ([`app/serve.py`](app/serve.py)) connects it to the
   sky calculator ([`sky/sky.py`](sky/sky.py)) and a list of 34,000 towns (GeoNames) for exact coordinates.

Total API cost for generating and grading data: $1.52.

To check the app's logic without the model: `uv run app/test_serve.py` (prints `ok`).

---

## Credits and licences

- Our code: MIT, see [`LICENSE`](LICENSE). The dataset in `data/` is CC BY-SA 4.0 (see below).
- Base models: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), Apache-2.0.
- Training data text: Wikipedia (CC BY-SA 4.0), NASA NSSDCA fact sheets (public domain), ESA/Webb (CC BY 4.0).
  The generated dataset is therefore CC BY-SA 4.0.
- Places: [GeoNames](https://www.geonames.org/) cities15000, CC BY 4.0.
- Sky: [Skyfield](https://rhodesmill.org/skyfield/) with [NASA JPL DE421](https://ssd.jpl.nasa.gov/planets/eph_export.html).
- Tools: [Unsloth](https://github.com/unslothai/unsloth), [TRL](https://github.com/huggingface/trl),
  [llama.cpp](https://github.com/ggml-org/llama.cpp), [Kaggle](https://www.kaggle.com/).
- Papers: [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314).
- Code written with help from [Claude Code](https://www.anthropic.com/claude-code).
