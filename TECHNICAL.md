# AstroSLM — how it works

AstroSLM is an offline astronomy assistant. A fine-tuned 9B model runs on a 16 GB MacBook Air and answers
astronomy questions. For "what's in my sky" questions it doesn't answer from memory. It calls a sky calculator
and explains the numbers. A smaller 2B version runs on an Android phone.

---

## 1. The system at a glance

```
                      ┌────────────── laptop (offline) ──────────────┐
 browser page  ──►  app/serve.py  ──►  llama-server (llama.cpp)  ──►  AstroSLM 9B (GGUF, 4-bit)
 (index.html)       │  routes the question            ▲
                    │  runs the sky tool ─────────────┘ tool result goes back to the model
                    ├─► sky/sky.py   (Skyfield + NASA JPL DE421 planet tables)
                    ├─► places.tsv   (34,000 towns, GeoNames)
                    └─► Wikipedia    (only if the Internet switch is On)

 phone (offline):  PocketPal  ──►  AstroSLM 2B (GGUF, 4-bit), no sky tool
```

Two ideas carry the design:

1. **Small model, real tools.** A 9B model can't know where Jupiter is tonight. A calculator can. The model's
job is to understand the question, call the tool with the right inputs, and explain the result.
2. **Label every answer's source.** The page says whether an answer came from the calculator, from the model's
training, from Wikipedia, or from a fixed "I can't do that" reply.

---

## 2. The pipeline, step by step

### 2.1 Raw data — `scripts/fetch_raw.py`

- **What:** 2,131 Wikipedia astronomy articles, 26 NASA planetary fact sheets, 129 ESA/Webb press releases.
Also 1,000 arXiv abstracts, used in the first training run only.
- **How:** Wikipedia's search API walks astronomy categories. Lists, stubs and astrology pages are dropped, and
each page is turned into plain text.
- **Why:** these sources have open licences that allow reuse (CC BY-SA, public domain, CC BY), and each one is
cited per row. Sources that don't allow reuse were left out on purpose.

### 2.2 Question–answer generation — `scripts/generate_qa.py`

- **What:** about 8,000 question–answer pairs.
- **How:** each article is cut into chunks of about 3,500 characters. A large open "teacher" model
(Qwen3-235B-A22B, called through OpenRouter) writes pairs grounded only in that chunk, or skips the chunk if
it's off-topic. Cost: $0.99.
- **Why a teacher model:** writing 8,000 good pairs by hand is impossible in a week. Grounding each pair in a
source text limits made-up facts. We used an open-weight teacher (Apache-2.0) so the outputs can be reused
freely.

### 2.3 Tool-use examples — `sky/make_examples.py`

- **What:** about 400 examples (315 in the final training set) that show the model when and how to call
`whats_up(lat, lon, when_iso, tz)`.
- **How:** random places and times go through the real calculator. The teacher writes the final answer from the
calculator's output. **Any answer that uses a number not in the tool output is thrown away.** About 10% are
general questions where the right move is *not* to call the tool.
- **Why:** the model has to learn two things: the call format, and to copy numbers from the tool, not invent
them.

### 2.4 Train / valid / test split — `scripts/build_splits.py`

- **How:** split **by source article**, so no test question comes from an article seen in training.
Final run: 5,951 training rows, 225 validation, 321 test. arXiv rows were dropped (see 2.5).
- **Why by article:** if training and test share an article, the test measures memory, not knowledge.

### 2.5 Fine-tuning — `train/train.py` (Kaggle, free T4 GPU)

| Setting | Value | Why |
|---|---|---|
| Base model | Qwen3.5-9B | Strong open model (Apache-2.0) that fits a 16 GB laptop at 4-bit |
| Method | QLoRA via Unsloth | Base weights frozen in 4-bit; only small add-on matrices (LoRA) train. A 9B model then fits a 15 GB T4 |
| LoRA size | rank 16, alpha 16, on all linear layers (attention, MLP, and Qwen3.5's linear-attention projections) | Standard size; covering all layers learns style and tool use well |
| Loss | Answers only (the question tokens are masked) | We teach it to *answer*, not to predict questions |
| Thinking | Off ("non-thinking" mode) | Faster answers on a laptop; reasoning traces would cost seconds per answer |
| Batch | 1 × 16 gradient-accumulation steps | Batch 1 fits in memory; accumulation gives an effective batch of 16 |
| Learning rate | 5e-5, cosine decay, 8-bit AdamW, 1 epoch | See "two runs" below |
| Time | 372 steps, 2.2 hours | |

**Two runs, and why we kept the second.** Run 1 used learning rate 2e-4 and included arXiv. Its quiz score fell
from 90.1% to 84.9%: it learned the format but forgot some knowledge ("catastrophic forgetting"). Run 2 used a
4× gentler learning rate and dropped arXiv (dense research abstracts, unlike beginner questions). It scored
91.4%. **The goal was to keep the knowledge and add tool use, not to raise the quiz score.**

### 2.6 Export — GGUF, Q4_K_M

- The trained add-on is merged into the model and saved as **GGUF** (llama.cpp's file format), quantized to
**Q4_K_M** (about 4.5–5 bits per weight). The 9B becomes 5.8 GB and the 2B becomes 1.3 GB.
- **Why Q4_K_M:** the usual sweet spot. Much smaller and faster than 8-bit, with little quality loss.

### 2.7 Evaluation — `eval/run_eval.py`

| Test | Size | How it's scored |
|---|---|---|
| MMLU astronomy | 152 multiple-choice | Exact letter match |
| Held-out Q&A | 321 | A judge model (Qwen3-235B) grades correct / partial / wrong against the source answer |
| Beginner set | 52 | Same judge, on articles never used in training |
| Sky questions | 20 places and times | Did it call the tool? Were the inputs sane? Does the answer match the tool's numbers? |
| Speed | — | llama-bench on the Mac |

- The untrained model ran through the **same tests with the same settings first**, so every number is a fair
before/after comparison.
- Judge spending had a hard budget. **Total API spend for the whole project: $1.52.**

### 2.8 The app — `app/serve.py` + `app/index.html`

- **Runtime:** `llama-server` (from llama.cpp) runs the GGUF on the Mac's GPU (Metal) at about 11–18 tokens/s.
A Python server with no extra libraries sits in front of it. It streams answers to the page.
- **Routing:** simple word rules sort each question first:
  - *time word + sky word* ("tonight" + "Jupiter") → **must** use the calculator;
  - *eclipse, meteor shower, ISS, comet* → **fixed honest reply** (the calculator can't do these, and in
  testing the model invented dates even when told not to);
  - anything else → the model decides.
- **Forced tool call:** llama-server's "you must call a tool" option made this model ramble without stopping. So
the server writes the opening of the tool call itself and lets the model fill in the arguments
(`forced_call`).
- **Place correction:** the model knows roughly where towns are, but was 200+ km off for smaller ones (Udaipur,
Rourkela). The server matches the town name in the question against 34,000 GeoNames towns and swaps in the
exact coordinates and time zone.
- **Sky calculator (**`sky/sky.py`**):** Skyfield plus NASA JPL's DE421 tables (they cover 1900–2050). It gives the
height and direction of the Sun, Moon and five naked-eye planets, the Moon's phase, rise and set times, and
the best viewing time that night. A planet counts as "visible" if it's at least 10° up (Mercury 5°) and the
sky is dark enough.
- **Internet switch (off by default):** when on, fact questions get a short Wikipedia summary added to the
prompt, and the answer names the article. If Wikipedia is unreachable, it answers offline and says so.
- **Safety:** the page may only talk to its own server (a Content-Security-Policy header). Requests must be
JSON. All text is shown as plain text.
- **Memory:** only the last 4 question–answer turns are kept, so a long chat never overflows the model's
8,192-token context.

### 2.9 The phone — Qwen3.5-2B in PocketPal

- **Why 2B:** a trained 4B was too slow on the phone and crashed it (8 GB RAM), and on the Mac it scored no
better than the untrained 4B. The trained 2B went from 57.2% to 71.1% on the quiz and runs at 13–17
tokens/s.
- **File-format fix:** our GGUF was saved by a newer llama.cpp that **packs some weights together**. PocketPal's
older llama.cpp couldn't load it. `scripts/unfuse_gguf.py` splits them back apart as raw bytes, without
re-quantizing. The result gives word-for-word the same output as the original.
- **No sky tool on the phone,** so it's for learning. It guesses if asked about tonight's sky.

### 2.10 Sharing it

- A public link comes from **Tailscale Funnel**, which forwards one HTTPS address to the laptop's port.
No router or cloud server is needed.
- The model files are on Hugging Face: `Swastidip/astro-slm`.

---

## 3. Results

| | Untrained 9B | AstroSLM 9B |
|---|---|---|
| MMLU astronomy | 90.1% | **91.4%** |
| Sky tool: correct inputs (20) | 19 | **20** |
| Sky answers (20): right / partly / wrong | 18 / 2 / **0** | 15 / 5 / **0** |
| Speed on MacBook Air M4 | 11–18 tok/s | 11–18 tok/s (training doesn't change speed) |

Neither model got a sky question wrong with the calculator. Training fixed the one bad calculator input, but the
untrained model had more fully right answers.

**Known limits:** dates and counts from memory can be wrong (the Aditya-L1 launch date, Jupiter's moon count).
It repeats some myths (the Great Wall seen from space). Hinglish output is awkward. Location detection fails on
our own Mac because of a macOS 27.0.1 bug; it works on other devices. Windows is untested.
