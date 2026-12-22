# AstroSLM — References

Team Star Warriors · COSMOTHON 2026 · Small language model for astronomy

**Our work**

- Models (9B laptop + 2B phone, GGUF): https://huggingface.co/Swastidip/astro-slm

## Where our data came from

| Dataset | What we took | Licence | Link |
|---|---|---|---|
| Wikipedia (English) | 2,131 astronomy articles | CC BY-SA 4.0 | https://en.wikipedia.org/ |
| NASA NSSDCA Planetary Fact Sheets | 26 fact sheets | Public domain | https://nssdc.gsfc.nasa.gov/planetary/factsheet/ |
| ESA/Webb releases | 129 science releases | CC BY 4.0 | https://esawebb.org/news/ |
| arXiv astro-ph abstracts | 1,000 abstracts (first test run only, not in the final model) | CC0 | https://arxiv.org/archive/astro-ph |
| GeoNames, towns of 15,000+ people | 34,295 towns, for place names | CC BY 4.0 | https://www.geonames.org/ |
| NASA JPL DE421 | Sun, Moon and planet positions, 1900–2050 | Public domain | https://ssd.jpl.nasa.gov/planets/eph_export.html |
| MMLU astronomy | 152-question quiz, used only to test | MIT | https://huggingface.co/datasets/cais/mmlu |

Every training example keeps the link to the article it came from.

## Research papers

- LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021): https://arxiv.org/abs/2106.09685
- QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023): https://arxiv.org/abs/2305.14314
- Measuring Massive Multitask Language Understanding, MMLU (Hendrycks et al., 2021): https://arxiv.org/abs/2009.03300

## Models

- Qwen3.5-9B, base for the laptop model: https://huggingface.co/Qwen/Qwen3.5-9B
- Qwen3.5-2B, base for the phone model: https://huggingface.co/Qwen/Qwen3.5-2B

## AI tools

- Qwen3-235B-A22B-Instruct-2507, wrote the training Q&A and graded the tests: https://openrouter.ai/qwen/qwen3-235b-a22b-2507
- Claude Code, coding help: https://www.anthropic.com/claude-code
- Kokoro TTS, voice for the backup video: https://huggingface.co/hexgrad/Kokoro-82M

## APIs

- OpenRouter API, to call the 235B model: https://openrouter.ai/docs
- Wikipedia / MediaWiki API, data collection and the Internet switch: https://www.mediawiki.org/wiki/API:Search
- arXiv API: https://info.arxiv.org/help/api/index.html

## Code libraries

- Unsloth, 4-bit fine-tuning: https://github.com/unslothai/unsloth
- Hugging Face TRL, training loop: https://github.com/huggingface/trl
- Hugging Face Transformers: https://github.com/huggingface/transformers
- PyTorch: https://pytorch.org/
- llama.cpp, runs the model on the Mac: https://github.com/ggml-org/llama.cpp
- Skyfield, the sky calculator: https://rhodesmill.org/skyfield/
- mwparserfromhell, cleans Wikipedia text: https://github.com/earwig/mwparserfromhell
- NumPy: https://numpy.org/

## Other tools

- Kaggle, free T4 GPU for training: https://www.kaggle.com/
- PocketPal, runs the model on the phone: https://github.com/a-ghorbani/pocketpal-ai
- Tailscale Funnel, public link to the laptop: https://tailscale.com/kb/1223/funnel
- scrcpy, phone screen on the Mac: https://github.com/Genymobile/scrcpy
- uv, Python setup: https://github.com/astral-sh/uv
