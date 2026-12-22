#!/usr/bin/env bash
# Kaggle round trip for the training run. Run from anywhere:
#   train/push.sh data     # create (first time) or version the private dataset <user>/astro-slm-data
#   train/push.sh kernel   # push train.py as a GPU T4 script kernel and start it
#   train/push.sh status   # queued / running / complete / error
#   train/push.sh fetch    # download adapter/, gguf/, train_log.json and the run log into models/kaggle/
#
# Creds come from astro-slm/.env, never printed: KAGGLE_API_TOKEN (new-style token) or
# KAGGLE_USERNAME + KAGGLE_KEY (legacy kaggle.json style). KAGGLE_USERNAME is needed either way: it names
# the dataset and kernel. Training knobs pass through to the kernel, e.g.
#   MAX_STEPS=30 SKIP_GGUF=1 train/push.sh kernel            # smoke run
#   MODEL_ID=unsloth/Qwen3-8B train/push.sh kernel          # fallback model
# NAME gives a run its own notebook (astro-slm-train-<NAME>) and folder (models/<NAME>), so runs can overlap:
#   NAME=2b MODEL_ID=unsloth/Qwen3.5-2B LR=5e-5 train/push.sh kernel   # then NAME=2b for status and fetch
#
# If the GGUF export fails on Kaggle, convert the adapter locally (llama.cpp's brew build has no converter):
#   git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
#   uv run --no-project --with "transformers>=5" --with torch --with gguf --with sentencepiece --with safetensors \
#     python /tmp/llama.cpp/convert_lora_to_gguf.py models/kaggle/adapter \
#     --base-model-id unsloth/Qwen3.5-9B --outtype f16 --outfile models/astro-lora-f16.gguf
#   llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf --lora models/astro-lora-f16.gguf ...
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

set -a; [ -f .env ] && . ./.env; set +a
# Prefer the new-style token: the legacy KAGGLE_KEY alone was rejected for this account.
if [ -n "${KAGGLE_API_TOKEN:-}" ]; then unset KAGGLE_KEY; else unset KAGGLE_API_TOKEN; fi
if [ -z "${KAGGLE_USERNAME:-}" ] || { [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -z "${KAGGLE_KEY:-}" ]; }; then
  echo "Set KAGGLE_USERNAME and KAGGLE_API_TOKEN (or KAGGLE_KEY) in astro-slm/.env" >&2; exit 1
fi
K="uvx --with six kaggle"   # kaggle 2.2.5 forgets to declare its 'six' dependency
U="$(echo "$KAGGLE_USERNAME" | tr '[:upper:]' '[:lower:]')"   # Kaggle refs are lowercase
STAGE="$ROOT/out/kaggle"
KERNEL="astro-slm-train${NAME:+-$NAME}"
OUT="models/${NAME:-kaggle}"

case "${1:-}" in
  data)
    D="${DATA_DIR:-data/final}"   # DATA_DIR=out/smoke for a smoke run before the real data exists
    for f in train valid; do [ -s "$D/$f.jsonl" ] || { echo "missing $D/$f.jsonl" >&2; exit 1; }; done
    rm -rf "$STAGE/data"; mkdir -p "$STAGE/data"
    cp "$D/train.jsonl" "$D/valid.jsonl" "$STAGE/data/"   # test.jsonl stays home: held out
    cat > "$STAGE/data/dataset-metadata.json" <<EOF
{"title": "astro-slm-data", "id": "$U/astro-slm-data", "licenses": [{"name": "CC-BY-SA-4.0"}]}
EOF
    $K datasets version -p "$STAGE/data" -m "update $(date +%F_%H%M)" 2>/dev/null \
      || $K datasets create -p "$STAGE/data"
    echo "Kaggle needs a minute to process the dataset before the kernel can mount it."
    ;;
  kernel)
    rm -rf "$STAGE/kernel"; mkdir -p "$STAGE/kernel"
    sed "s/KAGGLE_USERNAME/$U/g; s/astro-slm-train/$KERNEL/g" train/kernel-metadata.json > "$STAGE/kernel/kernel-metadata.json"
    { echo "import os"
      for v in MODEL_ID MAX_STEPS TRAIN_HOURS SKIP_GGUF LR EPOCHS SKY_REPEAT; do
        [ -n "${!v:-}" ] && echo "os.environ['$v'] = '${!v}'"
      done
      cat train/train.py; } > "$STAGE/kernel/train.py"
    $K kernels push -p "$STAGE/kernel" --accelerator NvidiaTeslaT4
    echo "Started. Check with: train/push.sh status"
    ;;
  status)
    $K kernels status "$U/$KERNEL"
    ;;
  fetch)
    mkdir -p "$OUT"
    $K kernels output "$U/$KERNEL" -p "$OUT" -o
    ls -la "$OUT" "$OUT"/* 2>/dev/null | head -40
    ;;
  *)
    sed -n '2,7p' "$0"; exit 1
    ;;
esac
