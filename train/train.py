"""AstroSLM QLoRA fine-tune. Runs as a Kaggle *script* kernel on a T4 (see push.sh).

Data: Kaggle dataset `<user>/astro-slm-data` with train.jsonl / valid.jsonl from scripts/build_splits.py.
Outputs in /kaggle/working: adapter/ (LoRA, saved first), gguf/*Q4_K_M.gguf (best effort), train_log.json.

Knobs (env vars, all optional):
  MODEL_ID     unsloth/Qwen3.5-9B (default) | unsloth/Qwen3-8B (fallback if 4-bit Qwen3.5 trains badly)
  MAX_STEPS    -1 = one full epoch; set e.g. 30 for a smoke run
  TRAIN_HOURS  wall-clock budget for training, counted from kernel start (default 8.0)
  SKIP_GGUF    1 = only save the adapter
  LR           learning rate (default 2e-4)
  EPOCHS       passes over the data (default 1)
  SKY_REPEAT   show each sky_tool row this many times per epoch (default 1)

Local check (CPU, tokenizer only, no weights):
  uv run --no-project --with "transformers>=5" --with torch --with unsloth_zoo python train/train.py --check FILE.jsonl
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

T0 = time.time()
MODEL_ID = os.environ.get("MODEL_ID", "unsloth/Qwen3.5-9B")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))
TRAIN_HOURS = float(os.environ.get("TRAIN_HOURS", "8.0"))
SKIP_GGUF = os.environ.get("SKIP_GGUF") == "1"
EPOCHS = int(os.environ.get("EPOCHS", "1"))
SKY_REPEAT = int(os.environ.get("SKY_REPEAT", "1"))
MAX_SEQ = 2048
EVAL_ROWS = 200  # valid rows used for periodic eval loss; full valid is too slow on a T4
WORK = "/kaggle/working"
# Qwen chat format. Tool results render as "<|im_start|>user\n<tool_response>...", so they count as
# instruction (masked); assistant tool calls and final answers count as response (trained).
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"


def load_rows(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    for r in rows:
        for m in r["messages"]:
            # OpenAI format stores arguments as a JSON string; the Qwen3.5 template only renders a dict
            # (a string silently renders as a call with no parameters).
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
    return rows


def render(tok, row):
    # enable_thinking=False only changes the generation prompt; for training turns the Qwen3.5 template
    # already writes an empty "<think>\n\n</think>\n\n" before the answer, matching non-thinking inference.
    return tok.apply_chat_template(row["messages"], tools=row.get("tools") or None, tokenize=False,
                                   enable_thinking=False)


def check(path):
    """Render fake rows with the real tokenizer and show which tokens get trained."""
    from transformers import AutoTokenizer
    from unsloth_zoo.dataset_utils import train_on_responses_only
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    masker = train_on_responses_only(None, instruction_part=INSTRUCTION_PART, response_part=RESPONSE_PART,
                                     tokenizer=tok, return_function=True)
    for row in load_rows(path):
        text = render(tok, row)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        labels = masker({"input_ids": [ids]})["labels"][0]
        labels = labels.tolist() if hasattr(labels, "tolist") else labels
        trained = tok.decode([i for i, l in zip(ids, labels) if l != -100])
        print(f"--- {row['category']}: {len(ids)} tokens, {sum(l != -100 for l in labels)} trained")
        print(text)
        print(">>> TRAINED TEXT:\n" + trained)
        answers = [m for m in row["messages"] if m["role"] == "assistant"]
        # every assistant answer is trained; nothing from system/user/tool leaks into the loss
        assert all((m.get("content") or "").strip() in trained for m in answers)
        assert all(m["content"].strip() not in trained for m in row["messages"]
                   if m["role"] in ("system", "user", "tool") and m["content"].strip())
        for m in answers:
            for tc in m.get("tool_calls") or []:
                for k, v in tc["function"]["arguments"].items():
                    assert f"<parameter={k}>\n{v}\n</parameter>" in trained, (k, v)
    print("CHECK OK")


def install():
    # Mirrors Unsloth's Kaggle Qwen3.5 notebook (Dec 2026). Pins torch to Kaggle's build so CUDA stays matched.
    import torch, torchvision  # noqa: F401  (preinstalled on Kaggle)
    pin = lambda m: f"{m.__name__}=={m.__version__.split('+')[0]}"
    if not shutil.which("uv"):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
    uv = ["uv", "pip", "install", "-q", "--python", sys.executable]
    run = lambda *a: subprocess.check_call(uv + list(a))
    run(pin(torch), pin(torchvision), "bitsandbytes", "xformers", "unsloth")
    run("triton", "huggingface_hub>=0.34.0", "datasets>=4.7.0,<5.0.0")
    tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    run("--no-deps", "--upgrade", "torchao>=0.16.0" if tv >= (2, 10) else "torchao>=0.16.0,<0.18.0")
    run("transformers==5.18.0")
    run("--no-deps", "trl==1.15.0")
    run("--no-deps", "--upgrade", "unsloth>=2026.11.13", "unsloth_zoo>=2026.11.13")
    run("gguf>=0.17.0")


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found under /kaggle/input: attach the astro-slm-data dataset"
    return hits[0]


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # T4 x2 machine: Unsloth trains on one GPU
    install()
    from unsloth import FastLanguageModel, is_bf16_supported  # must import before trl/transformers
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(MODEL_ID, max_seq_length=MAX_SEQ, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
        # all linear layers: attention + MLP, plus Qwen3.5's linear-attention (Gated DeltaNet) projections
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                        "in_proj_qkv", "in_proj_z", "out_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407, max_seq_length=MAX_SEQ)
    print(f"{MODEL_ID} loaded, {torch.cuda.memory_allocated() / 1024**3:.1f} GB on GPU")

    tok = getattr(tokenizer, "tokenizer", tokenizer)  # Qwen3.5 may come back as a multimodal processor

    def to_ds(rows):
        texts = [render(tok, r) for r in rows]
        lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        keep = [(t, n) for t, n in zip(texts, lens) if n <= MAX_SEQ]
        print(f"  {len(keep)}/{len(texts)} rows fit {MAX_SEQ} tokens, {sum(n for _, n in keep):,} tokens total")
        return Dataset.from_list([{"text": t} for t, _ in keep])

    rows = load_rows(find_input("train.jsonl"))
    rows += [r for r in rows if r["category"] == "sky_tool"] * (SKY_REPEAT - 1)
    print("train:"); train_ds = to_ds(rows)
    print("valid:"); eval_ds = to_ds(load_rows(find_input("valid.jsonl"))[:EVAL_ROWS])

    per_dev, accum = 1, 16  # effective batch 16; batch 1 keeps a 9B 4-bit model inside 15 GB
    steps = MAX_STEPS if MAX_STEPS > 0 else -(-len(train_ds) // (per_dev * accum)) * EPOCHS
    eval_every = max(20, steps // 6)
    print(f"plan: {steps} steps, eval every {eval_every}, budget {TRAIN_HOURS} h from kernel start")

    class Budget(TrainerCallback):
        """Prints an ETA after 5 steps and stops training before the time budget runs out."""
        def on_step_end(self, args, state, control, **kw):
            if state.global_step == 1:
                self.t1 = time.time()
            elif state.global_step == 6:
                per = (time.time() - self.t1) / 5
                end = time.time() + per * (state.max_steps - 6) - T0
                print(f"ETA: {per:.1f} s/step -> training ends at {end / 3600:.2f} h after kernel start"
                      + ("  (OVER BUDGET: will stop early)" if end > TRAIN_HOURS * 3600 else ""), flush=True)
            if time.time() - T0 > TRAIN_HOURS * 3600:
                print(f"time budget hit at step {state.global_step}/{state.max_steps}: stopping", flush=True)
                control.should_training_stop = True
            return control

    bf16 = is_bf16_supported()  # False on T4 -> fp16
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=eval_ds,
        callbacks=[Budget()],
        args=SFTConfig(
            dataset_text_field="text", max_length=MAX_SEQ,
            per_device_train_batch_size=per_dev, gradient_accumulation_steps=accum, per_device_eval_batch_size=1,
            num_train_epochs=EPOCHS, max_steps=MAX_STEPS, learning_rate=float(os.environ.get("LR", "2e-4")),
            lr_scheduler_type="cosine", warmup_steps=max(1, steps // 20), optim="adamw_8bit", weight_decay=0.001,
            fp16=not bf16, bf16=bf16, logging_steps=5, eval_strategy="steps", eval_steps=eval_every,
            save_strategy="no", seed=3407, output_dir="/tmp/outputs", report_to="none"))
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART, response_part=RESPONSE_PART)

    stats = trainer.train()
    print(f"trained in {stats.metrics['train_runtime'] / 60:.1f} min, "
          f"peak GPU {torch.cuda.max_memory_reserved() / 1024**3:.1f} GB")

    # (a) adapter first: a few hundred MB, survives anything that goes wrong below
    adapter = f"{WORK}/adapter"
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    json.dump({"model_id": MODEL_ID, "metrics": stats.metrics, "log_history": trainer.state.log_history},
              open(f"{WORK}/train_log.json", "w"), indent=1)
    print(f"adapter saved to {adapter}", flush=True)

    # (b) GGUF Q4_K_M. The merged fp16 model and f16 GGUF (~18 GB each) go to /tmp: /kaggle/working caps at
    # 20 GB, so only the final ~5.5 GB Q4_K_M file is moved there.
    if SKIP_GGUF:
        return
    os.system("df -h /tmp /kaggle/working")
    try:
        model.save_pretrained_gguf("/tmp/astro_gguf", tokenizer, quantization_method="q4_k_m")
        os.makedirs(f"{WORK}/gguf", exist_ok=True)
        for f in glob.glob("/tmp/astro_gguf*/**/*.gguf", recursive=True) + glob.glob("/tmp/astro_gguf*.gguf"):
            if "q4_k_m" in os.path.basename(f).lower():
                shutil.move(f, f"{WORK}/gguf/astro-slm-{os.path.basename(f)}")
        print("GGUF:", os.listdir(f"{WORK}/gguf"))
    except Exception:
        traceback.print_exc()
        print("GGUF export failed; adapter is safe. Convert it locally instead (see train/push.sh).")
    os.system("df -h /tmp /kaggle/working")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check(sys.argv[sys.argv.index("--check") + 1])
    else:
        main()
