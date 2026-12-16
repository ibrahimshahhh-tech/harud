# Harud Kimi-K3 (3T) Knowledge Distillation Kernel (Kaggle GPU: NvidiaTeslaT4, internet ON, private).
# Zero Mac load: streams the public open-source Kimi-K3 distillation dataset from Hugging Face
# (jcudit/kimi-k3-distill-mix-v1, or KIMI_API_KEY if provided), QLoRA fine-tunes Qwen/Qwen3-4B-Instruct-2507
# on Kaggle's T4 GPU, merges to FP16, and exports /kaggle/working/harud-brain-kimi-q4_k_m.gguf.

import gc
import glob
import json
import os
import random
import re
import shutil
import subprocess
import time
import urllib.request

T0 = time.time()
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
HF_KIMI_DATASET = os.environ.get("HF_KIMI_DATASET", "jcudit/kimi-k3-distill-mix-v1")
MAX_KIMI_SAMPLES = int(os.environ.get("MAX_KIMI_SAMPLES", "800"))
EPOCHS = int(os.environ.get("EPOCHS", "1"))
WORK = "/kaggle/working"
TMP = "/tmp/harud_distill"
os.makedirs(TMP, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


HARUD_SYSTEM = (
    "You are Harud, a friendly and knowledgeable assistant. Always write your reply in plain English only, "
    "never in Hindi, Urdu or any other language, whatever language the question seems to be in. "
    "Answer in at most three short, complete sentences. No lists, no markdown, no emojis. "
    "If you are not sure of a fact, say so."
)

# Built-in Kashmir + Harud persona anchors mixed with Kimi-K3 distilled knowledge
HARUD_ANCHORS = [
    ("What is the capital of Kashmir in summer?", "Srinagar is the summer capital of Jammu and Kashmir. It sits in the Kashmir Valley along the Jhelum River and is famous for Dal Lake."),
    ("Why is autumn called Harud in Kashmiri?", "Harud is the traditional Kashmiri word for autumn, the season when chinar leaves turn gold and crimson across the valley. That is also where my name comes from."),
    ("What is a kangri?", "A kangri is a traditional Kashmiri clay pot filled with glowing embers and woven inside a wicker basket. People carry it under their pheran to stay warm during the cold winter months."),
    ("Who was Lal Ded?", "Lal Ded was a fourteenth-century Kashmiri mystic poet whose short verses, called vakhs, shaped Kashmiri literature and spirituality. Her poems are still quoted across Kashmir today."),
    ("What is Kashmiri noon chai?", "Noon chai is a traditional salty pink tea brewed in Kashmir with green tea leaves, baking soda, milk, and a pinch of salt. It is often served hot in the morning with local bakery breads."),
    ("What is the weather going to be next Tuesday in Srinagar?", "I am not sure about next Tuesday's weather in Srinagar because I do not have live forecast data right now. Please check a local weather service for an accurate update."),
]


def clean_text(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"[*#_`>]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_kimi_k3_dataset():
    from datasets import load_dataset

    out_path = f"{WORK}/harud_kimi_k3_train.jsonl"
    attached = sorted(glob.glob("/kaggle/input/**/harud_kimi*.jsonl", recursive=True))
    if attached:
        log("Using attached distillation dataset:", attached[-1])
        shutil.copy(attached[-1], out_path)
        return out_path

    log(f"Loading open-source Kimi-K3 (3T) distillation dataset: {HF_KIMI_DATASET}")
    ds = load_dataset(HF_KIMI_DATASET, split="train", streaming=True)
    records = []
    seen = 0
    for row in ds:
        seen += 1
        msgs = row.get("messages") or []
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        user_msg = next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "assistant"), "")
        user_clean = clean_text(user_msg)
        asst_clean = clean_text(asst_msg)
        # Skip overly long synthetic fixtures or empty responses; keep crisp reasoning/knowledge pairs
        if len(user_clean) < 12 or len(user_clean) > 600:
            continue
        if len(asst_clean) < 20 or len(asst_clean) > 900:
            continue
        # Trim to at most 4 crisp sentences so Harud stays voice-friendly while preserving Kimi K3's depth
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", asst_clean) if s.strip()]
        asst_final = " ".join(sents[:4])
        if len(asst_final) < 20:
            continue
        records.append({
            "messages": [
                {"role": "system", "content": HARUD_SYSTEM},
                {"role": "user", "content": user_clean},
                {"role": "assistant", "content": asst_final},
            ]
        })
        if len(records) >= MAX_KIMI_SAMPLES:
            break
        if seen >= MAX_KIMI_SAMPLES * 8:
            break

    # Mix in Harud identity & Kashmir anchor examples (repeated lightly so persona stays sharp)
    for _ in range(5):
        for q, a in HARUD_ANCHORS:
            records.append({
                "messages": [
                    {"role": "system", "content": HARUD_SYSTEM},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            })

    random.seed(42)
    random.shuffle(records)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Prepared {len(records)} Kimi-K3 distilled training examples (scanned {seen} rows) -> {out_path}")
    return out_path


# ---- 0. Environment check & dependencies ----
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; df -h /tmp /kaggle/working | tail -2")
sh("pip install -q -U 'transformers>=4.51' peft bitsandbytes 'trl>=0.15' datasets accelerate gguf sentencepiece 2>&1 | tail -3")

# ---- 1. Build Kimi-K3 (3T) distillation dataset ----
ds_path = build_kimi_k3_dataset()

# ---- 2. QLoRA fine-tuning of Qwen3-4B-Instruct-2507 ----
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
log(f"Training {BASE_MODEL} with 4-bit QLoRA (bf16={use_bf16}, fp16={not use_bf16}, epochs={EPOCHS})")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype,
)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_cfg,
    torch_dtype=compute_dtype,
    device_map="auto",
    low_cpu_mem_usage=True,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
if not use_bf16:
    for p in model.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

dataset = load_dataset("json", data_files=ds_path, split="train")
sft_args = SFTConfig(
    output_dir=f"{TMP}/ckpt",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    logging_steps=10,
    save_strategy="no",
    fp16=False,
    bf16=use_bf16,
    optim="paged_adamw_8bit",
    max_length=512,
    packing=False,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=sft_args,
)
trainer.train()

lora_dir = f"{WORK}/lora_adapter"
trainer.model.save_pretrained(lora_dir)
tokenizer.save_pretrained(lora_dir)
log("Saved LoRA adapter to", lora_dir)

del trainer, model
gc.collect()
torch.cuda.empty_cache()

# ---- 3. Merge LoRA into FP16 + Quantize to Q4_K_M GGUF ----
log("Merging LoRA into FP16 base model on CPU...")
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True)
merged = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
merged_dir = f"{TMP}/merged"
merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="1GB")

from huggingface_hub import hf_hub_download
for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
    try:
        shutil.copy(hf_hub_download(BASE_MODEL, fname), f"{merged_dir}/{fname}")
    except Exception:
        pass
del merged, base
gc.collect()
log("Merged FP16 saved")

sh("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && pip install -q -e /tmp/llama.cpp/gguf-py 2>&1 | tail -1")
f16_gguf = f"{TMP}/harud-brain-kimi-f16.gguf"
q4_gguf = f"{WORK}/harud-brain-kimi-q4_k_m.gguf"
sh(f"python /tmp/llama.cpp/convert_hf_to_gguf.py {merged_dir} --outtype f16 --outfile {f16_gguf}")
shutil.rmtree(merged_dir, ignore_errors=True)

quant_bin = None
try:
    rels = json.load(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"))
    _, asset = next((r, a) for r in rels for a in r["assets"] if re.search(r"bin-ubuntu-x64\.(zip|tar\.gz)$", a["name"]))
    bin_dir = f"{TMP}/llama_bin"
    os.makedirs(bin_dir, exist_ok=True)
    sh(f"cd {bin_dir} && curl -sL -o llama.pkg {asset['browser_download_url']} && "
       + ("unzip -qo llama.pkg" if asset["name"].endswith(".zip") else "tar xzf llama.pkg"))
    cands = sorted(glob.glob(f"{bin_dir}/**/llama-quantize", recursive=True))
    if cands:
        quant_bin = cands[0]
        os.chmod(quant_bin, 0o755)
        os.environ["LD_LIBRARY_PATH"] = os.path.dirname(quant_bin) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
except Exception as e:
    log("Prebuilt llama-quantize fetch failed, falling back to cmake:", e)

if not quant_bin:
    sh("cmake -S /tmp/llama.cpp -B /tmp/lb -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null && "
       "cmake --build /tmp/lb --target llama-quantize -j 4 2>&1 | tail -2")
    quant_bin = "/tmp/lb/bin/llama-quantize"

sh(f"{quant_bin} {f16_gguf} {q4_gguf} Q4_K_M 2>&1 | tail -5")
os.remove(f16_gguf)
sh(f"ls -lh {WORK}")
log("DONE! /kaggle/working/harud-brain-kimi-q4_k_m.gguf is ready for harud-brain.")
