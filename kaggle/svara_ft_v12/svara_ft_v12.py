# Harud v12 ("Refined Studio + All 63+ Voices + Expanded Kashmiri Songs") on Kaggle 2xT4 DDP.
# Resumes directly from Harud v11 (kernel_sources: harud-v11-speaker), applying an ultra-gentle
# voice refinement pass (LR=1.2e-5, weight_decay=0.015, max_grad_norm=0.4, strict duration & SNAC hygiene):
#   - RASA Studio Male & Female upsampled 4x (maximum studio clarity, natural breathing & emotions)
#   - All 61 IndicVoices Valley speakers balanced & length-cleaned (1.0s-13.5s, eliminates runaways)
#   - +3,504 HF spoken Kashmiri clips (kashmiri-hf-snac)
#   - Expanded 11-collection Demucs vocal-isolated Kashmiri folk songs, Wanwun & Sufi kalam (2x under <singing>)
# Outputs: /kaggle/working/lora_last, /kaggle/working/TAG ("v12"), /kaggle/working/REPORT.txt

import collections, glob, json, math, os, random, subprocess, sys, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/tmp/hf")
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_CHILD = "LOCAL_RANK" in os.environ

T0 = float(os.environ.setdefault("T0_EPOCH", str(time.time())))
TRAIN_MINUTES = int(os.environ.get("TRAIN_MINUTES", "540"))
LR = float(os.environ.get("LR", "1.2e-5"))
EPOCHS = float(os.environ.get("EPOCHS", "1.0"))
WARMUP = int(os.environ.get("WARMUP", "40"))
RANK, MAXLEN, BATCH, EFF_ACCUM = 64, 1800, 1, 16
OUT = "/kaggle/working"
BOS, EOT, SOS, EOSP, SOH, EOH, SOA, EOA, AUDIO, PAD = 128000, 128009, 128257, 128258, 128259, 128260, 128261, 128262, 156939, 128263
AUDIO_START = 128266


def log(m):
    if LOCAL_RANK == 0:
        print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def sh(c):
    print(f"$ {c}", flush=True)
    subprocess.run(c, shell=True, check=True)


if not IS_CHILD:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv; python --version")
    sh("pip install -q snac peft 'transformers>=4.46' accelerate 2>&1 | tail -2; pip uninstall -y -q torchao")
    from huggingface_hub import snapshot_download
    snapshot_download("kenpath/svara-tts-v1")
    ngpu = len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines())
    if ngpu >= 2 and os.environ.get("DDP", "1") == "1":
        log(f"{ngpu} GPUs -> torchrun DDP")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ngpu}", os.path.abspath(__file__)])

import numpy as np, pyarrow.parquet as pq, torch
import torch.distributed as dist
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
ACCUM = max(1, EFF_ACCUM // WORLD)
torch.cuda.set_device(LOCAL_RANK)
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict
from safetensors.torch import load_file

data_files = sorted(f for f in glob.glob("/kaggle/input/**/*_snac.parquet", recursive=True) if "_all_" not in os.path.basename(f))
prev = sorted(glob.glob("/kaggle/input/**/lora_last/adapter_model.safetensors", recursive=True))
log(f"v12 Voice Refinement | data={data_files} | resume={prev[-1] if prev else 'NONE'} | LR={LR}")

BASE = "kenpath/svara-tts-v1"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map={"": LOCAL_RANK})
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

AUDIO_IDS = list(range(128257, 128264)) + list(range(AUDIO_START, AUDIO_START + 7 * 4096)) + [AUDIO]
model = get_peft_model(model, LoraConfig(
    r=RANK, lora_alpha=RANK, lora_dropout=0.02, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    trainable_token_indices={"embed_tokens": AUDIO_IDS}, ensure_weight_tying=True,
))
if prev:
    sd = dict(load_file(prev[-1]))
    for k, v in get_peft_model_state_dict(model).items():
        if k not in sd:
            sd[k] = v
    res = set_peft_model_state_dict(model, sd)
    log(f"resumed v11 LoRA + audio embeddings: {len(sd)} tensors, unexpected={len(res.unexpected_keys)}")
for n, p in model.named_parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()


def prompt_ids(speaker, text, style):
    t = f"{speaker}: {text}" + (f" <{style}>" if style else "")
    return [BOS, SOH, AUDIO] + tok(t, add_special_tokens=False).input_ids + [EOH, EOT, SOA, SOS]


rows = []
for f in data_files:
    bn = os.path.basename(f)
    # Strict voice refinement hygiene: 1.0s-13.5s clean clips, valid 7-code SNAC alignment
    part = [
        r for r in pq.read_table(f).to_pylist()
        if 1.0 <= r.get("dur", 0) <= 13.5
        and r.get("text", "").strip()
        and len(r.get("codes", [])) >= 42
        and len(r.get("codes", [])) % 7 == 0
    ]
    if "rasa_snac" in bn:
        rep = 4
    elif "songs_ks_snac" in bn:
        rep = 2
    else:
        rep = 1
    log(f"  {bn}: {len(part)} clean clips (x{rep})")
    for _ in range(rep):
        rows.extend(part)

random.Random(12).shuffle(rows)
examples = []
for r in rows:
    p = prompt_ids(r["speaker"], r["text"], r.get("style") or "")
    ids = p + list(r["codes"]) + [EOSP, EOA, EOT]
    if len(ids) <= MAXLEN:
        examples.append((ids, len(p)))
ntok = sum(len(e[0]) for e in examples)
log(f"TOTAL v12 refined dataset: {len(examples)} examples, {ntok / 1e6:.2f}M tokens")

_rng = random.Random(12)
_idx = list(range(len(examples)))
_rng.shuffle(_idx)
groups = []
for k in range(0, len(_idx), BATCH * 50):
    pool = sorted(_idx[k:k + BATCH * 50], key=lambda i: len(examples[i][0]))
    groups += [pool[j:j + BATCH] for j in range(0, len(pool), BATCH)]


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(groups)
    def __getitem__(self, g):
        return [{"input_ids": examples[i][0], "labels": [-100] * examples[i][1] + examples[i][0][examples[i][1]:]} for i in groups[g]]


def collate(b):
    b = b[0]
    L = max(len(x["input_ids"]) for x in b)
    return {
        "input_ids": torch.tensor([x["input_ids"] + [PAD] * (L - len(x["input_ids"])) for x in b]),
        "labels": torch.tensor([x["labels"] + [-100] * (L - len(x["labels"])) for x in b]),
        "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in b]),
    }


class TimeLimit(__import__("transformers").TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        stop = torch.tensor([float((time.time() - T0) / 60 > TRAIN_MINUTES + 25)], device="cuda")
        if WORLD > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item():
            control.should_training_stop = True
        if state.global_step and state.global_step % 300 == 0 and LOCAL_RANK == 0:
            model.save_pretrained(f"{OUT}/lora_last")
        if state.global_step and state.global_step % 25 == 0:
            el = time.time() - t_train
            loss_val = state.log_history[-1].get("loss", float("nan")) if state.log_history else float("nan")
            log(f"step {state.global_step}: {state.global_step * BATCH * ACCUM * WORLD / el:.2f} ex/s, loss {loss_val:.4f}")


args = TrainingArguments(
    output_dir=f"{OUT}/hf", per_device_train_batch_size=1, gradient_accumulation_steps=ACCUM,
    learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=WARMUP, weight_decay=0.015, max_grad_norm=0.4,
    num_train_epochs=EPOCHS, fp16=True, logging_steps=25, save_strategy="no", report_to=[],
    dataloader_num_workers=2, remove_unused_columns=False, optim="adamw_torch", ddp_find_unused_parameters=False,
)
trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate, callbacks=[TimeLimit()])
t_train = time.time()
trainer.train()

if LOCAL_RANK != 0:
    sys.exit(0)
os.makedirs(f"{OUT}/lora_last", exist_ok=True)
model.save_pretrained(f"{OUT}/lora_last")
open(f"{OUT}/TAG", "w").write("v12\n")
losses = [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h]
open(f"{OUT}/REPORT.txt", "w").write(f"Harud v12 Refined Voices+Songs | steps={trainer.state.global_step} | first={losses[:3]} last={losses[-5:]}\n")
log("v12 VOICE REFINEMENT DONE!")
