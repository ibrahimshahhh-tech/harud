# Harud v10 ("Best Quality Kashmiri Speaker"): Stage-3 Studio-Master Polish of kenpath/svara-tts-v1 on Kaggle 2xT4 DDP.
# Resumes directly from v9 (Naar)'s converged LoRA + trained SNAC audio-token embeddings (kernel_sources: kashmiri-svara-ft),
# then polishes exclusively on pristine studio RASA Kashmiri recordings (kashmiri-rasa-snac) at gentle cosine LR=2.5e-5
# for 2 epochs with trainable audio-token embeddings, weight decay, gradient clipping, and strict SNAC frame hygiene.
# Outputs: /kaggle/working/lora_last, /kaggle/working/TAG ("v10"), /kaggle/working/REPORT.txt, /kaggle/working/samples/*.wav

import glob, json, math, os, random, subprocess, sys, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/tmp/hf")
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_CHILD = "LOCAL_RANK" in os.environ

T0 = float(os.environ.setdefault("T0_EPOCH", str(time.time())))
TRAIN_MINUTES = int(os.environ.get("TRAIN_MINUTES", "540"))
LR = float(os.environ.get("LR", "2.5e-5"))
EPOCHS = float(os.environ.get("EPOCHS", "2.0"))
WARMUP = int(os.environ.get("WARMUP", "30"))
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
    snapshot_download("hubertsiuzdak/snac_24khz")
    ngpu = len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines())
    if ngpu >= 2 and os.environ.get("DDP", "1") == "1":
        log(f"{ngpu} GPUs -> torchrun DDP")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ngpu}", os.path.abspath(__file__)])

import numpy as np, pyarrow.parquet as pq, torch, soundfile as sf
import torch.distributed as dist
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
ACCUM = max(1, EFF_ACCUM // WORLD)
torch.cuda.set_device(LOCAL_RANK)
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict
from safetensors.torch import load_file
from snac import SNAC

# Studio-only RASA Kashmiri parquet for maximum acoustic clarity & prosody
data_files = sorted(f for f in glob.glob("/kaggle/input/**/rasa_snac.parquet", recursive=True))
if not data_files:
    data_files = sorted(f for f in glob.glob("/kaggle/input/**/*_snac.parquet", recursive=True) if "_all_" not in os.path.basename(f))
tests = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/test*.tsv", recursive=True)}
prev = sorted(glob.glob("/kaggle/input/**/lora_last/adapter_model.safetensors", recursive=True))
log(f"v10 Studio-Master | data={data_files} | tests={list(tests)} | resume={prev[-1] if prev else 'NONE'} | LR={LR} epochs={EPOCHS} warmup={WARMUP}")

BASE = "kenpath/svara-tts-v1"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map={"": LOCAL_RANK})
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

# Keep all 28,680 SNAC audio-token embeddings + tied lm_head trainable (the key breakthrough from v9)
AUDIO_IDS = list(range(128257, 128264)) + list(range(AUDIO_START, AUDIO_START + 7 * 4096)) + [AUDIO]
lcfg = dict(
    r=RANK,
    lora_alpha=RANK,
    lora_dropout=0.02,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    trainable_token_indices={"embed_tokens": AUDIO_IDS},
    ensure_weight_tying=True,
)
model = get_peft_model(model, LoraConfig(**lcfg))

if prev:
    sd = dict(load_file(prev[-1]))
    for k, v in get_peft_model_state_dict(model).items():
        if k not in sd:
            sd[k] = v
    res = set_peft_model_state_dict(model, sd)
    log(f"resumed v9 LoRA + audio embeddings: {len(sd)} tensors, unexpected={len(res.unexpected_keys)}")

for n, p in model.named_parameters():
    if p.requires_grad:
        p.data = p.data.float()  # fp32 trainable params for clean fp16 AMP unscaling
model.print_trainable_parameters()
log("model ready")


def prompt_ids(speaker, text, style):
    t = f"{speaker}: {text}" + (f" <{style}>" if style else "")
    return [BOS, SOH, AUDIO] + tok(t, add_special_tokens=False).input_ids + [EOH, EOT, SOA, SOS]


raw_rows = [r for f in data_files for r in pq.read_table(f).to_pylist()]
# Strict studio hygiene: valid duration, clean text, exact 7-code SNAC frame alignment
rows = [
    r for r in raw_rows
    if r.get("dur", 0) >= 0.7
    and r.get("text", "").strip()
    and len(r.get("codes", [])) >= 28
    and len(r.get("codes", [])) % 7 == 0
]
log(f"filtered studio rows: {len(rows)}/{len(raw_rows)} | speakers={dict(__import__('collections').Counter(r['speaker'] for r in rows))}")

random.Random(10).shuffle(rows)
examples = []
for r in rows:
    p = prompt_ids(r["speaker"], r["text"], r["style"])
    ids = p + list(r["codes"]) + [EOSP, EOA, EOT]
    if len(ids) <= MAXLEN:
        examples.append((ids, len(p)))
ntok = sum(len(e[0]) for e in examples)
log(f"{len(examples)} studio examples, {ntok / 1e6:.2f}M tokens, {sum(r['dur'] for r in rows) / 3600:.2f} h")

# Length-grouped batches to minimize padding waste
_rng = random.Random(10)
_idx = list(range(len(examples)))
_rng.shuffle(_idx)
groups = []
for k in range(0, len(_idx), BATCH * 50):
    pool = sorted(_idx[k:k + BATCH * 50], key=lambda i: len(examples[i][0]))
    groups += [pool[j:j + BATCH] for j in range(0, len(pool), BATCH)]


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(groups)

    def __getitem__(self, g):
        out = []
        for i in groups[g]:
            ids, np_ = examples[i]
            out.append({"input_ids": ids, "labels": [-100] * np_ + ids[np_:]})
        return out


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
            log(f"step {state.global_step}: {state.global_step * BATCH * ACCUM * WORLD / el:.2f} ex/s, "
                f"~{state.global_step * BATCH * ACCUM * WORLD * ntok / len(examples) / el:.0f} tok/s, loss {loss_val:.4f}")


steps_per_epoch = math.ceil(len(groups) / (ACCUM * WORLD))
args = TrainingArguments(
    output_dir=f"{OUT}/hf",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=WARMUP,
    weight_decay=0.01,
    max_grad_norm=0.5,
    num_train_epochs=EPOCHS,
    fp16=True,
    logging_steps=25,
    save_strategy="no",
    report_to=[],
    dataloader_num_workers=2,
    remove_unused_columns=False,
    optim="adamw_torch",
    ddp_find_unused_parameters=False,
)
trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate, callbacks=[TimeLimit()])
t_train = time.time()
log(f"training v10: {steps_per_epoch} steps/epoch x {EPOCHS} epochs (~{int(steps_per_epoch * EPOCHS)} total steps)")
trainer.train()

if LOCAL_RANK != 0:
    sys.exit(0)

el = time.time() - t_train
st = trainer.state.global_step
os.makedirs(f"{OUT}/lora_last", exist_ok=True)
model.save_pretrained(f"{OUT}/lora_last")
open(f"{OUT}/TAG", "w").write("v10\n")
losses = [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h]
rep = (
    f"Harud v10 Studio-Master\n"
    f"steps={st} in {el / 60:.1f} min ({st / max(el, 1) * 60:.1f} steps/min) on {WORLD} GPU\n"
    f"first_losses={losses[:3]} last_losses={losses[-5:]}\n"
)
open(f"{OUT}/REPORT.txt", "w").write(rep)
log(rep)

# ---- Generate held-out studio listening samples (testA, testB, and all 7 emotions) ----
model.eval()
model = model.merge_and_unload().half()
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to("cuda")


def say(speaker, text, style, path):
    ids = torch.tensor([prompt_ids(speaker, text, style)], device="cuda")
    with torch.inference_mode():
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=2048,
            do_sample=True,
            temperature=0.45,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=[EOSP, EOT],
            pad_token_id=PAD,
        )
    gen = [t for t in out[0, ids.shape[1]:].tolist() if t >= AUDIO_START]
    gen = gen[: len(gen) // 7 * 7]
    c = [t - AUDIO_START - (i % 7) * 4096 for i, t in enumerate(gen)]
    if not c or min(c) < 0 or max(c) > 4095:
        return 0.0
    l1, l2, l3 = [], [], []
    for f in range(len(c) // 7):
        q = c[7 * f: 7 * f + 7]
        l1 += [q[0]]
        l2 += [q[1], q[4]]
        l3 += [q[2], q[3], q[5], q[6]]
    with torch.inference_mode():
        w = snac.decode([torch.tensor([l], device="cuda") for l in (l1, l2, l3)]).squeeze().float().cpu().numpy()
    sf.write(path, w, 24000, "PCM_16")
    return len(w) / 24000


os.makedirs(f"{OUT}/samples", exist_ok=True)
for name in ("testA.tsv", "testB.tsv"):
    if name in tests:
        for line in open(tests[name], encoding="utf-8"):
            uid, _, _, text = line.rstrip("\n").split("\t", 3)
            d = say("Kashmiri (Male)", text, "", f"{OUT}/samples/{uid}.wav")
            log(f"{uid}: {d:.2f}s")
if "testA.tsv" in tests:
    emo_text = open(tests["testA.tsv"], encoding="utf-8").readline().rstrip("\n").split("\t", 3)[3]
    for spk in ("Kashmiri (Male)", "Kashmiri (Female)"):
        for sty in ("", "happy", "sad", "anger", "fear", "surprise", "disgust"):
            d = say(spk, emo_text, sty, f"{OUT}/samples/emo_{spk.split('(')[1][0]}_{sty or 'neutral'}.wav")
            log(f"emotion {spk} {sty or 'neutral'}: {d:.2f}s")
log("v10 DONE!")
