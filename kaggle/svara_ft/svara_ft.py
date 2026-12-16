# Fine-tune kenpath/svara-tts-v1 (Orpheus-style 3B) on clean RASA Kashmiri, one Kaggle T4 session.
# Data: rasa_snac.parquet (from prep/snac_encode.py), test sets eval/test{A,B}.tsv held out.
# Prompt layout = Kenpath/svara-tts-inference encoder: BOS SOH <|audio|> "{speaker}: {text} <style>" EOH EOT SOA SOS codes EOS_SPEECH EOA EOT
import glob, json, math, os, random, subprocess, sys, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/tmp/hf")  # 13 GB fp32 download stays off /kaggle/working
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_CHILD = "LOCAL_RANK" in os.environ  # launched by torchrun

T0 = float(os.environ.setdefault("T0_EPOCH", str(time.time())))  # session start, shared with torchrun children
TRAIN_MINUTES = int(os.environ.get("TRAIN_MINUTES", "560"))  # 30 = speed test; 560 = full 12 h session
# stage 1 (no LoRA attached): LR 2e-4, 2 epochs. stage 2 (a lora_last is attached as input): resume it and
# polish for 1 epoch at LR 5e-5 with a short warmup - the loss had plateaued at 4.15 under the high LR.
STAGE2 = bool(glob.glob("/kaggle/input/**/lora_last/adapter_model.safetensors", recursive=True))
LR = float(os.environ.get("LR", "5e-5" if STAGE2 else "2e-4")); EPOCHS = float(os.environ.get("EPOCHS", "1" if STAGE2 else "2"))
WARMUP = int(os.environ.get("WARMUP", "20" if STAGE2 else "50"))
RANK, MAXLEN, BATCH, EFF_ACCUM = 64, 1800, 2, 8  # batch 4 OOMs: logits over 157k vocab; effective batch 16
if os.environ.get("TRAIN_EMB", "1") == "1":  # trainable audio-token rows add ~1 GB of grads through the tied lm_head
    BATCH, EFF_ACCUM = 1, 16
OUT = "/kaggle/working"
BOS, EOT, SOS, EOSP, SOH, EOH, SOA, EOA, AUDIO, PAD = 128000, 128009, 128257, 128258, 128259, 128260, 128261, 128262, 156939, 128263
AUDIO_START = 128266


def log(m):
    if LOCAL_RANK == 0:
        print(f"[{(time.time()-T0)/60:6.1f} min] {m}", flush=True)


def sh(c):
    print(f"$ {c}", flush=True); subprocess.run(c, shell=True, check=True)


if not IS_CHILD:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv; python --version")
    sh("pip install -q snac peft 'transformers>=4.46' accelerate 2>&1 | tail -2; pip uninstall -y -q torchao")  # Kaggle torchao 0.10 trips new peft
    from huggingface_hub import snapshot_download
    snapshot_download("kenpath/svara-tts-v1"); snapshot_download("hubertsiuzdak/snac_24khz")  # once, before ranks race
    ngpu = len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines())
    if ngpu >= 2 and os.environ.get("DDP", "1") == "1":  # Kaggle T4 sessions have 2 GPUs: one LoRA replica per GPU
        log(f"{ngpu} GPUs -> torchrun DDP")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ngpu}", os.path.abspath(__file__)])
USE_UNSLOTH = os.environ.get("USE_UNSLOTH", "0") == "1"  # off by default: its pip install can swap Kaggle's torch
if USE_UNSLOTH:
    try:
        sh("pip install -q unsloth 2>&1 | tail -2")
        import unsloth  # noqa: F401  (must import before transformers to patch it)
        from unsloth import FastLanguageModel
    except Exception as e:  # fall back to plain PEFT
        USE_UNSLOTH = False; log(f"unsloth unavailable ({type(e).__name__}: {e}); using transformers+peft")

import numpy as np, pyarrow.parquet as pq, torch, soundfile as sf
import torch.distributed as dist
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
ACCUM = max(1, EFF_ACCUM // WORLD)
torch.cuda.set_device(LOCAL_RANK)
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from snac import SNAC

data_files = sorted(f for f in glob.glob("/kaggle/input/**/*_snac.parquet", recursive=True) if "_all_" not in os.path.basename(f))  # rasa_snac + iv2_snac (61 extra voices); skip iv2_all_snac (raw pool)
tests = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/test*.tsv", recursive=True)}
prev = sorted(glob.glob("/kaggle/input/**/lora_last/adapter_model.safetensors", recursive=True))
log(f"data {data_files}; tests {list(tests)}; resume {prev[-1] if prev else 'none'}; stage2={STAGE2} LR={LR} epochs={EPOCHS} warmup={WARMUP}")

BASE = "kenpath/svara-tts-v1"
if USE_UNSLOTH:
    model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAXLEN, dtype=torch.float16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=RANK, lora_alpha=RANK, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407)
else:
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map={"": LOCAL_RANK})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    # v9+: also train the audio-token rows of the (tied) embedding/lm_head - the part that shapes how speech sounds.
    TRAIN_EMB = os.environ.get("TRAIN_EMB", "1") == "1"
    AUDIO_IDS = list(range(128257, 128264)) + list(range(AUDIO_START, AUDIO_START + 7 * 4096)) + [AUDIO]
    lcfg = dict(r=RANK, lora_alpha=RANK, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if TRAIN_EMB:
        lcfg.update(trainable_token_indices={"embed_tokens": AUDIO_IDS}, ensure_weight_tying=True)
    model = get_peft_model(model, LoraConfig(**lcfg))
    log(f"trainable audio-token embeddings: {TRAIN_EMB} ({len(AUDIO_IDS)} rows)")
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 LoRA weights so fp16 AMP can unscale grads
if prev:
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict, get_peft_model_state_dict
    sd = dict(load_file(prev[-1]))
    for k, v in get_peft_model_state_dict(model).items():  # keys the current config has but the saved adapter lacks
        if k not in sd:                                    # (e.g. v9's trainable audio-token rows): keep their fresh values
            sd[k] = v
    res = set_peft_model_state_dict(model, sd)
    log(f"resumed LoRA: {len(sd)} tensors, unexpected {len(res.unexpected_keys)}")
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
model.print_trainable_parameters()
log("model ready")


def prompt_ids(speaker, text, style):
    t = f"{speaker}: {text}" + (f" <{style}>" if style else "")
    return [BOS, SOH, AUDIO] + tok(t, add_special_tokens=False).input_ids + [EOH, EOT, SOA, SOS]


rows = [r for f in data_files for r in pq.read_table(f).to_pylist()]
log("speakers: " + str(dict(__import__("collections").Counter(r["speaker"] for r in rows))))
random.Random(0).shuffle(rows)
examples = []
for r in rows:
    p = prompt_ids(r["speaker"], r["text"], r["style"])
    ids = p + list(r["codes"]) + [EOSP, EOA, EOT]
    if len(ids) <= MAXLEN:
        examples.append((ids, len(p)))
ntok = sum(len(e[0]) for e in examples)
log(f"{len(examples)} examples, {ntok/1e6:.2f}M tokens, {sum(r['dur'] for r in rows)/3600:.1f} h")


# length-grouped batches built here (transformers 5 dropped group_by_length): sort within pools of
# 50 batches so padding stays small, then the Trainer shuffles whole batches (batch size 1 = one group).
_rng = random.Random(1); _idx = list(range(len(examples))); _rng.shuffle(_idx); groups = []
for k in range(0, len(_idx), BATCH * 50):
    pool = sorted(_idx[k:k + BATCH * 50], key=lambda i: len(examples[i][0]))
    groups += [pool[j:j + BATCH] for j in range(0, len(pool), BATCH)]


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(groups)
    def __getitem__(self, g):
        out = []
        for i in groups[g]:
            ids, np_ = examples[i]
            out.append({"input_ids": ids, "labels": [-100] * np_ + ids[np_:]})  # loss on audio + end tokens only
        return out


def collate(b):
    b = b[0]
    L = max(len(x["input_ids"]) for x in b)
    return {"input_ids": torch.tensor([x["input_ids"] + [PAD] * (L - len(x["input_ids"])) for x in b]),
            "labels": torch.tensor([x["labels"] + [-100] * (L - len(x["labels"])) for x in b]),
            "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in b])}


class TimeLimit(__import__("transformers").TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        stop = torch.tensor([float((time.time() - T0) / 60 > TRAIN_MINUTES + 25)], device="cuda")  # +25: setup
        if WORLD > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)  # every rank stops on the same step, or DDP hangs
        if stop.item():
            control.should_training_stop = True
        if state.global_step and state.global_step % 400 == 0 and LOCAL_RANK == 0:
            model.save_pretrained(f"{OUT}/lora_last")  # safety copy in case the session is cut
        if state.global_step and state.global_step % 25 == 0:
            el = time.time() - t_train
            log(f"step {state.global_step}: {state.global_step*BATCH*ACCUM*WORLD/el:.2f} ex/s, "
                f"~{state.global_step*BATCH*ACCUM*WORLD*ntok/len(examples)/el:.0f} tok/s, "
                f"loss {state.log_history[-1].get('loss', float('nan')) if state.log_history else float('nan')}")


steps_per_epoch = math.ceil(len(groups) / (ACCUM * WORLD))
args = TrainingArguments(output_dir=f"{OUT}/hf", per_device_train_batch_size=1, gradient_accumulation_steps=ACCUM,
    learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=WARMUP, num_train_epochs=EPOCHS, fp16=True, logging_steps=25,
    save_strategy="no", report_to=[], dataloader_num_workers=2,
    remove_unused_columns=False, optim="adamw_torch", ddp_find_unused_parameters=False)
trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate, callbacks=[TimeLimit()])
t_train = time.time()
log(f"training: {steps_per_epoch} steps/epoch, stop after ~{TRAIN_MINUTES} min")
trainer.train()
if LOCAL_RANK != 0:
    sys.exit(0)  # rank 0 alone saves and generates
el = time.time() - t_train
st = trainer.state.global_step
os.makedirs(f"{OUT}/lora_last", exist_ok=True)
model.save_pretrained(f"{OUT}/lora_last")
rep = (f"steps {st} in {el/60:.1f} min = {st/el*60:.1f} steps/min; epoch = {steps_per_epoch} steps "
       f"= {steps_per_epoch/(st/el)/3600:.1f} h; examples/s {st*BATCH*ACCUM*WORLD/el:.2f} on {WORLD} GPU; "
       f"last loss {[h['loss'] for h in trainer.state.log_history if 'loss' in h][-3:]}\n")
open(f"{OUT}/REPORT.txt", "w").write(rep); log(rep)

# ---- generate held-out test sentences + emotion set for listening ----
model.eval()
if USE_UNSLOTH:
    FastLanguageModel.for_inference(model)
else:
    model = model.merge_and_unload().half()  # merged weights: faster generate
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to("cuda")


def say(speaker, text, style, path):
    ids = torch.tensor([prompt_ids(speaker, text, style)], device="cuda")
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2048, do_sample=True,
                             temperature=0.4, top_p=0.9, repetition_penalty=1.1, eos_token_id=[EOSP, EOT], pad_token_id=PAD)
    gen = [t for t in out[0, ids.shape[1]:].tolist() if t >= AUDIO_START]
    gen = gen[: len(gen) // 7 * 7]
    c = [t - AUDIO_START - (i % 7) * 4096 for i, t in enumerate(gen)]
    if not c or min(c) < 0 or max(c) > 4095:
        return 0.0
    l1, l2, l3 = [], [], []
    for f in range(len(c) // 7):
        q = c[7 * f: 7 * f + 7]; l1 += [q[0]]; l2 += [q[1], q[4]]; l3 += [q[2], q[3], q[5], q[6]]
    with torch.inference_mode():
        w = snac.decode([torch.tensor([l], device="cuda") for l in (l1, l2, l3)]).squeeze().float().cpu().numpy()
    sf.write(path, w, 24000, "PCM_16"); return len(w) / 24000


os.makedirs(f"{OUT}/samples", exist_ok=True)
for name in (("testA.tsv",) if TRAIN_MINUTES < 60 else ("testA.tsv", "testB.tsv")):
    if name in tests:
        for line in open(tests[name], encoding="utf-8"):
            uid, _, _, text = line.rstrip("\n").split("\t", 3)
            d = say("Kashmiri (Male)", text, "", f"{OUT}/samples/{uid}.wav")
            log(f"{uid}: {d:.2f}s")
emo_text = open(tests["testA.tsv"], encoding="utf-8").readline().rstrip("\n").split("\t", 3)[3]
all_speakers = sorted(set(r["speaker"] for r in rows))
for spk in all_speakers:  # every voice in the training data says the same two sentences (voice gallery)
    if spk in ("Kashmiri (Male)", "Kashmiri (Female)"):
        continue
    for i, line in enumerate(open(tests["testA.tsv"], encoding="utf-8")):
        if i >= 2:
            break
        uid, _, _, text = line.rstrip("\n").split("\t", 3)
        d = say(spk, text, "", f"{OUT}/samples/voice_{spk.split('(')[1].rstrip(')').replace(' ', '')}_{uid}.wav")
        log(f"voice {spk} {uid}: {d:.2f}s")
for spk in ("Kashmiri (Male)", "Kashmiri (Female)"):
    for sty in ("", "happy", "sad", "anger", "fear", "surprise", "disgust"):
        d = say(spk, emo_text, sty, f"{OUT}/samples/emo_{spk.split('(')[1][0]}_{sty or 'neutral'}.wav")
        log(f"emotion {spk} {sty or 'neutral'}: {d:.2f}s")
log("done")
