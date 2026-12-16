# Harud Omni-Kashmir v2: Complete Kashmir Literature, Poetry, History, Songs Lyrics + Kimi-K3 (3T) Mega-Brain (Kaggle T4 GPU).
# Streams 25+ classic Kashmir books from Internet Archive (Rajatarangini, Lal Ded, Nund Rishi, Habba Khatoon, Mahjoor,
# Valley of Kashmir, Kashmiri Proverbs, Hatim's Tales, Kashmiri Riddles, Kashmir Under the Sultans, Kashmir Shaivism,
# Nilamata Purana, Tarikh-i-Kashmir, etc.) + Kashmiri Wikipedia (2,500 articles) + ALL ungated HF Kashmiri corpora
# + ALL spoken RASA/IV2/HF/Songs transcripts + Kimi-K3 (3T) distillation -> QLoRA (r=32) on Qwen3-4B-Instruct-2507
# -> exports /kaggle/working/harud-brain-kimi-q4_k_m.gguf (zero Mac load).

import gc, glob, json, os, random, re, shutil, subprocess, time, urllib.parse, urllib.request

T0 = time.time()
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
WORK = "/kaggle/working"
TMP = "/tmp/harud_omni_v2"
os.makedirs(TMP, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


HARUD_SYSTEM = (
    "You are Harud, a friendly and knowledgeable Kashmiri assistant deeply versed in Kashmir's history, "
    "literature, Sufi poetry, folk songs, and culture. Always write your reply in plain English only, "
    "never in Hindi, Urdu or any other language, whatever language the question seems to be in. "
    "Answer in at most three short, complete sentences. No lists, no markdown, no emojis. "
    "If you are not sure of a fact, say so."
)

# Curated core Kashmir literature, poetry, folklore & history books on Internet Archive
SEED_BOOKS = [
    ("valleyofkashmir00lawruoft", "The Valley of Kashmir by Walter Lawrence"),
    ("ADictionaryOfKashmiriProverbsAndSayings", "A Dictionary of Kashmiri Proverbs and Sayings"),
    ("taleskashmiristo00hatiuoft", "Hatim's Tales: Kashmiri Stories and Songs"),
    ("KashmiriRiddlesKoul", "Kashmiri Riddles by Omkar Koul"),
    ("kashmir-under-the-sultans-mohibbul-hassan", "Kashmir Under the Sultans by Mohibbul Hasan"),
    ("the-literary-heritage-of-kashmir-edited-by-k-l-kalla-kashmir-treasure", "The Literary Heritage of Kashmir"),
    ("tarikhikashmir00khas", "Tarikh-i-Kashmir"),
    ("KASHMIRSHAIVISM", "Kashmir Shaivism"),
    ("rajataranginichr01kalh", "Rajatarangini: A Chronicle of the Kings of Kashmir by Kalhana"),
    ("in.ernet.dli.2015.280442", "Lalla-Vakyani: The Wise Sayings of Lal Ded"),
    ("folktalesofkashm00know", "Folk-Tales of Kashmir by J. Hinton Knowles"),
    ("nilamatapurana00vedk", "The Nilamata Purana"),
    ("kashmiri-naat-kitab", "Kashmiri Naat Kitab"),
]


def discover_more_kashmir_books(limit=18):
    """Dynamically discover additional top-downloaded open Kashmir literature/poetry books on archive.org."""
    out = []
    seen = {b[0] for b in SEED_BOOKS}
    for q in ["title:(kashmir OR kashmiri) AND (poetry OR literature OR songs OR folk OR history OR sufi) AND mediatype:texts",
              "subject:kashmiri AND mediatype:texts"]:
        try:
            url = ("https://archive.org/advancedsearch.php?q=" + urllib.parse.quote(q)
                   + "&fl[]=identifier&fl[]=title&sort[]=downloads+desc&rows=15&output=json")
            req = urllib.request.Request(url, headers={"User-Agent": "HarudKashmirLit/2.0"})
            docs = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore"))["response"]["docs"]
            for d in docs:
                bid = d.get("identifier", "")
                if bid and bid not in seen:
                    seen.add(bid)
                    out.append((bid, str(d.get("title", bid))[:90]))
                    if len(out) >= limit:
                        return out
        except Exception as e:
            log("  archive discovery skip:", e)
    return out


def clean_text(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"[*#_`>]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_archive_book_passages(identifier, title, max_passages=60):
    try:
        meta_url = f"https://archive.org/metadata/{identifier}/files"
        req = urllib.request.Request(meta_url, headers={"User-Agent": "HarudKashmirLit/2.0"})
        files = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")).get("result", [])
        txt = next((f["name"] for f in files if f.get("name", "").endswith("_djvu.txt")), None)
        if not txt:
            txt = next((f["name"] for f in files if f.get("name", "").endswith(".txt")), None)
        if not txt:
            return []
        dl_url = f"https://archive.org/download/{identifier}/{urllib.request.quote(txt)}"
        req2 = urllib.request.Request(dl_url, headers={"User-Agent": "HarudKashmirLit/2.0"})
        raw = urllib.request.urlopen(req2, timeout=45).read(3_500_000).decode("utf-8", "ignore")
        text = clean_text(raw)
        if len(text) < 1200:
            return []
        step = max(700, len(text) // max_passages)
        out = []
        prompts = [
            f"Share an authentic historical or literary passage from {title}.",
            f"What does {title} teach us about Kashmir?",
            f"Tell me a fact or story from {title}.",
        ]
        for idx, pos in enumerate(range(600, max(600, len(text) - 400), step)):
            seg = text[pos:pos + 680].strip()
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", seg) if len(s.strip()) > 25]
            if len(sents) < 2:
                continue
            body = " ".join(sents[:3])
            out.append({
                "messages": [
                    {"role": "system", "content": HARUD_SYSTEM},
                    {"role": "user", "content": prompts[idx % len(prompts)]},
                    {"role": "assistant", "content": body},
                ]
            })
            if len(out) >= max_passages:
                break
        return out
    except Exception:
        return []


def build_mega_dataset():
    import pyarrow.parquet as pq
    from datasets import load_dataset

    records = []

    # 1. Kimi-K3 (3T) Distillation (keeps general reasoning & clarity frontier-grade)
    log("1/5 Streaming Kimi-K3 (3T) distillation (jcudit/kimi-k3-distill-mix-v1)...")
    try:
        ds = load_dataset("jcudit/kimi-k3-distill-mix-v1", split="train", streaming=True)
        kimi_n, seen = 0, 0
        for row in ds:
            seen += 1
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            u = clean_text(next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), ""))
            a = clean_text(next((m.get("content", "") for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "assistant"), ""))
            if not (12 <= len(u) <= 550 and 20 <= len(a) <= 850):
                continue
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", a) if s.strip()]
            a_final = " ".join(sents[:4])
            if len(a_final) < 20:
                continue
            records.append({"messages": [{"role": "system", "content": HARUD_SYSTEM}, {"role": "user", "content": u}, {"role": "assistant", "content": a_final}]})
            kimi_n += 1
            if kimi_n >= 1000 or seen >= 8000:
                break
        log(f"  + {kimi_n} Kimi-K3 examples")
    except Exception as e:
        log("  Kimi-K3 error:", e)

    # 2. 25+ Classic Kashmir Books, Poetry, Folklore & History from Internet Archive
    books = SEED_BOOKS + discover_more_kashmir_books(limit=18)
    log(f"2/5 Harvesting {len(books)} Kashmir literature & poetry books from Internet Archive...")
    book_n = 0
    for bid, title in books:
        got = fetch_archive_book_passages(bid, title, max_passages=60)
        records.extend(got)
        book_n += len(got)
        if got:
            log(f"  book '{title[:55]}': +{len(got)} passages")
    log(f"  + {book_n} Kashmir literature book passages")

    # 3. Kashmiri Wikipedia (up to 2,500 articles)
    log("3/5 Streaming Kashmiri Wikipedia (wikimedia/wikipedia 20231101.ks)...")
    wiki_n = 0
    try:
        wds = load_dataset("wikimedia/wikipedia", "20231101.ks", split="train", streaming=True)
        for row in wds:
            title = clean_text(row.get("title", ""))
            body = clean_text(row.get("text", ""))
            if len(title) < 2 or len(body) < 40:
                continue
            sents = [s.strip() for s in re.split(r"(?<=[.!?۔؟])\s+", body) if len(s.strip()) > 10]
            excerpt = " ".join(sents[:3])[:500]
            if len(excerpt) < 25:
                continue
            records.append({
                "messages": [
                    {"role": "system", "content": "You are Harud, a Kashmiri literature and encyclopedia assistant fluent in Kashmiri."},
                    {"role": "user", "content": f"Tell me about {title} in Kashmiri."},
                    {"role": "assistant", "content": excerpt},
                ]
            })
            wiki_n += 1
            if wiki_n >= 2500:
                break
        log(f"  + {wiki_n} Kashmiri Wikipedia entries")
    except Exception as e:
        log("  Wikipedia skip:", e)

    # 4. ALL Ungated Kashmiri Text & Chat Corpora on Hugging Face
    log("4/5 Streaming open Kashmiri corpora on Hugging Face...")
    for repo in ("Omarrran/kashmiri_sharegpt", "nawabhussain/Kashmiri-Language-Corpus", "injilashah/Kashmiri-language-text-dataset"):
        try:
            kds = load_dataset(repo, split="train", streaming=True)
            cnt = 0
            for row in kds:
                conv = row.get("conversations") or row.get("messages")
                if isinstance(conv, list) and len(conv) >= 2:
                    u = clean_text(conv[0].get("value") or conv[0].get("content") or "")
                    a = clean_text(conv[1].get("value") or conv[1].get("content") or "")
                    if len(u) >= 5 and len(a) >= 10:
                        records.append({"messages": [{"role": "system", "content": "You are Harud, a fluent Kashmiri assistant."}, {"role": "user", "content": u[:400]}, {"role": "assistant", "content": a[:500]}]})
                        cnt += 1
                else:
                    txt = clean_text(next((str(v) for k, v in row.items() if isinstance(v, str) and len(v.strip()) > 20), ""))
                    if len(txt) >= 25:
                        records.append({
                            "messages": [
                                {"role": "system", "content": "You are Harud, a fluent Kashmiri language and literature assistant."},
                                {"role": "user", "content": "Write an authentic Kashmiri sentence or proverb."},
                                {"role": "assistant", "content": txt[:400]},
                            ]
                        })
                        cnt += 1
                if cnt >= 1000:
                    break
            log(f"  {repo}: +{cnt} examples")
        except Exception as e:
            log(f"  {repo} skip: {e}")

    # 5. ALL Spoken Kashmiri + Kashmiri Song Lyrics Transcripts (RASA + IV2 + HF + Songs)
    log("5/5 Loading ALL spoken Kashmiri & song lyric transcripts from attached SNAC parquets...")
    spoken_n = 0
    for pf in sorted(glob.glob("/kaggle/input/**/*_snac.parquet", recursive=True)):
        if "_all_" in os.path.basename(pf):
            continue
        is_song = "songs" in os.path.basename(pf)
        try:
            tbl = pq.read_table(pf, columns=["speaker", "text"])
            seen_txt = set()
            for spk, txt in zip(tbl["speaker"].to_pylist(), tbl["text"].to_pylist()):
                t = clean_text(txt)
                if len(t) < 15 or t in seen_txt:
                    continue
                seen_txt.add(t)
                prompt = "Recite a traditional Kashmiri folk song or Sufi kalam verse." if is_song else f"Give a natural spoken Kashmiri utterance in the style of {spk}."
                records.append({
                    "messages": [
                        {"role": "system", "content": "You are Harud, deeply fluent in Kashmiri folk songs, poetry, and spoken dialects of the Valley."},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": t[:350]},
                    ]
                })
                spoken_n += 1
                if spoken_n >= 1500:
                    break
        except Exception as e:
            log(f"  parquet skip ({pf}): {e}")
    log(f"  + {spoken_n} spoken & song lyric transcripts")

    random.seed(42)
    random.shuffle(records)
    # Cap at 5,500 high-signal examples so 1 epoch trains cleanly on T4 in ~1.5-2h with rich coverage
    records = records[:5500]
    out_path = f"{WORK}/harud_omni_kashmir_v2.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"TOTAL Omni-Kashmir v2 Literature+Songs+Kimi dataset: {len(records)} examples -> {out_path}")
    return out_path


sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2")
sh("pip install -q -U 'transformers>=4.51' peft bitsandbytes 'trl>=0.15' datasets accelerate gguf sentencepiece 2>&1 | tail -3")

ds_path = build_mega_dataset()

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
log(f"Training {BASE_MODEL} on Omni-Kashmir v2 (bf16={use_bf16})")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype
)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, quantization_config=bnb_cfg, torch_dtype=compute_dtype, device_map="auto", low_cpu_mem_usage=True
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
if not use_bf16:
    for p in model.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)

lora_cfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

dataset = load_dataset("json", data_files=ds_path, split="train")
sft_args = SFTConfig(
    output_dir=f"{TMP}/ckpt",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1.6e-4,
    lr_scheduler_type="cosine",
    warmup_steps=20,
    logging_steps=15,
    save_strategy="no",
    fp16=False,
    bf16=use_bf16,
    optim="paged_adamw_8bit",
    max_length=512,
    packing=False,
    report_to="none",
)

trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=sft_args)
trainer.train()

lora_dir = f"{WORK}/lora_adapter"
trainer.model.save_pretrained(lora_dir)
tokenizer.save_pretrained(lora_dir)
log("Saved Omni-Kashmir v2 LoRA adapter")

del trainer, model
gc.collect()
torch.cuda.empty_cache()

log("Merging LoRA into FP16 on CPU...")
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

sh("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && pip install -q -e /tmp/llama.cpp/gguf-py 2>&1 | tail -1")
f16_gguf = f"{TMP}/harud-brain-kimi-f16.gguf"
q4_gguf = f"{WORK}/harud-brain-kimi-q4_k_m.gguf"
sh(f"python /tmp/llama.cpp/convert_hf_to_gguf.py {merged_dir} --outtype f16 --outfile {f16_gguf}")
shutil.rmtree(merged_dir, ignore_errors=True)

rels = json.load(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"))
_, asset = next((r, a) for r in rels for a in r["assets"] if re.search(r"bin-ubuntu-x64\.(zip|tar\.gz)$", a["name"]))
bin_dir = f"{TMP}/llama_bin"
os.makedirs(bin_dir, exist_ok=True)
sh(f"cd {bin_dir} && curl -sL -o llama.pkg {asset['browser_download_url']} && "
   + ("unzip -qo llama.pkg" if asset["name"].endswith(".zip") else "tar xzf llama.pkg"))
quant_bin = sorted(glob.glob(f"{bin_dir}/**/llama-quantize", recursive=True))[0]
os.chmod(quant_bin, 0o755)
os.environ["LD_LIBRARY_PATH"] = os.path.dirname(quant_bin) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
sh(f"{quant_bin} {f16_gguf} {q4_gguf} Q4_K_M 2>&1 | tail -5")
os.remove(f16_gguf)
sh(f"ls -lh {WORK}")
log("OMNI-KASHMIR v2 LITERATURE+SONGS+KIMI BRAIN DONE!")
