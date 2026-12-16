# Encode public Hugging Face Kashmiri speech datasets into Harud / Svara SNAC 24kHz training rows on Kaggle CPU.
# Sources (ungated, public):
#   1. Omarrran/kashmiri_single_speaker_ttd_hf_dataset_2024 (~2,984 clean single-speaker Kashmiri TTS clips, 1.42 GB)
#   2. muneebharoon/whisper-kashmiri (~520 spoken Kashmiri clips, 589 MB)
# Matches prep/snac_encode.py byte-for-byte: 24 kHz, trim top_db=40, 1.0-15.0s, -20 LUFS, peak 0.97, 7-code SNAC.
# Output: /kaggle/working/hf_ks_snac.parquet (zero Mac download/RAM!)

import collections, io, os, re, subprocess, time, unicodedata
T0 = time.time()
os.environ.setdefault("HF_HOME", "/tmp/hf")

def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

def sh(c):
    log("$", c)
    subprocess.run(c, shell=True, check=True)

sh("pip install -q snac datasets soundfile librosa pyloudnorm pyarrow 2>&1 | tail -2")

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyloudnorm as pyln
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from snac import SNAC

AUDIO_START = 128266
torch.set_num_threads(min(4, os.cpu_count() or 4))
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
meter = pyln.Meter(24000)

# Clean Kashmiri Perso-Arabic text normalizer (compatible with svara-tts-v1 tokenizer)
def norm_ks(text):
    if not text:
        return None
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[\u200b-\u200f\ufeff]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Require genuine Kashmiri/Arabic-script content (at least 4 Arabic/Perso-Arabic letters)
    if len(re.findall(r"[\u0600-\u06FF]", t)) < 4:
        return None
    if len(t) > 320:
        return None
    return t

def encode_wav(y, sr):
    if y.ndim > 1:
        y = y.mean(axis=-1)
    y = y.astype(np.float32)
    if sr != 24000:
        y = librosa.resample(y, orig_sr=sr, target_sr=24000)
    y, _ = librosa.effects.trim(y, top_db=40)
    dur = len(y) / 24000.0
    if dur < 1.0 or dur > 15.0:
        return None, 0.0, "duration"
    try:
        loud = meter.integrated_loudness(y)
        if not np.isfinite(loud):
            return None, 0.0, "loudness"
        y = pyln.normalize.loudness(y, loud, -20.0)
    except Exception:
        return None, 0.0, "loudness"
    y = y * min(1.0, 0.97 / max(1e-6, float(np.abs(y).max())))
    with torch.inference_mode():
        c = snac.encode(torch.from_numpy(y.astype(np.float32))[None, None])
    c0, c1, c2 = (x[0].cpu().numpy() for x in c)
    n = len(c0)
    if n < 4:
        return None, 0.0, "short_snac"
    ids = np.empty(n * 7, dtype=np.int32)
    ids[0::7] = c0 + AUDIO_START
    ids[1::7] = c1[0::2] + AUDIO_START + 4096
    ids[2::7] = c2[0::4] + AUDIO_START + 2 * 4096
    ids[3::7] = c2[1::4] + AUDIO_START + 3 * 4096
    ids[4::7] = c1[1::2] + AUDIO_START + 4 * 4096
    ids[5::7] = c2[2::4] + AUDIO_START + 5 * 4096
    ids[6::7] = c2[3::4] + AUDIO_START + 6 * 4096
    return ids.tolist(), dur, None

SOURCES = [
    ("Omarrran/kashmiri_single_speaker_ttd_hf_dataset_2024", "sentence", "Kashmiri (HF Studio)"),
    ("muneebharoon/whisper-kashmiri", "text", "Kashmiri (Valley HF)"),
]

rows = []
drop = collections.Counter()
seen_text = set()

for repo, text_col, speaker_tag in SOURCES:
    log(f"Loading {repo} -> speaker '{speaker_tag}'...")
    try:
        ds = load_dataset(repo, split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception as e:
        log(f"  FAILED to load {repo}: {e}")
        continue
    kept = 0
    for idx, r in enumerate(ds):
        txt = norm_ks(r.get(text_col))
        if not txt:
            drop["text"] += 1
            continue
        aud = r.get("audio") or {}
        try:
            if aud.get("bytes"):
                y, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32", always_2d=False)
            elif aud.get("path") and os.path.exists(aud["path"]):
                y, sr = sf.read(aud["path"], dtype="float32", always_2d=False)
            else:
                drop["no_audio"] += 1
                continue
        except Exception:
            drop["decode_err"] += 1
            continue
        codes, dur, err = encode_wav(y, sr)
        if err:
            drop[err] += 1
            continue
        rows.append({
            "speaker": speaker_tag,
            "text": txt,
            "style": "",
            "dur": float(dur),
            "codes": codes,
        })
        kept += 1
        if kept % 250 == 0:
            log(f"  {repo}: encoded {kept} clips ({sum(x['dur'] for x in rows)/3600:.2f} h total)")
    log(f"Finished {repo}: kept {kept} clips")

out_path = "/kaggle/working/hf_ks_snac.parquet"
table = pa.Table.from_pylist(rows)
pq.write_table(table, out_path)
total_h = sum(r["dur"] for r in rows) / 3600.0
log(f"DONE! Saved {len(rows)} SNAC clips ({total_h:.2f} hours) to {out_path} | dropped={dict(drop)}")
sh(f"ls -lh {out_path}")
