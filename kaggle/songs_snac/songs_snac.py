# Harvest open Internet Archive Kashmiri folk songs, Wanwun, and Naat recordings -> isolate pure vocals with Demucs
# -> transcribe vocal phrases with Kashmiri Whisper ASR -> encode to 24 kHz SNAC tokens tagged style="singing".
# Strictly isolates singing under speaker="Kashmiri (Singer)" + style="singing" so normal speech stays studio-clean.
# Runs 100% on Kaggle (zero Mac load). Output: /kaggle/working/songs_ks_snac.parquet

import collections, glob, json, os, re, shutil, subprocess, sys, time, unicodedata, urllib.request
T0 = time.time()
TIME_BUDGET_MIN = int(os.environ.get("TIME_BUDGET_MIN", "480"))
os.environ.setdefault("HF_HOME", "/tmp/hf")
TMP = "/tmp/ks_songs"
OUT_PATH = "/kaggle/working/songs_ks_snac.parquet"
os.makedirs(TMP, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def sh(c):
    log("$", c)
    subprocess.run(c, shell=True, check=True)


sh("pip install -q demucs snac transformers librosa soundfile pyloudnorm pyarrow 2>&1 | tail -3")

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyloudnorm as pyln
import soundfile as sf
import torch
from snac import SNAC
from transformers import pipeline

AUDIO_START = 128266
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(min(4, os.cpu_count() or 4))
log(f"Using device: {DEV}")

# Open Internet Archive Kashmiri folk / traditional song / wanwun / sufi kalam / naat collections (expanded v3)
ARCHIVE_ITEMS = [
    ("EvergreenKashmiriSongsAudio", "singing", 10),
    ("WALOMASHOOKMANE", "singing", 10),
    ("AayAadinikayMadano", "singing", 8),
    ("KashmiriSongHukusBukus", "singing", 4),
    ("kashmiritawheedinaat", "singing", 8),
    ("1AHeartTouchingKashmiriSong", "singing", 8),
    ("33TastiMaishiveAmar", "singing", 10),
    ("MoujzatanHundPaigaam", "singing", 6),
    ("36KASHMIRIHEARTTOUCHINGSONG", "singing", 6),
    ("106YaaranYaaras", "singing", 6),
    ("48KashmiriNaat", "singing", 6),
]


EXT_PRIO = {".wav": 0, ".flac": 1, ".mp3": 2, ".ogg": 3}


def _stem_key(name, strip_leading_num=False):
    base = os.path.splitext(os.path.basename(name))[0].lower()
    base = re.sub(r"(_64kb|_128kb|_vbr)$", "", base)
    if strip_leading_num:
        base = re.sub(r"^\d+[\s._-]+", "", base)
    norm = re.sub(r"[\W_]+", "", base)
    return norm or os.path.basename(name).lower()


def download_item_audio(identifier, max_files=5, seen_global=None):
    """Download up to max_files deduplicated MP3/WAV/OGG/FLAC tracks from an Internet Archive item."""
    out = []
    try:
        meta_url = f"https://archive.org/metadata/{identifier}/files"
        req = urllib.request.Request(meta_url, headers={"User-Agent": "HarudKashmiriResearch/1.0"})
        files = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")).get("result", [])
        raw_cands = [
            f["name"] for f in files
            if os.path.splitext(f.get("name", ""))[1].lower() in EXT_PRIO
            and 50_000 < int(f.get("size") or 0) < 25_000_000
        ]
        # Prefer .wav/.flac/.mp3 over .ogg and non-64kb derivatives for the same song stem
        raw_cands.sort(key=lambda n: (
            1 if "_64kb" in n.lower() else 0,
            EXT_PRIO[os.path.splitext(n)[1].lower()],
            n.lower(),
        ))
        cands = []
        seen_local = set()
        for name in raw_cands:
            local_k = _stem_key(name, strip_leading_num=False)
            global_k = _stem_key(name, strip_leading_num=True)
            if local_k in seen_local:
                continue
            if seen_global is not None and len(global_k) >= 10 and global_k in seen_global:
                continue
            seen_local.add(local_k)
            if seen_global is not None and len(global_k) >= 10:
                seen_global.add(global_k)
            cands.append(name)
            if len(cands) >= max_files:
                break
        item_dir = os.path.join(TMP, "raw", identifier)
        os.makedirs(item_dir, exist_ok=True)
        for name in cands:
            dst = os.path.join(item_dir, os.path.basename(name))
            url = f"https://archive.org/download/{identifier}/{urllib.request.quote(name)}"
            try:
                urllib.request.urlretrieve(url, dst)
                if os.path.exists(dst) and os.path.getsize(dst) > 50_000:
                    out.append(dst)
            except Exception as e:
                log(f"  skip {name}: {e}")
    except Exception as e:
        log(f"  item error ({identifier}): {e}")
    return out


def isolate_vocals(audio_path):
    """Run Demucs htdemucs --two-stems=vocals to strip all instruments/reverb."""
    sep_dir = os.path.join(TMP, "demucs")
    os.makedirs(sep_dir, exist_ok=True)
    r = subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-d", DEV, "-o", sep_dir, audio_path],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"demucs failed ({r.returncode}): {(r.stderr or r.stdout)[-300:]}")
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    cands = glob.glob(os.path.join(sep_dir, "htdemucs", stem, "vocals.wav"))
    return cands[0] if cands else None


def cleanup_track(audio_path):
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    shutil.rmtree(os.path.join(TMP, "demucs", "htdemucs", stem), ignore_errors=True)
    try:
        os.remove(audio_path)
    except OSError:
        pass


def save_parquet(rows, out_path=OUT_PATH):
    if not rows:
        return
    tmp_path = out_path + ".tmp"
    pq.write_table(pa.Table.from_pylist(rows), tmp_path)
    os.replace(tmp_path, out_path)


def norm_ks(text):
    if not text:
        return None
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[\u200b-\u200f\ufeff]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(re.findall(r"[\u0600-\u06FF]", t)) < 6:
        return None
    if len(t) > 260:
        return None
    return t


log("Loading Kashmiri Whisper ASR (Danish23/danish-whisper-kashmiri) + SNAC 24kHz...")
try:
    asr = pipeline(
        "automatic-speech-recognition",
        model="Danish23/danish-whisper-kashmiri",
        device=0 if DEV == "cuda" else -1,
    )
except Exception as e:
    log(f"Fallback to openai/whisper-small: {e}")
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device=0 if DEV == "cuda" else -1,
    )
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(DEV)
meter = pyln.Meter(24000)

rows = []
drop = collections.Counter()
seen_global = set()
budget_hit = False

for ident, style_tag, max_files in ARCHIVE_ITEMS:
    if (time.time() - T0) / 60 >= TIME_BUDGET_MIN:
        log(f"Time budget ({TIME_BUDGET_MIN} min) reached; stopping cleanly.")
        budget_hit = True
        break
    log(f"Downloading open Kashmiri audio: {ident} (up to {max_files} unique tracks)...")
    tracks = download_item_audio(ident, max_files=max_files, seen_global=seen_global)
    log(f"  got {len(tracks)} unique track(s)")
    for trk in tracks:
        if (time.time() - T0) / 60 >= TIME_BUDGET_MIN:
            log(f"Time budget ({TIME_BUDGET_MIN} min) reached mid-collection; stopping cleanly.")
            budget_hit = True
            break
        try:
            vocals_path = isolate_vocals(trk)
            if not vocals_path:
                drop["demucs_none"] += 1
                continue
            y24, _ = librosa.load(vocals_path, sr=24000, mono=True)
            # Split isolated vocals on silence into natural 2-12s singing phrases
            intervals = librosa.effects.split(y24, top_db=32, frame_length=2048, hop_length=512)
            for s, e in intervals:
                seg = y24[s:e]
                dur = len(seg) / 24000.0
                if dur < 2.0 or dur > 12.0:
                    drop["duration"] += 1
                    continue
                # Skip near-silent bleed segments
                if float(np.sqrt(np.mean(seg ** 2))) < 0.015:
                    drop["quiet"] += 1
                    continue
                # Transcribe at 16 kHz with Kashmiri Whisper
                seg16 = librosa.resample(seg, orig_sr=24000, target_sr=16000)
                res = asr({"array": seg16.astype(np.float32), "sampling_rate": 16000})
                txt = norm_ks(res.get("text", ""))
                if not txt:
                    drop["asr_text"] += 1
                    continue
                try:
                    loud = meter.integrated_loudness(seg)
                    if not np.isfinite(loud):
                        drop["loudness"] += 1
                        continue
                    seg = pyln.normalize.loudness(seg, loud, -20.0)
                except Exception:
                    drop["loudness"] += 1
                    continue
                seg = seg * min(1.0, 0.97 / max(1e-6, float(np.abs(seg).max())))
                with torch.inference_mode():
                    c = snac.encode(torch.from_numpy(seg.astype(np.float32))[None, None].to(DEV))
                c0, c1, c2 = (x[0].cpu().numpy() for x in c)
                n = len(c0)
                if n < 8:
                    drop["short_snac"] += 1
                    continue
                ids = np.empty(n * 7, dtype=np.int32)
                ids[0::7] = c0 + AUDIO_START
                ids[1::7] = c1[0::2] + AUDIO_START + 4096
                ids[2::7] = c2[0::4] + AUDIO_START + 2 * 4096
                ids[3::7] = c2[1::4] + AUDIO_START + 3 * 4096
                ids[4::7] = c1[1::2] + AUDIO_START + 4 * 4096
                ids[5::7] = c2[2::4] + AUDIO_START + 5 * 4096
                ids[6::7] = c2[3::4] + AUDIO_START + 6 * 4096
                rows.append({
                    "speaker": "Kashmiri (Singer)",
                    "text": txt,
                    "style": style_tag,
                    "dur": float(dur),
                    "codes": ids.tolist(),
                })
            log(f"  processed {os.path.basename(trk)} -> total vocal phrases={len(rows)}")
        except Exception as e:
            log(f"  track error ({os.path.basename(trk)}): {e}")
        finally:
            cleanup_track(trk)
    save_parquet(rows, OUT_PATH)
    if budget_hit:
        break

save_parquet(rows, OUT_PATH)
log(f"DONE! Saved {len(rows)} vocal-isolated Kashmiri singing phrases ({sum(r['dur'] for r in rows)/60:.1f} min) -> {OUT_PATH} | dropped={dict(drop)}")
if os.path.exists(OUT_PATH):
    sh(f"ls -lh {OUT_PATH}")
