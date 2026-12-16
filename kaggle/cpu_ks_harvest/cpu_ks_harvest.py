# Harvest additional Kashmiri spoken/folk audio & metadata from Internet Archive on Kaggle CPU (0 GPU hours).
# Searches archive.org for Kashmiri audio items not already in songs_snac.py, cleans & encodes speech segments
# to 24 kHz SNAC tokens (-20 LUFS, peak 0.97), and saves atomically to /kaggle/working/ks_archive_harvest.parquet.

import glob
import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
import urllib.parse
import urllib.request

T0 = time.time()
SHARD_ID = int(os.environ.get("SHARD_ID", "1"))
TIME_BUDGET_MIN = int(os.environ.get("TIME_BUDGET_MIN", "420"))
os.environ.setdefault("HF_HOME", "/tmp/hf")
TMP = "/tmp/ks_harvest"
OUT_PATH = "/kaggle/working/ks_archive_harvest.parquet"
os.makedirs(TMP, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


subprocess.run(
    "pip install -q snac librosa soundfile pyloudnorm pyarrow 2>&1 | tail -3",
    shell=True,
    check=True,
)

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyloudnorm as pyln
import soundfile as sf
import torch
from snac import SNAC

AUDIO_START = 128266
torch.set_num_threads(min(4, os.cpu_count() or 4))
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
meter = pyln.Meter(24000)

ALREADY_COVERED = {
    "EvergreenKashmiriSongsAudio",
    "WALOMASHOOKMANE",
    "AayAadinikayMadano",
    "KashmiriSongHukusBukus",
    "kashmiritawheedinaat",
    "1AHeartTouchingKashmiriSong",
    "33TastiMaishiveAmar",
    "MoujzatanHundPaigaam",
    "36KASHMIRIHEARTTOUCHINGSONG",
    "106YaaranYaaras",
    "48KashmiriNaat",
}
EXT_PRIO = {".wav": 0, ".flac": 1, ".mp3": 2, ".ogg": 3}


def search_archive_items(page=1, rows_per_page=30):
    q = urllib.parse.quote("kashmiri AND mediatype:audio")
    url = (
        f"https://archive.org/advancedsearch.php?q={q}"
        f"&fl[]=identifier,title,downloads&sort[]=downloads+desc"
        f"&rows={rows_per_page}&page={page}&output=json"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "HarudKashmiriResearch/1.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore"))
    docs = (data.get("response") or {}).get("docs") or []
    return [d["identifier"] for d in docs if d.get("identifier") and d["identifier"] not in ALREADY_COVERED]


def snac_encode_24k(wav_24k):
    t = torch.from_numpy(wav_24k).float().unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        codes = snac.encode(t)
    c0, c1, c2 = [c.squeeze(0).cpu().tolist() for c in codes]
    out = []
    for i, a in enumerate(c0):
        b0, b1 = c1[2 * i], c1[2 * i + 1]
        d0, d1, d2, d3 = c2[4 * i], c2[4 * i + 1], c2[4 * i + 2], c2[4 * i + 3]
        out.extend([
            AUDIO_START + a,
            AUDIO_START + 4096 + b0,
            AUDIO_START + 8192 + d0,
            AUDIO_START + 12288 + d1,
            AUDIO_START + 16384 + b1,
            AUDIO_START + 20480 + d2,
            AUDIO_START + 24576 + d3,
        ])
    return out


def normalize_segment(seg, sr=24000):
    seg, _ = librosa.effects.trim(seg, top_db=40)
    dur = len(seg) / sr
    if dur < 1.5 or dur > 14.0:
        return None
    lufs = meter.integrated_loudness(seg)
    if np.isfinite(lufs) and lufs > -60.0:
        seg = pyln.normalize.loudness(seg, lufs, -20.0)
    peak = float(np.max(np.abs(seg)))
    if peak > 0.97:
        seg = seg * (0.97 / peak)
    return seg.astype(np.float32)


def save_atomic(rows):
    if not rows:
        return
    tmp = OUT_PATH + ".tmp"
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    os.replace(tmp, OUT_PATH)
    log(f"Saved {len(rows)} segments -> {OUT_PATH}")


def process_item(identifier, max_files=3, max_segs_per_file=8):
    rows = []
    try:
        meta_url = f"https://archive.org/metadata/{identifier}/files"
        req = urllib.request.Request(meta_url, headers={"User-Agent": "HarudKashmiriResearch/1.0"})
        files = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")).get("result", [])
        cands = [
            f["name"] for f in files
            if os.path.splitext(f.get("name", ""))[1].lower() in EXT_PRIO
            and 50_000 < int(f.get("size") or 0) < 20_000_000
        ]
        cands.sort(key=lambda n: EXT_PRIO[os.path.splitext(n)[1].lower()])
        for fname in cands[:max_files]:
            if (time.time() - T0) / 60 > TIME_BUDGET_MIN:
                break
            local_p = os.path.join(TMP, f"{identifier}_{os.path.basename(fname)}")
            dl_url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(fname)}"
            try:
                urllib.request.urlretrieve(dl_url, local_p)
                y, _ = librosa.load(local_p, sr=24000, mono=True, duration=120.0)
                intervals = librosa.effects.split(y, top_db=32)
                cnt = 0
                for s_idx, e_idx in intervals:
                    seg = normalize_segment(y[s_idx:e_idx], 24000)
                    if seg is None:
                        continue
                    codes = snac_encode_24k(seg)
                    rows.append({
                        "id": f"ia_{identifier}_{cnt}",
                        "identifier": identifier,
                        "file": fname,
                        "duration_s": round(len(seg) / 24000.0, 2),
                        "snac_codes": codes,
                        "shard": SHARD_ID,
                    })
                    cnt += 1
                    if cnt >= max_segs_per_file:
                        break
            except Exception as e:
                log(f"File error {identifier}/{fname}: {e}")
            finally:
                if os.path.exists(local_p):
                    os.remove(local_p)
    except Exception as e:
        log(f"Item error {identifier}: {e}")
    return rows


def main():
    page = SHARD_ID + 1
    log(f"Starting cpu_ks_harvest (SHARD_ID={SHARD_ID}, page={page}, TIME_BUDGET_MIN={TIME_BUDGET_MIN})")
    items = search_archive_items(page=page, rows_per_page=25)
    log(f"Found {len(items)} candidate archive items on page {page}")
    all_rows = []
    for item in items:
        if (time.time() - T0) / 60 > TIME_BUDGET_MIN:
            log("Time budget reached, exiting cleanly.")
            break
        item_rows = process_item(item)
        if item_rows:
            all_rows.extend(item_rows)
            save_atomic(all_rows)
    log(f"COMPLETE: total_segments={len(all_rows)}")


if __name__ == "__main__":
    main()
