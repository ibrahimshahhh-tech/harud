# Kashmiri TTS & ASR Evaluation Baseline Suite (Kaggle CPU, 0 GPU hours).
# Runs Yemberzal Kashmiri NeMo TDT ASR on public Kashmiri reference utterances to compute baseline CER/WER
# and acoustic stats (duration, LUFS, peak), saving /kaggle/working/ks_eval_baseline.parquet & eval_summary.json.

import json
import os
import re
import subprocess
import time
import unicodedata

T0 = time.time()
SHARD_ID = int(os.environ.get("SHARD_ID", "1"))
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "120"))
os.environ.setdefault("HF_HOME", "/tmp/hf")
OUT_PARQUET = "/kaggle/working/ks_eval_baseline.parquet"
OUT_SUMMARY = "/kaggle/working/eval_summary.json"
TMP_WAVS = "/tmp/eval_wavs"
os.makedirs(TMP_WAVS, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


subprocess.run(
    "pip install -q datasets librosa soundfile pyloudnorm pyarrow transformers 2>&1 | tail -3",
    shell=True,
    check=True,
)
HAS_NEMO = False
try:
    subprocess.run("pip install -q 'nemo_toolkit[asr]==2.7.3' 2>&1 | tail -3", shell=True, check=True)
    subprocess.run("pip install -q 'protobuf>=6.33.5' 2>&1 | tail -2", shell=True, check=True)
    HAS_NEMO = True
except Exception as e:
    log(f"NeMo install skipped (using Whisper fallback): {e}")

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyloudnorm as pyln
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download
from transformers import pipeline as hf_pipeline


def norm_ks(t):
    t = unicodedata.normalize("NFC", str(t or ""))
    t = re.sub(r"[\u200b-\u200f\ufeff]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def edit_dist(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def main():
    log(f"Starting cpu_ks_eval (SHARD_ID={SHARD_ID}, MAX_SAMPLES={MAX_SAMPLES}, HAS_NEMO={HAS_NEMO})")
    asr = None
    whisper_asr = None
    sr = 16000
    if HAS_NEMO:
        try:
            from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
            ck = hf_hub_download("yashwardhan20417/Yemberzal", "best_epoch28.nemo", cache_dir="/tmp/hf")
            asr = EncDecHybridRNNTCTCBPEModel.restore_from(ck, map_location="cpu")
            asr.change_decoding_strategy(decoder_type="rnnt")
            asr.eval()
            sr = asr.cfg.preprocessor.sample_rate
        except Exception as e:
            log(f"NeMo load failed (falling back to Whisper): {e}")
            asr = None
    if asr is None:
        whisper_asr = hf_pipeline("automatic-speech-recognition", model="openai/whisper-small", device=-1)
    meter = pyln.Meter(sr)

    ds_name = "Omarrran/kashmiri_single_speaker_ttd_hf_dataset_2024" if SHARD_ID == 0 else "muneebharoon/whisper-kashmiri"
    log(f"Streaming eval samples from {ds_name}")
    ds = load_dataset(ds_name, split="train", streaming=True).cast_column("audio", Audio(sampling_rate=sr))

    rows, paths = [], []
    for idx, item in enumerate(ds):
        if len(rows) >= MAX_SAMPLES:
            break
        ref = norm_ks(item.get("sentence") or item.get("text") or item.get("transcription") or "")
        if len(ref) < 8:
            continue
        wav = np.asarray(item["audio"]["array"], dtype=np.float32)
        dur = len(wav) / sr
        if dur < 1.0 or dur > 15.0:
            continue
        p = os.path.join(TMP_WAVS, f"s_{idx:05d}.wav")
        sf.write(p, wav, sr)
        lufs = float(meter.integrated_loudness(wav))
        rows.append({
            "id": f"eval_{SHARD_ID}_{idx}",
            "dataset": ds_name,
            "ref": ref,
            "duration_s": round(dur, 2),
            "lufs": round(lufs, 2) if np.isfinite(lufs) else -99.0,
            "peak": round(float(np.max(np.abs(wav))), 4),
        })
        paths.append(p)

    if asr is not None:
        log(f"Transcribing {len(paths)} clips with Yemberzal NeMo TDT on CPU...")
        with torch.inference_mode():
            hyps = asr.transcribe(paths, batch_size=4, verbose=False)
        hyps = hyps[0] if isinstance(hyps, tuple) else hyps
    else:
        log(f"Transcribing {len(paths)} clips with Whisper-small on CPU...")
        hyps = [whisper_asr(p)["text"] for p in paths]

    tot_chars, tot_cdist, tot_words, tot_wdist = 0, 0, 0, 0
    for r, h in zip(rows, hyps):
        hyp = norm_ks(getattr(h, "text", h))
        ref = r["ref"]
        cd = edit_dist(ref, hyp)
        wd = edit_dist(ref.split(), hyp.split())
        r["hyp"] = hyp
        r["cer"] = round(cd / max(1, len(ref)), 4)
        r["wer"] = round(wd / max(1, len(ref.split())), 4)
        tot_chars += len(ref)
        tot_cdist += cd
        tot_words += len(ref.split())
        tot_wdist += wd

    pq.write_table(pa.Table.from_pylist(rows), OUT_PARQUET, compression="zstd")
    summary = {
        "shard_id": SHARD_ID,
        "dataset": ds_name,
        "samples": len(rows),
        "cer": round(tot_cdist / max(1, tot_chars), 4),
        "wer": round(tot_wdist / max(1, tot_words), 4),
        "elapsed_min": round((time.time() - T0) / 60, 2),
    }
    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("COMPLETE:", json.dumps(summary))


if __name__ == "__main__":
    main()
