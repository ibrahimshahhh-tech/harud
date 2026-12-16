# Extra Kashmiri voices from the original IndicVoices Kashmiri mirror (humair025/KashmiriSpeech-IndicVoices,
# 160k rows, 537 labelled speakers with gender; source licence CC BY 4.0, AI4Bharat). One Kaggle T4 session:
# stream each parquet shard, keep clean Read/Extempore clips 1.5-15 s, pick the best speakers, SNAC-encode on GPU.
# Output: /kaggle/working/iv2_snac.parquet (same columns as rasa_snac.parquet) + iv2_speakers.json
import collections, glob, io, json, os, subprocess, sys, time, unicodedata
T0 = time.time()
OUT = "/kaggle/working"; TMP = "/tmp/iv2"; os.makedirs(TMP, exist_ok=True)
REPO = "https://huggingface.co/datasets/humair025/KashmiriSpeech-IndicVoices/resolve/main/Kashmiri_data/kashmiri"
SHARDS = [f"train-{i:05d}-of-00040.parquet" for i in range(40)] + ["valid-00000-of-00001.parquet"]
MIN_SPK_MIN, CAP_SPK_MIN, NAMED_MIN, TOTAL_H, MIN_SNR = 1.0, 40.0, 5.0, 15.0, 30.0  # v2: 663 spk avg 2.6 min -> keep small speakers too
AUDIO_START = 128266


def log(m): print(f"[{(time.time()-T0)/60:6.1f} min] {m}", flush=True)


def sh(c): print("$", c, flush=True); subprocess.run(c, shell=True, check=True)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo no-gpu; nproc; df -h /tmp | tail -1")
sh("pip install -q snac pyloudnorm 2>&1 | tail -1")
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, soundfile as sf, librosa, pyloudnorm as pyln, torch
from snac import SNAC

# --- the same text cleanup as prep/normalize.py (copied here so the kernel is self-contained) ---
import tarfile
VOCAB = None
for tgz in glob.glob("/kaggle/input/**/ks_code.tar.gz", recursive=True):  # prep/vocab.txt lives inside the code bundle
    tarfile.open(tgz).extractall("/tmp/ks"); break
vf = glob.glob("/tmp/ks/**/vocab.txt", recursive=True)
if vf:
    VOCAB = set(l.split("\t")[0] for l in open(vf[0], encoding="utf-8").read().split("\n") if l)
log(f"vocab: {len(VOCAB) if VOCAB else 'none'} symbols; inputs: {glob.glob('/kaggle/input/*/*')[:10]}")
import re
MAP = {"ك": "ک", "ي": "ی", "ه": "ہ", "۔": ".", "؟": "?", "،": ",", "‌": "", "‍": "", "ؐ": "", "ؔ": "",
       "“": "", "”": "", "‘": "", "’": "", '"': "", "'": "", "(": "", ")": "", "[": "", "]": "", "«": "", "»": ""}
def normalize(t):
    t = unicodedata.normalize("NFC", t)
    if re.search(r"[0-9٠-٩۰-۹]", t):
        return None
    t = "".join(MAP.get(ch, ch) for ch in t)
    t = re.sub(r"\s*([.,?!;:])\s*", r"\1 ", t); t = re.sub(r"([.,?!;:])(\s*[.,?!;:])+", r"\1 ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t or None


DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 4)
log(f"SNAC on {DEV}")
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(DEV)
meter = pyln.Meter(24000)


def encode(y24):
    with torch.inference_mode():
        c = snac.encode(torch.from_numpy(y24.astype(np.float32))[None, None].to(DEV))
    c0, c1, c2 = (x[0].cpu().numpy() for x in c); n = len(c0); ids = np.empty(n * 7, dtype=np.int32)
    ids[0::7] = c0 + AUDIO_START; ids[1::7] = c1[0::2] + AUDIO_START + 4096; ids[2::7] = c2[0::4] + AUDIO_START + 2 * 4096
    ids[3::7] = c2[1::4] + AUDIO_START + 3 * 4096; ids[4::7] = c1[1::2] + AUDIO_START + 4 * 4096
    ids[5::7] = c2[2::4] + AUDIO_START + 5 * 4096; ids[6::7] = c2[3::4] + AUDIO_START + 6 * 4096
    return ids.tolist()


# pass 1: stream shards, keep candidate clips (encoded right away; selection happens at the end)
cands = []  # dict rows incl. speaker_id, gender, snr
drop = collections.Counter(); meta = {}
for s in SHARDS:
    f = f"{TMP}/{s}"
    sh(f"curl -sSL --retry 5 -C - -o {f} {REPO}/{s}")
    pf = pq.ParquetFile(f)
    cols = [c for c in pf.schema_arrow.names if c in ("audio_filepath", "normalized", "text", "duration", "speaker_id", "gender", "scenario", "age_group", "district")]
    for batch in pf.iter_batches(batch_size=32, columns=cols):
        for r in batch.to_pylist():
            if r["gender"] not in ("Male", "Female") or r["scenario"] not in ("Read", "Extempore"):
                drop["scenario/gender"] += 1; continue
            if not (1.5 <= (r["duration"] or 0) <= 15.0):
                drop["duration"] += 1; continue
            text = normalize(r.get("normalized") or r.get("text") or "")
            if text is None or len(text) < 4 or (VOCAB and not set(text) <= VOCAB):
                drop["text"] += 1; continue
            a = r["audio_filepath"]
            y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True); y = y.mean(1)
            if sr != 24000:
                y = librosa.resample(y, orig_sr=sr, target_sr=24000)
            y, _ = librosa.effects.trim(y, top_db=40); dur = len(y) / 24000
            if dur < 1.0 or dur > 15.0:
                drop["duration"] += 1; continue
            frames = librosa.feature.rms(y=y, frame_length=600, hop_length=240)[0] + 1e-6
            snr = float(20 * np.log10(np.percentile(frames, 90) / np.percentile(frames, 10)))
            if snr < MIN_SNR:
                drop["noisy"] += 1; continue
            try:
                y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -20.0)
            except Exception:
                drop["loudness"] += 1; continue
            y = y * min(1.0, 0.97 / max(1e-6, np.abs(y).max()))
            cands.append({"path": a.get("path") or f"{s}:{len(cands)}", "speaker_id": r["speaker_id"], "gender": r["gender"], "snr": snr,
                          "style": "", "text": text, "dur": dur, "codes": encode(y)})
            meta.setdefault(r["speaker_id"], {"gender": r["gender"], "age": r.get("age_group"), "district": r.get("district")})
    os.remove(f)
    hrs = sum(c["dur"] for c in cands) / 3600
    log(f"{s}: {len(cands)} clean clips, {hrs:.1f} h, {len(meta)} speakers, dropped {dict(drop)}")

# save every clean candidate first (selection can be redone offline without re-encoding)
pq.write_table(pa.Table.from_pylist([{k: c[k] for k in ("path", "speaker_id", "gender", "snr", "text", "dur", "codes")} for c in cands]),
               f"{OUT}/iv2_all_snac.parquet", compression="zstd")
log(f"saved iv2_all_snac.parquet: {len(cands)} clips, {sum(c['dur'] for c in cands)/3600:.1f} h, {len(meta)} speakers")

# pass 2: speakers ranked by clean minutes; named voices for >= NAMED_MIN min, the rest keep an id tag (prosody data);
# take speakers in rank order until TOTAL_H hours, cap CAP_SPK_MIN per speaker
by = collections.defaultdict(list)
for c in cands: by[c["speaker_id"]].append(c)
mins = {k: sum(c["dur"] for c in v) / 60 for k, v in by.items()}
ranked = [k for k in sorted(by, key=lambda k: -min(mins[k], CAP_SPK_MIN)) if mins[k] >= MIN_SPK_MIN]
num = {"Male": 1, "Female": 1}; rows = []; info = []; tot_all = 0.0
for k in ranked:
    if tot_all / 3600 >= TOTAL_H: break
    g = meta[k]["gender"]
    if mins[k] >= NAMED_MIN:
        num[g] += 1; tag = f"Kashmiri ({g} {num[g]})"
    else:
        tag = f"Kashmiri ({g} {k[-6:]})"
    clips = sorted(by[k], key=lambda c: -c["snr"]); kept = []; tot = 0.0
    for c in clips:
        if tot + c["dur"] > CAP_SPK_MIN * 60: break
        kept.append(c); tot += c["dur"]
    tot_all += tot
    for c in kept:
        rows.append({"path": c["path"], "speaker": tag, "style": "", "text": c["text"], "dur": c["dur"], "codes": c["codes"]})
    info.append({"tag": tag, "speaker_id": k, **meta[k], "minutes": round(tot / 60, 1), "clips": len(kept), "snr_median": round(float(np.median([c["snr"] for c in kept])), 1)})
    if mins[k] >= NAMED_MIN:
        log(f"{tag:<22} {k} {g} {meta[k]['age']} {meta[k]['district']}: {tot/60:.1f} min, {len(kept)} clips, SNR {info[-1]['snr_median']}")
log(f"named voices: {sum(1 for i in info if ' ' in i['tag'].split('(')[1] and not i['tag'].split()[-1].rstrip(')').isdigit() is False)}; speakers total {len(info)}")
pq.write_table(pa.Table.from_pylist(rows), f"{OUT}/iv2_snac.parquet", compression="zstd")
json.dump({"source": "humair025/KashmiriSpeech-IndicVoices (IndicVoices, AI4Bharat, CC BY 4.0)", "speakers": info}, open(f"{OUT}/iv2_speakers.json", "w"), indent=1, ensure_ascii=False)
log(f"wrote iv2_snac.parquet: {len(rows)} rows, {sum(r['dur'] for r in rows)/3600:.2f} h, {len(info)} speakers "
    f"({sum(1 for i in info if i['gender']=='Male')} M / {sum(1 for i in info if i['gender']=='Female')} F)")
