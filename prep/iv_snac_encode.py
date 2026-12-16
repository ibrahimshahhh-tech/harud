"""Pass 3: SNAC-encode the chosen IndicVoices-R speakers as extra svara training voices.

Speakers come from iv_cluster.py (default: clusters with >= --min-minutes clean minutes and SNR >= --min-snr).
Gender is read off the voice (median f0 of 15 clips: < 165 Hz = Male) and the tag numbering continues after the
RASA voices: "Kashmiri (Male 2)", "Kashmiri (Female 2)", ... Rows match prep/snac_encode.py so the trainer can
read both parquets. Test sentences are never in these clips (different corpus).
usage: python -I prep/iv_snac_encode.py data/iv_speakers_t0.20.json '<bolbosh parquet glob>' data/iv_snac.parquet
"""
import argparse, collections, glob, io, json, os, sys, time
import numpy as np, soundfile as sf, librosa, pyarrow as pa, pyarrow.parquet as pq, pyloudnorm as pyln, torch
from snac import SNAC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize, load_vocab

ap = argparse.ArgumentParser()
ap.add_argument("speakers"); ap.add_argument("pattern"); ap.add_argument("out")
ap.add_argument("--min-minutes", type=float, default=20); ap.add_argument("--min-snr", type=float, default=40)
a = ap.parse_args()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOCAB = set(load_vocab(os.path.join(ROOT, "prep", "vocab.txt")))
AUDIO_START = 128266

S = [s for s in json.load(open(a.speakers))["speakers"] if s["clean_minutes"] >= a.min_minutes and s["snr_median"] >= a.min_snr]
clip2spk = {p: s["id"] for s in S for p in s["paths_clean"]}
print(f"{len(S)} speakers, {sum(s['clean_minutes'] for s in S)/60:.1f} h clean, {len(clip2spk)} clips", flush=True)

# first pass over the shards: collect raw audio for the chosen clips (16 kHz for f0, 24 kHz for SNAC)
torch.set_num_threads(4)
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
meter = pyln.Meter(24000)
f0_samples = collections.defaultdict(list); pending = collections.defaultdict(list)
rows, drop = [], collections.Counter(); t0 = time.time()


def encode(y24):
    with torch.inference_mode():
        c = snac.encode(torch.from_numpy(y24.astype(np.float32))[None, None])
    c0, c1, c2 = (x[0].numpy() for x in c); n = len(c0); ids = np.empty(n * 7, dtype=np.int32)
    ids[0::7] = c0 + AUDIO_START; ids[1::7] = c1[0::2] + AUDIO_START + 4096; ids[2::7] = c2[0::4] + AUDIO_START + 2 * 4096
    ids[3::7] = c2[1::4] + AUDIO_START + 3 * 4096; ids[4::7] = c1[1::2] + AUDIO_START + 4 * 4096
    ids[5::7] = c2[2::4] + AUDIO_START + 5 * 4096; ids[6::7] = c2[3::4] + AUDIO_START + 6 * 4096
    return ids.tolist()


for f in sorted(glob.glob(a.pattern)):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            p = r["audio"]["path"]
            if p not in clip2spk:
                continue
            text = normalize(r["text"])
            if text is None or not set(text) <= VOCAB:
                drop["text"] += 1; continue
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True); y = y.mean(1)
            y = librosa.resample(y, orig_sr=sr, target_sr=24000); y, _ = librosa.effects.trim(y, top_db=40)
            dur = len(y) / 24000
            if dur < 1.0 or dur > 15.0:
                drop["duration"] += 1; continue
            try:
                y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -20.0)
            except Exception:
                drop["loudness"] += 1; continue
            y = y * min(1.0, 0.97 / max(1e-6, np.abs(y).max()))
            spk = clip2spk[p]
            if len(f0_samples[spk]) < 15:
                f0, _, _ = librosa.pyin(librosa.resample(y, orig_sr=24000, target_sr=16000), fmin=60, fmax=500, sr=16000)
                f0 = f0[~np.isnan(f0)]
                if len(f0):
                    f0_samples[spk].append(float(np.median(f0)))
            rows.append({"path": p, "spk_cluster": spk, "style": "", "text": text, "dur": dur, "codes": encode(y)})
    print(f"{os.path.basename(f)}: {len(rows)} rows, {sum(x['dur'] for x in rows)/3600:.2f} h, {time.time()-t0:.0f}s", flush=True)

# gender + tag numbering (RASA already uses "Kashmiri (Male)" / "Kashmiri (Female)" = number 1)
gender = {s["id"]: ("Male" if np.median(f0_samples[s["id"]] or [150]) < 165 else "Female") for s in S}
counter = {"Male": 1, "Female": 1}; tag = {}
for s in S:  # S is ranked by clean minutes, so Male 2 is the biggest male voice
    g = gender[s["id"]]; counter[g] += 1; tag[s["id"]] = f"Kashmiri ({g} {counter[g]})"
    print(f"cluster {s['id']:>3}: {tag[s['id']]:<22} f0 {np.median(f0_samples[s['id']] or [0]):.0f} Hz, {s['clean_minutes']:.0f} clean min, SNR {s['snr_median']:.0f}")
for r in rows:
    r["speaker"] = tag[r.pop("spk_cluster")]
pq.write_table(pa.Table.from_pylist([{k: r[k] for k in ("path", "speaker", "style", "text", "dur", "codes")} for r in rows]), a.out, compression="zstd")
spk = collections.Counter(r["speaker"] for r in rows)
print(f"wrote {a.out}: {len(rows)} rows, {sum(r['dur'] for r in rows)/3600:.2f} h | {dict(spk)} | dropped {dict(drop)}")
json.dump({str(k): {"tag": tag[k], "f0": float(np.median(f0_samples[k] or [0]))} for k in tag}, open(os.path.splitext(a.out)[0] + "_tags.json", "w"), indent=1)
