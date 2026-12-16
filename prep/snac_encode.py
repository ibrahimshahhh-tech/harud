"""Encode RASA Kashmiri (KAS_M_* + KAS_F_*) into svara/Orpheus training rows.

Each row: speaker ("Kashmiri (Male)"/"Kashmiri (Female)"), style tag (from the RASA filename),
normalised text, and the 7-per-frame SNAC audio token ids (already offset into the model vocab).
Test sets in eval/*.tsv are excluded. Same audio cleanup as prep_set.py (trim, -20 LUFS, 1-15 s).
usage: python -I prep/snac_encode.py '<parquet glob>' out.parquet
"""
import glob, io, json, os, sys, time, collections
import numpy as np, soundfile as sf, librosa, pyarrow as pa, pyarrow.parquet as pq, pyloudnorm as pyln, torch
from snac import SNAC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize, load_vocab

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOCAB = set(load_vocab(os.path.join(ROOT, "prep", "vocab.txt")))
AUDIO_START = 128266
STYLE = {"ANGER": "anger", "HAPPY": "happy", "SAD": "sad", "FEAR": "fear", "SURPRISE": "surprise", "DISGUST": "disgust"}

pattern, out_path = sys.argv[1], sys.argv[2]
pathof = json.load(open(os.path.join(ROOT, "data", "filelists", "bolbosh_paths.json")))
held_out = set()
for t in glob.glob(os.path.join(ROOT, "eval", "*.tsv")):
    for line in open(t, encoding="utf-8"):
        held_out.add(pathof[os.path.splitext(os.path.basename(line.split("\t")[1]))[0]])

dev = "cpu"  # MPS stalls when other sessions share the GPU; CPU measured 17x realtime
torch.set_num_threads(4)
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(dev)
meter = pyln.Meter(24000)
rows, drop = [], collections.Counter()
t0 = time.time()
for f in sorted(glob.glob(pattern)):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            p = r["audio"]["path"]
            if not p.startswith(("KAS_M_", "KAS_F_")):
                continue
            if p in held_out:
                drop["held_out_test"] += 1; continue
            text = normalize(r["text"])
            if text is None or not set(text) <= VOCAB:
                drop["text"] += 1; continue
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=24000)
            y, _ = librosa.effects.trim(y, top_db=40)
            dur = len(y) / 24000
            if dur < 1.0 or dur > 15.0:
                drop["duration"] += 1; continue
            try:
                y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -20.0)
            except Exception:
                drop["loudness"] += 1; continue
            y = y * min(1.0, 0.97 / max(1e-6, np.abs(y).max()))
            with torch.inference_mode():
                c = snac.encode(torch.from_numpy(y.astype(np.float32))[None, None].to(dev))
            c0, c1, c2 = (x[0].cpu().numpy() for x in c)
            n = len(c0)
            ids = np.empty(n * 7, dtype=np.int32)
            ids[0::7] = c0 + AUDIO_START
            ids[1::7] = c1[0::2] + AUDIO_START + 4096
            ids[2::7] = c2[0::4] + AUDIO_START + 2 * 4096
            ids[3::7] = c2[1::4] + AUDIO_START + 3 * 4096
            ids[4::7] = c1[1::2] + AUDIO_START + 4 * 4096
            ids[5::7] = c2[2::4] + AUDIO_START + 5 * 4096
            ids[6::7] = c2[3::4] + AUDIO_START + 6 * 4096
            parts = p.split("_")
            rows.append({"path": p, "speaker": "Kashmiri (Male)" if parts[1] == "M" else "Kashmiri (Female)",
                         "style": STYLE.get(parts[2], ""), "text": text, "dur": dur, "codes": ids.tolist()})
    done = len(rows); hrs = sum(x["dur"] for x in rows) / 3600
    print(f"{os.path.basename(f)}: {done} rows, {hrs:.2f} h, {time.time()-t0:.0f}s elapsed", flush=True)

pq.write_table(pa.Table.from_pylist(rows), out_path, compression="zstd")
spk = collections.Counter(x["speaker"] for x in rows); sty = collections.Counter(x["style"] or "neutral" for x in rows)
print(f"wrote {out_path}: {len(rows)} rows, {sum(x['dur'] for x in rows)/3600:.2f} h | {dict(spk)} | {dict(sty)} | dropped {dict(drop)}")
