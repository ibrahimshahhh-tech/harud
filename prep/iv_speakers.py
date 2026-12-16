"""Find the speakers inside the IndicVoices-R Kashmiri clips (iv_Kashmiri_*.wav in Bolbosh), which carry no speaker label.

Pass 1 (this script): embed every iv clip with Resemblyzer, estimate its noise floor, save data/iv_embeds.npz.
Pass 2 (iv_cluster.py): cluster the embeddings into speakers and rank them by clean minutes.
usage: python -I prep/iv_speakers.py '<bolbosh parquet glob>' data/iv_embeds.npz
"""
import glob, io, sys, time
import numpy as np, pyarrow.parquet as pq, soundfile as sf, librosa
from resemblyzer import VoiceEncoder, preprocess_wav

pattern, out = sys.argv[1], sys.argv[2]
enc = VoiceEncoder("cpu", verbose=False)
paths, texts, durs, snrs, embs = [], [], [], [], []
t0 = time.time()
for f in sorted(glob.glob(pattern)):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            p = r["audio"]["path"]
            if not p.startswith("iv_"):
                continue
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            y = y.mean(1)
            if sr != 16000:
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            dur = len(y) / 16000
            if dur < 1.5:
                continue
            frames = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0] + 1e-6
            snr = 20 * np.log10(np.percentile(frames, 90) / np.percentile(frames, 10))  # speech peaks vs quiet floor
            w = preprocess_wav(y, source_sr=16000)
            if len(w) < 16000:
                continue
            embs.append(enc.embed_utterance(w)); paths.append(p); texts.append(r["text"]); durs.append(dur); snrs.append(snr)
    print(f"{f.split('/')[-1]}: {len(paths)} iv clips, {sum(durs)/3600:.2f} h, {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(out, emb=np.array(embs, dtype=np.float32), path=np.array(paths), text=np.array(texts), dur=np.array(durs), snr=np.array(snrs))
print(f"wrote {out}: {len(paths)} clips, {sum(durs)/3600:.2f} h, SNR median {np.median(snrs):.1f} dB")
