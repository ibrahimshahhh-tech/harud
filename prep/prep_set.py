"""Turn HF parquet shards into Matcha training data.

usage: python -I prep/prep_set.py <name> <parquet glob> [--path-regex REGEX]
writes data/wavs/<name>/*.wav (22050 Hz mono, trimmed, loudness-normalised)
       data/filelists/<name>_{train,val}.txt  (abs_wav_path|text)
       data/filelists/<name>_report.txt       (what was kept/dropped and why)
"""
import argparse, glob, io, os, re, sys, random, collections
import numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq, pyloudnorm as pyln

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize, load_vocab
VOCAB = set(load_vocab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab.txt")))

SR = 22050
ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("pattern")
ap.add_argument("--path-regex", default=None, help="keep only rows whose audio.path matches")
ap.add_argument("--val", type=int, default=100)
a = ap.parse_args()

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
wavdir = os.path.join(root, "wavs", a.name); os.makedirs(wavdir, exist_ok=True)
fldir = os.path.join(root, "filelists"); os.makedirs(fldir, exist_ok=True)
meter = pyln.Meter(SR)
drop = collections.Counter(); kept = []
rx = re.compile(a.path_regex) if a.path_regex else None

for f in sorted(glob.glob(a.pattern)):
    for i, r in enumerate(pq.read_table(f).to_pylist()):
        p = r["audio"]["path"]
        if rx and not rx.search(p):
            drop["path_filter"] += 1; continue
        text = normalize(r["text"])
        if text is None:
            drop["digits_or_empty"] += 1; continue
        if not set(text) <= VOCAB:
            drop["oov_symbol"] += 1; continue
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        y = y.mean(1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        y, _ = librosa.effects.trim(y, top_db=40)
        dur = len(y) / SR
        if dur < 1.0 or dur > 15.0:
            drop["duration"] += 1; continue
        try:
            y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -20.0)
        except Exception:
            drop["loudness_fail"] += 1; continue
        pk = np.abs(y).max()
        if pk > 0.97:
            y = y * (0.97 / pk)
        stem = f"{os.path.splitext(os.path.basename(f))[0]}_{i:05d}"
        out = os.path.join(wavdir, stem + ".wav")
        sf.write(out, y, SR, subtype="PCM_16")
        kept.append((out, text, dur, p))

# drop text/duration misalignments: chars-per-second outside median +- 4 MAD
cps = np.array([len(t) / d for _, t, d, _ in kept])
med = np.median(cps); mad = np.median(np.abs(cps - med))
ok = np.abs(cps - med) <= 4 * 1.4826 * mad
drop["chars_per_sec_outlier"] = int((~ok).sum())
for (out, *_), good in zip(kept, ok):
    if not good:
        os.remove(out)
kept = [k for k, g in zip(kept, ok) if g]

random.Random(0).shuffle(kept)
val, train = kept[: a.val], kept[a.val :]
for split, rows in (("train", train), ("val", val)):
    with open(os.path.join(fldir, f"{a.name}_{split}.txt"), "w", encoding="utf-8") as fh:
        for out, t, _, _ in rows:
            fh.write(f"{out}|{t}\n")

hours = sum(d for _, _, d, _ in kept) / 3600
rep = (f"{a.name}: kept {len(kept)} clips, {hours:.2f} h (train {len(train)}, val {len(val)})\n"
       f"chars/sec median {med:.1f}, MAD {mad:.2f}\ndropped: {dict(drop)}\n")
open(os.path.join(fldir, f"{a.name}_report.txt"), "w").write(rep)
print(rep)
