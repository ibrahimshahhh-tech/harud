# Harud Mini vocoder: fine-tune the universal HiFi-GAN (the one Matcha-TTS uses) on the RASA Kashmiri studio audio.
# Works on Kaggle (OUT=/kaggle/working) and Colab (OUT=/content/out). No Kaggle token needed: audio streams from
# the Bolbosh dataset on Hugging Face, the universal generator comes from the Matcha-TTS GitHub release.
# Output: OUT/harud_mini_vocoder/{g_latest.pt (Matcha load_vocoder format: {'generator': state}), config.json, log}
import glob, io, json, os, subprocess, sys, time
T0 = time.time()
OUT = os.environ.get("OUT", "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content/out")
WORK = os.environ.get("WORK", "/tmp/hg"); TRAIN_MIN = int(os.environ.get("TRAIN_MINUTES", "165"))
MAX_HOURS = float(os.environ.get("MAX_HOURS", "8"))  # of audio to use (first N h of KAS_M is plenty for a vocoder)
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)


def log(m): print(f"[{(time.time()-T0)/60:6.1f} min] {m}", flush=True)


def sh(c, check=True): print("$", c, flush=True); return subprocess.run(c, shell=True, check=check)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp | tail -1")
sh("pip install -q soundfile librosa pyloudnorm pyarrow tensorboard gdown 2>&1 | tail -1")
import numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq, pyloudnorm as pyln

# 1. audio: KAS_M clips from Bolbosh (parquet shards), 22.05 kHz, trimmed, -20 LUFS, 1-15 s
REPO = "https://huggingface.co/datasets/GAASH-Lab/Bolbosh/resolve/main/data"
shards = [f"train-{i:05d}-of-00018" for i in range(18)] + [f"validation-0000{i}-of-00003" for i in range(3)] + [f"test-0000{i}-of-00002" for i in range(2)]
wavdir = f"{WORK}/wavs"; os.makedirs(wavdir, exist_ok=True); meter = pyln.Meter(22050); ids = []; hours = 0.0
for s in shards:
    if hours >= MAX_HOURS: break
    f = f"{WORK}/{s}.parquet"; sh(f"curl -sSL --retry 5 -C - -o {f} {REPO}/{s}.parquet")
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            p = r["audio"]["path"]
            if not p.startswith("KAS_M_"): continue
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True); y = y.mean(1)
            if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            y, _ = librosa.effects.trim(y, top_db=40); d = len(y) / 22050
            if d < 1.0 or d > 15.0: continue
            try: y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -20.0)
            except Exception: continue
            y = y * min(1.0, 0.97 / max(1e-6, np.abs(y).max())); uid = os.path.splitext(p)[0]
            sf.write(f"{wavdir}/{uid}.wav", y, 22050, "PCM_16"); ids.append(uid); hours += d / 3600
            if hours >= MAX_HOURS: break
        if hours >= MAX_HOURS: break
    os.remove(f); log(f"{s}: {len(ids)} clips, {hours:.2f} h")
val = ids[:60]; train = ids[60:]
open(f"{WORK}/train.txt", "w").write("\n".join(train) + "\n"); open(f"{WORK}/val.txt", "w").write("\n".join(val) + "\n")

# 2. HiFi-GAN + universal checkpoint (generator from Matcha's release; discriminator from the UNIVERSAL_V1 drive folder if reachable)
sh(f"git clone -q https://github.com/jik876/hifi-gan {WORK}/hifi-gan")
ck = f"{WORK}/ckpt"; os.makedirs(ck, exist_ok=True)
# the drive folder is the whole hifi-gan release tree; UNIVERSAL_V1/ holds g_02500000 + do_02500000 (+ config)
sh(f"cd {ck} && gdown --folder 1-eEYTB5Av9jNql0WGBlRoi-WH2J7bp5Y -O univ 2>&1 | tail -2; ls -la univ/UNIVERSAL_V1; "
   f"cp univ/UNIVERSAL_V1/g_02500000 univ/UNIVERSAL_V1/do_02500000 . ", check=False)
if not os.path.exists(f"{ck}/g_02500000"):
    sh(f"gdown --fuzzy -O {ck}/g_02500000 'https://drive.google.com/uc?id=1-eEYTB5Av9jNql0WGBlRoi-WH2J7bp5Y'", check=False)
import torch
for n in ("g_02500000", "do_02500000"):
    f = f"{ck}/{n}"
    if os.path.exists(f):
        try: torch.load(f, map_location="cpu", weights_only=False); log(f"{n}: loads ok ({os.path.getsize(f)//2**20} MB)")
        except Exception as e: log(f"{n}: NOT a checkpoint ({e}); removing"); os.remove(f)
assert os.path.exists(f"{ck}/g_02500000"), "no usable universal generator"
have_do = os.path.exists(f"{ck}/do_02500000"); log(f"generator ok; discriminator checkpoint: {have_do}")
cfg = json.load(open(f"{WORK}/hifi-gan/config_v1.json"))
cfg.update({"batch_size": 16, "learning_rate": 0.00005 if have_do else 0.0001, "lr_decay": 1.0, "segment_size": 8192, "num_workers": 2,
            "fmax": 8000, "fmax_for_loss": None, "sampling_rate": 22050, "num_mels": 80, "n_fft": 1024, "hop_size": 256, "win_size": 1024})
json.dump(cfg, open(f"{WORK}/config.json", "w"), indent=1)
# train.py only loads the generator when BOTH g_ and do_ exist; let it start from the generator alone too
tp = f"{WORK}/hifi-gan/train.py"; t = open(tp).read()
t = t.replace("    if cp_g is None or cp_do is None:\n        state_dict_do = None\n        last_epoch = -1\n",
              "    if cp_g is None or cp_do is None:\n        state_dict_do = None\n        last_epoch = -1\n"
              "        if cp_g is not None:\n            generator.load_state_dict(load_checkpoint(cp_g, device)['generator'])\n            print('generator warm-started from', cp_g)\n")
# new librosa wants keyword args for filters.mel; new torch.stft needs return_complex
mp = f"{WORK}/hifi-gan/meldataset.py"; m = open(mp).read()
m = m.replace("librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)", "librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)")
m = m.replace("onesided=True)", "onesided=True, return_complex=True)\n    spec = torch.view_as_real(spec)")
assert "n_mels=num_mels" in m and "view_as_real" in m, "meldataset patch failed"; open(mp, "w").write(m)
# PyTorch >= 2.6 defaults torch.load to weights_only=True, which rejects these old pickles -> patch the repo's loader
up = f"{WORK}/hifi-gan/utils.py"; u = open(up).read()
u = u.replace("torch.load(filepath, map_location=device)", "torch.load(filepath, map_location=device, weights_only=False)")
assert "weights_only=False" in u, "utils.py patch failed"; open(up, "w").write(u)
# the universal checkpoint's optimizer state carries a decayed-to-nothing learning rate and an epoch count in the
# thousands; reset both so fine-tuning actually moves (constant lr = h.learning_rate)
t = t.replace("        optim_d.load_state_dict(state_dict_do['optim_d'])\n",
              "        optim_d.load_state_dict(state_dict_do['optim_d'])\n"
              "        for _o in (optim_g, optim_d):\n            for _pg in _o.param_groups: _pg['lr'] = h.learning_rate\n        last_epoch = -1\n")
assert "_pg['lr'] = h.learning_rate" in t, "optimizer patch failed"
open(tp, "w").write(t)
if not have_do:  # steps counter starts at 0 then; keep names distinct
    pass

# 3. train for TRAIN_MIN minutes, checkpoint every 2000 steps
log(f"training {len(train)} clips ({hours:.1f} h) for {TRAIN_MIN} min")
sh(f"cd {WORK}/hifi-gan && timeout {TRAIN_MIN*60} python train.py --config {WORK}/config.json --input_wavs_dir {wavdir} "
   f"--input_training_file {WORK}/train.txt --input_validation_file {WORK}/val.txt --checkpoint_path {ck} "
   f"--checkpoint_interval 2000 --validation_interval 2000 --summary_interval 200 --stdout_interval 200 --training_epochs 10000 "
   f"2>&1 | grep -v -i warn | tail -400 > {OUT}/hifigan_train.log; tail -5 {OUT}/hifigan_train.log", check=False)
gs = sorted(glob.glob(f"{ck}/g_*"), key=os.path.getmtime)
final = f"{OUT}/harud_mini_vocoder"; os.makedirs(final, exist_ok=True)
g = torch.load(gs[-1], map_location="cpu", weights_only=False); torch.save({"generator": g["generator"]}, f"{final}/g_latest.pt")
sh(f"cp {WORK}/config.json {final}/; ls -la {final}; grep -E 'Steps : [0-9]+000,' {OUT}/hifigan_train.log | tail -3")
log(f"done: {gs[-1]} -> {final}/g_latest.pt")
