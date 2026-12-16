# Transcribe every wavs/<system>/*.wav with the Yemberzal Kashmiri ASR (NeMo TDT), CPU.
# Output: /kaggle/working/hyp_<system>.tsv (uid \t hypothesis). Scoring is done on the Mac.
import glob, os, subprocess, time
T0 = time.time()


def sh(c):
    print("$", c, flush=True); subprocess.run(c, shell=True, check=True)


sh("python --version; nproc; free -g | head -2")
sh("pip install -q 'nemo_toolkit[asr]==2.7.3' 2>&1 | tail -3; pip install -q 'protobuf>=6.33.5' 2>&1 | tail -2")  # nemo pins protobuf 5; google-cloud (via smart_open) needs 6| tail -3")
from huggingface_hub import hf_hub_download
import librosa, soundfile as sf, torch
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

ck = hf_hub_download("yashwardhan20417/Yemberzal", "best_epoch28.nemo", cache_dir="/tmp/hf")
m = EncDecHybridRNNTCTCBPEModel.restore_from(ck, map_location="cpu")
m.change_decoding_strategy(decoder_type="rnnt"); m.eval()
sr = m.cfg.preprocessor.sample_rate
print("model sr", sr, f"{(time.time()-T0)/60:.1f} min", flush=True)
root = os.path.dirname(glob.glob("/kaggle/input/**/real/A00.wav", recursive=True)[0].rsplit("/real/", 1)[0] + "/real")
for d in sorted(glob.glob(f"{root}/*/")):
    name = os.path.basename(d.rstrip("/")); fs = sorted(glob.glob(f"{d}*.wav"))
    tmp = f"/tmp/16k/{name}"; os.makedirs(tmp, exist_ok=True); paths = []
    for f in fs:
        y, _ = librosa.load(f, sr=sr, mono=True); p = f"{tmp}/{os.path.basename(f)}"; sf.write(p, y, sr); paths.append(p)
    with torch.inference_mode():
        out = m.transcribe(paths, batch_size=4, verbose=False)
    out = out[0] if isinstance(out, tuple) else out
    with open(f"/kaggle/working/hyp_{name}.tsv", "w", encoding="utf-8") as fh:
        for f, h in zip(fs, out):
            fh.write(f"{os.path.splitext(os.path.basename(f))[0]}\t{getattr(h, 'text', h)}\n")
    print(f"{name}: {len(fs)} files, {(time.time()-T0)/60:.1f} min", flush=True)
