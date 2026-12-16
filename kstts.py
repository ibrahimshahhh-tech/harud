"""Kashmiri TTS: text -> WAV with our from-scratch Matcha checkpoint.

usage: .venv/bin/python kstts.py "کٲشُر متن" -o out.wav [--ckpt PATH] [--rate 1.0] [--steps 10] [--temp 0.667]
"""
import argparse, os, sys, time
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "matcha"))
from matcha.cli import load_vocoder, to_waveform  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("text", help="text, or a TSV file (id<TAB>...<TAB>text, text = last column) when --batch-out is given")
ap.add_argument("--batch-out", help="directory: synthesise every line of the TSV to <id>.wav")
ap.add_argument("-o", "--out", default="out.wav")
ap.add_argument("--ckpt", default=os.path.join(ROOT, "ckpt", "kstts.ckpt"))
ap.add_argument("--vocoder", default=os.path.join(ROOT, "ckpt", "hifigan_univ_v1"))
ap.add_argument("--rate", type=float, default=1.0, help=">1 slower, <1 faster (length_scale)")
ap.add_argument("--steps", type=int, default=10, help="ODE steps; more = cleaner, slower")
ap.add_argument("--temp", type=float, default=0.667)
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()

dev = torch.device("cpu" if a.cpu or not torch.backends.mps.is_available() else "mps")
model = MatchaTTS.load_from_checkpoint(a.ckpt, map_location=dev, weights_only=False).eval()
vocoder, denoiser = load_vocoder("hifigan_univ_v1", a.vocoder, dev)

def say(text, path):
    seq, clean = text_to_sequence(text, ["kashmiri_cleaners"])
    x = torch.tensor(intersperse(seq, 0), dtype=torch.long, device=dev)[None]
    xl = torch.tensor([x.shape[-1]], dtype=torch.long, device=dev)
    t0 = time.time()
    with torch.inference_mode():
        out = model.synthesise(x, xl, n_timesteps=a.steps, temperature=a.temp, spks=None, length_scale=a.rate)
        wav = to_waveform(out["mel"], vocoder, denoiser)
    sf.write(path, wav.numpy(), 22050, "PCM_16")
    print(f"{path}: {len(wav)/22050:.2f}s audio in {time.time()-t0:.2f}s on {dev}", flush=True)


if a.batch_out:
    os.makedirs(a.batch_out, exist_ok=True)
    for line in open(a.text, encoding="utf-8"):
        if line.strip():
            cols = line.rstrip("\n").split("\t")
            say(cols[-1], os.path.join(a.batch_out, f"{cols[0]}.wav"))
else:
    say(a.text, a.out)
