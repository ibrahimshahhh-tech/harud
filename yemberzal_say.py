"""Synthesize Kashmiri with Yemberzal (GGUF via llama.cpp Metal + SNAC 24 kHz decode).

Prompt format and sampling defaults follow Kenpath/svara-tts-inference (tts_engine/encoder.py, api/models.py).
usage: python yemberzal_say.py --gguf PATH --speaker "Kashmiri (Male)" --out DIR  lines.tsv   (id<TAB>text)
"""
import argparse, os, sys, time
import numpy as np, soundfile as sf, torch
from llama_cpp import Llama
from snac import SNAC

BOS, EOT = 128000, 128009
SOS, EOS_SPEECH, SOH, EOH, SOA = 128257, 128258, 128259, 128260, 128261
AUDIO_TOKEN, AUDIO_START = 156939, 128266

ap = argparse.ArgumentParser()
ap.add_argument("lines"); ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--speaker", default="Kashmiri (Male)")
ap.add_argument("--style", default="", help="emotion tag for our fine-tune: happy sad anger fear surprise disgust")
ap.add_argument("--temp", type=float, default=0.4)  # sweep 14 Nov: 0.4 clearest (skCER 11.0 vs 13.0 at 0.75)
ap.add_argument("--top_p", type=float, default=0.9)
ap.add_argument("--rep", type=float, default=1.1); ap.add_argument("--max_tokens", type=int, default=2048)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

llm = Llama(model_path=a.gguf, n_ctx=4096, n_gpu_layers=-1, logits_all=False, verbose=False, seed=1234)
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()


def decode(audio_ids):
    codes = [t - AUDIO_START - (i % 7) * 4096 for i, t in enumerate(audio_ids)]
    n = len(codes) // 7
    codes = codes[: n * 7]
    if n == 0 or min(codes) < 0 or max(codes) > 4095:
        bad = [c for c in codes if c < 0 or c > 4095]
        raise ValueError(f"{n} frames, {len(bad)} out-of-range codes")
    l1, l2, l3 = [], [], []
    for f in range(n):
        c = codes[7 * f: 7 * f + 7]
        l1 += [c[0]]; l2 += [c[1], c[4]]; l3 += [c[2], c[3], c[5], c[6]]
    with torch.inference_mode():
        wav = snac.decode([torch.tensor([l], dtype=torch.long) for l in (l1, l2, l3)])
    return wav.squeeze().numpy()


# pronunciation list for borrowed words (prep/loanwords.tsv): whole-word replacements before synthesis
import re as _re
_LW = {}
try:
    for _l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prep", "loanwords.tsv"), encoding="utf-8"):
        if _l.strip() and not _l.startswith("#") and "\t" in _l:
            _k, _v = _l.rstrip("\n").split("\t", 1); _LW[_k.strip().lower()] = _v.strip()
except FileNotFoundError:
    pass
def apply_loanwords(t):
    # whole words in any script: Latin (case-insensitive) or Kashmiri respellings of borrowed words
    return _re.sub(r"[^\s.,!?؟،۔]+", lambda m: _LW.get(m.group(0).lower(), m.group(0)), t) if _LW else t


for line in open(a.lines, encoding="utf-8"):
    if not line.strip():
        continue
    uid, text = line.rstrip("\n").split("\t", 1)
    text = apply_loanwords(text)
    text_ids = llm.tokenize((f"{a.speaker}: {text}" + (f" <{a.style}>" if a.style else "")).encode("utf-8"), add_bos=False, special=False)
    prompt = [BOS, SOH, AUDIO_TOKEN] + text_ids + [EOH, EOT, SOA, SOS]
    t0 = time.time(); out = []
    for tok in llm.generate(prompt, temp=a.temp, top_p=a.top_p, repeat_penalty=a.rep, reset=True):
        if tok in (EOS_SPEECH, EOT) or len(out) >= a.max_tokens:
            break
        out.append(tok)
    gen = time.time() - t0
    audio = [t for t in out if t >= AUDIO_START]
    try:
        wav = decode(audio)
    except ValueError as e:
        print(f"{uid}: FAILED decode ({e}); {len(out)} tokens, {len(out)-len(audio)} non-audio", flush=True); continue
    sf.write(os.path.join(a.out, f"{uid}.wav"), wav, 24000, "PCM_16")
    dur = len(wav) / 24000
    print(f"{uid}: {dur:.2f}s audio, {len(audio)} audio tokens, generated in {gen:.1f}s (RTF {gen/max(dur,1e-6):.1f}x)", flush=True)
