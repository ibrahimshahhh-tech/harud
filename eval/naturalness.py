"""Automatic naturalness proxy: UTMOS22-strong (torch.hub tarepan/SpeechMOS), 1-5 MOS scale, on 16 kHz mono.
Also measures the SNAC-24kHz codec ceiling: real clips encoded+decoded through SNAC.
usage: python -I eval/naturalness.py name=dir [name=dir ...]   (dirs hold <uid>.wav for testA/testB uids)
"""
import os, sys, statistics as st
import numpy as np, soundfile as sf, librosa, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
systems = dict(a.split("=", 1) for a in sys.argv[1:])
torch.set_num_threads(2)
mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()  # UTMOS22 (VoiceMOS 2022 winner)


def score(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    with torch.inference_mode():
        return float(mos(torch.from_numpy(y)[None], 16000).item())


uids = [l.split("\t")[0] for n in ("testA", "testB") for l in open(f"{ROOT}/eval/{n}.tsv", encoding="utf-8")]
print(f"{'system':<22}{'set':<4}{'n':>3}{'UTMOS mean':>12}{'median':>8}{'min':>6}")
res = {}
for name, d in systems.items():
    for S in "AB":
        v = [score(f"{d}/{u}.wav") for u in uids if u.startswith(S) and os.path.exists(f"{d}/{u}.wav")]
        if v:
            res[(name, S)] = v
            print(f"{name:<22}{S:<4}{len(v):>3}{st.mean(v):>12.2f}{st.median(v):>8.2f}{min(v):>6.2f}")

# codec ceiling: real -> SNAC encode/decode -> UTMOS
if "real" in systems:
    from snac import SNAC
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
    out = f"{ROOT}/out/snac_roundtrip"; os.makedirs(out, exist_ok=True); v = []
    for u in uids:
        if not u.startswith("A"):
            continue
        y, sr = sf.read(f"{systems['real']}/{u}.wav", dtype="float32", always_2d=True); y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=24000)
        with torch.inference_mode():
            z = snac.decode(snac.encode(torch.from_numpy(y)[None, None])).squeeze().numpy()
        sf.write(f"{out}/{u}.wav", z, 24000, "PCM_16"); v.append(score(f"{out}/{u}.wav"))
    print(f"{'real via SNAC codec':<22}{'A':<4}{len(v):>3}{st.mean(v):>12.2f}{st.median(v):>8.2f}{min(v):>6.2f}   (ceiling for any SNAC-based model; clips in out/snac_roundtrip)")
