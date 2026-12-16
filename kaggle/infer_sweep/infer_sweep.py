# Sampling sweep + ASR rerank for the Kashmiri svara LoRA (one Kaggle T4 session).
# Phase 1 (GPU, transformers+peft): for each test sentence and temperature, 4 candidates in one batched generate.
# Phase 2 (fresh process, NeMo Yemberzal ASR on GPU): transcribe every candidate.
# Phase 3: CER of candidate 0 (= plain sampling) and of the best-of-4 (lowest CER) per temperature.
# Output: /kaggle/working/cands/<temp>/<uid>_<k>.wav, hyp_all.tsv, SWEEP.txt, best/<temp>/<uid>.wav
import glob, os, subprocess, sys, time, unicodedata, re
T0 = time.time()
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
OUT = "/kaggle/working"
TEMPS = [float(t) for t in os.environ.get("TEMPS", "0.4,0.6,0.75").split(",")]
N = int(os.environ.get("NCAND", "4"))


def sh(c):
    print("$", c, flush=True); subprocess.run(c, shell=True, check=True)


def log(m):
    print(f"[{(time.time()-T0)/60:6.1f} min] {m}", flush=True)


tests = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/test*.tsv", recursive=True)}
sents = []
for name in ("testA.tsv", "testB.tsv"):
    for line in open(tests[name], encoding="utf-8"):
        uid, _, cat, text = line.rstrip("\n").split("\t", 3); sents.append((uid, cat, text))

if not os.path.exists(f"{OUT}/GEN_DONE"):
    sh("pip install -q snac peft 'transformers>=4.46' accelerate 2>&1 | tail -2; pip uninstall -y -q torchao")
    import torch, soundfile as sf
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from snac import SNAC
    BOS, EOT, SOS, EOSP, SOH, EOH, SOA, AUDIO, PAD, AUDIO_START = 128000, 128009, 128257, 128258, 128259, 128260, 128261, 156939, 128263, 128266
    lora = os.path.dirname(sorted(glob.glob("/kaggle/input/**/lora_last/adapter_model.safetensors", recursive=True))[-1])
    tok = AutoTokenizer.from_pretrained("kenpath/svara-tts-v1")
    model = AutoModelForCausalLM.from_pretrained("kenpath/svara-tts-v1", dtype=torch.float16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, lora).merge_and_unload().eval()
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to("cuda")
    log(f"model + {lora} ready")

    def decode(gen):
        gen = [t for t in gen if t >= AUDIO_START]; gen = gen[: len(gen) // 7 * 7]
        c = [t - AUDIO_START - (i % 7) * 4096 for i, t in enumerate(gen)]
        if not c or min(c) < 0 or max(c) > 4095:
            return None
        l1, l2, l3 = [], [], []
        for f in range(len(c) // 7):
            q = c[7 * f: 7 * f + 7]; l1 += [q[0]]; l2 += [q[1], q[4]]; l3 += [q[2], q[3], q[5], q[6]]
        with torch.inference_mode():
            return snac.decode([torch.tensor([l], device="cuda") for l in (l1, l2, l3)]).squeeze().float().cpu().numpy()

    # optional voice-gallery mode: every extra speaker tag found in iv2_speakers.json says A00 at two settings
    import json as _json
    vj = glob.glob("/kaggle/input/**/iv2_speakers.json", recursive=True)
    if os.environ.get("VOICES", "1") == "1" and vj:
        tags = [sp["tag"] for sp in _json.load(open(vj[0]))["speakers"]]
        text0 = sents[0][2]; rep = {}
        for vt, vrep in ((0.75, 1.3), (0.5, 1.2)):
            d = f"{OUT}/voices/t{vt}"; os.makedirs(d, exist_ok=True)
            for tag in tags:
                ids = [BOS, SOH, AUDIO] + tok(f"{tag}: {text0}", add_special_tokens=False).input_ids + [EOH, EOT, SOA, SOS]
                x = torch.tensor([ids], device="cuda")
                with torch.inference_mode():
                    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=1024, do_sample=True,
                                         temperature=vt, top_p=0.9, repetition_penalty=vrep, eos_token_id=[EOSP, EOT], pad_token_id=PAD)
                w = decode(out[0, x.shape[1]:].tolist()); n = out.shape[1] - x.shape[1]
                if w is not None and len(w) > 2400:
                    sf.write(f"{d}/{tag.replace(' ', '_').replace('(', '').replace(')', '')}.wav", w, 24000, "PCM_16")
                rep.setdefault(vt, []).append((tag, n, round(len(w) / 24000, 2) if w is not None else 0.0))
            ok = sum(1 for _, n, _ in rep[vt] if n < 1024)
            log(f"voices temp {vt} rep {vrep}: {ok}/{len(tags)} stopped before the token cap")
        _json.dump(rep, open(f"{OUT}/voices/report.json", "w"), indent=1)
    for temp in TEMPS:
        d = f"{OUT}/cands/{temp}"; os.makedirs(d, exist_ok=True)
        for uid, cat, text in sents:
            ids = [BOS, SOH, AUDIO] + tok(f"Kashmiri (Male): {text}", add_special_tokens=False).input_ids + [EOH, EOT, SOA, SOS]
            x = torch.tensor([ids], device="cuda")
            with torch.inference_mode():
                out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=2048, do_sample=True,
                                     temperature=temp, top_p=0.9, repetition_penalty=1.1, num_return_sequences=N,
                                     eos_token_id=[EOSP, EOT], pad_token_id=PAD)
            for k in range(N):
                w = decode(out[k, x.shape[1]:].tolist())
                if w is not None and len(w) > 2400:
                    sf.write(f"{d}/{uid}_{k}.wav", w, 24000, "PCM_16")
        log(f"temp {temp}: generated")
    open(f"{OUT}/GEN_DONE", "w").write("ok")
    # phase 2 in a fresh interpreter: NeMo pins packages that clash with transformers 5
    sh("pip install -q 'nemo_toolkit[asr]==2.7.3' resemblyzer 'setuptools<81' 2>&1 | tail -2; pip install -q 'protobuf>=6.33.5' 2>&1 | tail -1")
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)])

# ---- phase 2: ASR ----
import librosa, soundfile as sf, torch, numpy as np
from huggingface_hub import hf_hub_download
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
asr = EncDecHybridRNNTCTCBPEModel.restore_from(hf_hub_download("yashwardhan20417/Yemberzal", "best_epoch28.nemo"), map_location="cuda")
asr.change_decoding_strategy(decoder_type="rnnt"); asr.eval()
wavs = sorted(glob.glob(f"{OUT}/cands/*/*.wav")); os.makedirs("/tmp/16k", exist_ok=True); p16 = []
for i, f in enumerate(wavs):
    y, _ = librosa.load(f, sr=16000); p = f"/tmp/16k/{i}.wav"; sf.write(p, y, 16000); p16.append(p)
with torch.inference_mode():
    hyps = asr.transcribe(p16, batch_size=16, verbose=False)
hyps = hyps[0] if isinstance(hyps, tuple) else hyps
hyps = [getattr(h, "text", h) for h in hyps]
log(f"ASR {len(wavs)} candidates")

# ---- voice similarity of every candidate to the real RASA speaker (Resemblyzer), for a second picker ----
sim = {}
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    enc = VoiceEncoder("cuda", verbose=False)
    real = sorted(glob.glob("/kaggle/input/**/real/A*.wav", recursive=True))[:20]
    if real:
        ref = np.mean([enc.embed_utterance(preprocess_wav(p)) for p in real], axis=0); ref /= np.linalg.norm(ref)
        for f in wavs:
            sim[f] = float(enc.embed_utterance(preprocess_wav(f)) @ ref)
        log(f"speaker similarity computed for {len(sim)} candidates (ref = {len(real)} real clips)")
    else:
        log("no real/ clips attached; similarity picker skipped")
except Exception as e:
    log(f"similarity picker skipped: {type(e).__name__}: {e}")

# ---- phase 3: score (same cleaning as eval/score.py minus normalize(): skeleton CER) ----
PUN = re.compile(r"[.,?!:;\-۔،؟]")
def skel(t): return "".join(ch for ch in " ".join(PUN.sub(" ", t).split()) if unicodedata.category(ch) != "Mn")
def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
ref = {u: skel(t) for u, _, t in sents}
res = {}
with open(f"{OUT}/hyp_all.tsv", "w", encoding="utf-8") as fh:
    for f, h in zip(wavs, hyps):
        temp = f.split("/")[-2]; uid, k = os.path.basename(f)[:-4].rsplit("_", 1)
        e = ed(ref[uid], skel(h)); res.setdefault(temp, {}).setdefault(uid, {})[int(k)] = (e, f)
        fh.write(f"{temp}\t{uid}\t{k}\t{e/len(ref[uid]):.3f}\t{h}\n")
lines = []
for temp in sorted(res):
    for set_ in "AB":
        us = [u for u in ref if u.startswith(set_)]; n = sum(len(ref[u]) for u in us)
        first = sum(res[temp].get(u, {}).get(0, (len(ref[u]), None))[0] for u in us)
        best = sum(min([c[0] for c in res[temp].get(u, {}).values()] or [len(ref[u])]) for u in us)
        lines.append(f"temp {temp} set {set_}: skCER single {100*first/n:.1f}%  best-of-{N} {100*best/n:.1f}%")
    os.makedirs(f"{OUT}/best/{temp}", exist_ok=True); os.makedirs(f"{OUT}/best_voice/{temp}", exist_ok=True)
    for u, c in res[temp].items():
        sh(f"cp {min(c.values())[1]} {OUT}/best/{temp}/{u}.wav")  # clearest of N
        if sim:  # most natural-sounding proxy: closest to the real speaker's voice among candidates within 1.5x the best CER
            durs = {v[1]: sf.info(v[1]).duration for v in c.values()}; med = sorted(durs.values())[len(durs) // 2]
            ok = [v for v in c.values() if v[0] <= 1.5 * min(c.values())[0] + 2 and durs[v[1]] <= 1.6 * med]  # near-clearest, not a runaway
            bv = max(ok or list(c.values()), key=lambda v: sim.get(v[1], -1))
            sh(f"cp {bv[1]} {OUT}/best_voice/{temp}/{u}.wav")
open(f"{OUT}/SWEEP.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
sh(f"rm -rf {OUT}/cands/*/[AB]*_[123].wav; du -sh {OUT}")  # keep candidate 0 + best only (output size)
log("done")
