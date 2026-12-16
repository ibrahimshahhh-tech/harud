"""Harud engine: keeps one GGUF model + SNAC decoder loaded and turns Kashmiri text into 24 kHz WAV bytes.
Same prompt format and sampling as yemberzal_say.py, plus the loanword list and a runaway retry."""
import io, os, random, re, sys, threading, time
import numpy as np, soundfile as sf, torch
from llama_cpp import Llama
from snac import SNAC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = "/Volumes/T7/kashmiri-tts-data/models"
NAMES = {}  # naar -> v9 etc., from models.tsv
for _l in open(os.path.join(ROOT, "models.tsv"), encoding="utf-8"):
    if _l.strip() and not _l.startswith("#"):
        _n, _v = _l.split("\t")[:2]; NAMES[_n] = _v
VERSION_NAME = {v: n for n, v in NAMES.items()}


LOCAL = os.path.join(ROOT, "models")  # internal-disk copies load faster than the T7


def gguf_path(model):
    """name or version -> smallest GGUF (Q4 before Q6 before Q8: Metal wires the whole file into the 8 GB)."""
    v = NAMES.get(model, model)
    for q in ("Q4_K_M", "Q6_K", "Q8_0"):
        f = f"{LOCAL}/kashmiri-svara-{v}.{q}.gguf"
        if os.path.exists(f):
            return f
        f = f"{MODELS}/svara_{v}/kashmiri-svara-{v}.{q}.gguf"
        if os.path.exists(f):
            return f
    return None


BOS, EOT, SOS, EOSP, SOH, EOH, SOA, AUDIO, AUDIO_START = 128000, 128009, 128257, 128258, 128259, 128260, 128261, 156939, 128266
STUDIO = ("Kashmiri (Male)", "Kashmiri (Female)")
EMOTIONS = ("happy", "sad", "anger", "fear", "surprise", "disgust")

_LW = {}
_lw = os.path.join(ROOT, "prep", "loanwords.tsv")
if os.path.exists(_lw):
    for l in open(_lw, encoding="utf-8"):
        if l.strip() and not l.startswith("#") and "\t" in l:
            k, v = l.rstrip("\n").split("\t", 1); _LW[k.strip().lower()] = v.strip()


def apply_loanwords(t):
    return re.sub(r"[^\s.,!?؟،۔]+", lambda m: _LW.get(m.group(0).lower(), m.group(0)), t) if _LW else t


def _free_gb():
    """Free + inactive + purgeable pages from vm_stat, in GB (what macOS can hand out without swapping)."""
    try:
        import subprocess
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+)", out).group(1))
        n = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in ("Pages free", "Pages inactive", "Pages purgeable"))
        return n * page / 2**30
    except Exception:
        return None


LOAD_MIN_FREE = 45    # % free (memory_pressure) needed before loading: measured 42% -> 19% for the 2.1 GB Q4 on 15 Nov
ABORT_MIN_FREE = 12   # % free during speech below which we stop and release the model at once
IDLE_UNLOAD_S = 120   # release the wired Metal memory after this long without a request


def free_pct():
    try:
        import subprocess
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=5).stdout
        return int(re.search(r"free percentage:\s*(\d+)", out).group(1))
    except Exception:
        return None


class Engine:
    def __init__(self, model="naar"):
        self.lock = threading.Lock()
        self.model_name = None; self.llm = None; self.default = model; self.last_used = time.time()
        self.snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
        threading.Thread(target=self._idle_watch, daemon=True).start()   # the model itself loads on the first request

    def _idle_watch(self):
        while True:
            time.sleep(15)
            if self.llm is not None and time.time() - self.last_used > IDLE_UNLOAD_S and self.lock.acquire(blocking=False):
                try:
                    self.unload()
                finally:
                    self.lock.release()

    def unload(self):
        import gc
        if self.llm is not None:
            self.llm.close() if hasattr(self.llm, "close") else None
            self.llm = None; self.model_name = None; gc.collect()
            print("Naar released its memory (idle)", flush=True)

    def load(self, model):
        if model == self.model_name and self.llm is not None:
            return
        path = gguf_path(model)
        if not path:
            raise FileNotFoundError(f"model {model} not found (is the T7 drive connected?)")
        self.unload()
        fp = free_pct()
        if fp is not None and fp < LOAD_MIN_FREE:
            raise MemoryError(f"Only {fp}% of this Mac's memory is free and Naar needs {LOAD_MIN_FREE}% to start safely. "
                              "Close a few Chrome tabs or apps, then try again.")
        self.llm = Llama(model_path=path, n_ctx=2304, n_batch=256, n_gpu_layers=-1, use_mmap=True, flash_attn=True,
                         logits_all=False, verbose=False, seed=1234)
        self.model_name = model

    def _decode(self, audio_ids):
        codes = [t - AUDIO_START - (i % 7) * 4096 for i, t in enumerate(audio_ids)]
        n = len(codes) // 7; codes = codes[: n * 7]
        if n == 0 or min(codes) < 0 or max(codes) > 4095:
            return None
        l1, l2, l3 = [], [], []
        for f in range(n):
            c = codes[7 * f: 7 * f + 7]; l1 += [c[0]]; l2 += [c[1], c[4]]; l3 += [c[2], c[3], c[5], c[6]]
        with torch.inference_mode():
            return self.snac.decode([torch.tensor([l], dtype=torch.long) for l in (l1, l2, l3)]).squeeze().numpy()

    def say(self, text, voice="Kashmiri (Male)", emotion="", model="naar"):
        """Returns (wav_bytes, info). Studio voices: temp 0.6 / rep 1.1; extra voices need 0.75 / 1.3 to stop cleanly."""
        text = apply_loanwords(text.strip())
        if not text:
            raise ValueError("empty text")
        studio = voice in STUDIO
        temp, rep, cap = (0.6, 1.1, 2048) if studio else (0.75, 1.3, 1024)
        style = f" <{emotion}>" if emotion in EMOTIONS else ""
        with self.lock:
            self.last_used = time.time()
            self.load(model)
            prompt = [BOS, SOH, AUDIO] + self.llm.tokenize(f"{voice}: {text}{style}".encode("utf-8"), add_bos=False, special=False) \
                     + [EOH, EOT, SOA, SOS]
            limit = min(cap, 90 * 7 + 60 * len(text))  # ~ generous upper bound for this text's length
            for attempt in range(2):
                self.llm.set_seed(random.randint(1, 2**31 - 1))
                t0 = time.time(); out = []
                for tok in self.llm.generate(prompt, temp=temp, top_p=0.9, repeat_penalty=rep, reset=True):
                    if tok in (EOSP, EOT) or len(out) >= limit:
                        break
                    out.append(tok)
                    if len(out) % 140 == 0:   # every ~1.7 s of audio: stop at once if the Mac is running out of memory
                        fp = free_pct()
                        if fp is not None and fp < ABORT_MIN_FREE:
                            self.unload()
                            raise MemoryError(f"Stopped to protect the Mac: memory fell to {fp}% free.")
                gen = time.time() - t0
                wav = self._decode([t for t in out if t >= AUDIO_START])
                if wav is not None and len(out) < limit:
                    break  # stopped on its own: good take
            if wav is None:
                raise RuntimeError("the model produced no audio for this text")
            self.last_used = time.time()
        buf = io.BytesIO(); sf.write(buf, wav, 24000, format="WAV", subtype="PCM_16")
        dur = len(wav) / 24000
        return buf.getvalue(), {"seconds": round(dur, 2), "took": round(gen, 1), "rtf": round(gen / max(dur, 1e-6), 1),
                                "attempts": attempt + 1, "text": text, "voice": voice, "emotion": emotion, "model": model}
