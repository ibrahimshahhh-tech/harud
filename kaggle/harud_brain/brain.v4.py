# Harud brain: the "thinking" half of the Harud assistant, run as a private Kaggle kernel (CPU, internet on).
#   Qwen3-4B-Instruct-2507 (Apache-2.0, GGUF Q4_K_M) via llama.cpp's llama-server answers in short English;
#   IndicTrans2 dist-200M (AI4Bharat, MIT) translates Kashmiri <-> English when its files are attached as a dataset.
#   A small HTTP API on :8000 is exposed through a cloudflared quick tunnel. The URL and a random key are printed to
#   this kernel's own (private) log as "BRAIN_URL ..." / "BRAIN_KEY ..."; the Mac reads them with `kaggle kernels logs`.
import glob, json, os, re, secrets, subprocess, sys, threading, time, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/60:5.1f} min]", *a, flush=True)
def sh(c): log("$", c); subprocess.run(c, shell=True, check=True)
W = "/kaggle/working/brain"; os.makedirs(W, exist_ok=True)

# ---- llama.cpp server (prebuilt Ubuntu x64 release, no compile) ----
rels = json.load(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"))
rel, asset = next((r, a) for r in rels for a in r["assets"] if re.search(r"bin-ubuntu-x64\.(zip|tar\.gz)$", a["name"]))
log("llama.cpp", rel["tag_name"], asset["name"])
sh(f"cd {W} && curl -sL -o llama.pkg {asset['browser_download_url']} && "
   + ("unzip -qo llama.pkg" if asset["name"].endswith(".zip") else "tar xzf llama.pkg"))
server_bin = sorted(glob.glob(f"{W}/**/llama-server", recursive=True))[0]
os.chmod(server_bin, 0o755)
GG = f"{W}/qwen3-4b-instruct-2507-q4_k_m.gguf"
if not os.path.exists(GG):
    sh(f"curl -sL -o {GG} https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(server_bin) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
llm = subprocess.Popen([server_bin, "-m", GG, "--host", "127.0.0.1", "--port", "8081", "-c", "4096",
                        "-t", str(os.cpu_count() or 4), "--no-webui"], env=env,
                       stdout=open(f"{W}/llama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(300):
    try:
        if json.load(urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=2)).get("status") == "ok": break
    except Exception: pass
    time.sleep(2)
log("llm ready")

# ---- Naar (Harud v9, Q4_K_M) voice: second llama-server + SNAC decoder, only if its dataset is attached ----
NAAR = (glob.glob("/kaggle/input/**/naar.Q4_K_M.gguf", recursive=True) or [None])[0]
VOICE = {}
if NAAR:
    voice = subprocess.Popen([server_bin, "-m", NAAR, "--host", "127.0.0.1", "--port", "8082", "-c", "2560",
                              "-t", str(os.cpu_count() or 4), "--no-webui"], env=env,
                             stdout=open(f"{W}/naar.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:8082/health", timeout=2)).get("status") == "ok": break
        except Exception: pass
        time.sleep(2)
    sh("pip install -q snac 2>&1 | tail -1")
    import torch, io, wave, random
    from snac import SNAC
    VOICE["snac"] = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval(); VOICE["torch"] = torch
    log("Naar voice ready")
else:
    log("Naar not attached: no voice")

BOS, EOT, SOS, EOSP, SOH, EOH, SOA, AUDIO, AUDIO_START = 128000, 128009, 128257, 128258, 128259, 128260, 128261, 156939, 128266
STUDIO = ("Kashmiri (Male)", "Kashmiri (Female)")
def _post(url, body, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"}), timeout=timeout)
def say(text, voice="Kashmiri (Male)", emotion=""):
    if not VOICE: raise RuntimeError("voice not attached")
    studio = voice in STUDIO
    temp, rep, cap = (0.6, 1.1, 2048) if studio else (0.75, 1.3, 1024)
    style = f" <{emotion}>" if emotion in ("happy", "sad", "anger", "fear", "surprise", "disgust") else ""
    ids = json.load(_post("http://127.0.0.1:8082/tokenize", {"content": f"{voice}: {text}{style}", "add_special": False, "parse_special": False}))["tokens"]
    prompt = [BOS, SOH, AUDIO] + ids + [EOH, EOT, SOA, SOS]
    limit = min(cap, 630 + 60 * len(text)); t0 = time.time()
    for attempt in range(2):
        out = []; stopped = False
        resp = _post("http://127.0.0.1:8082/completion", {"prompt": prompt, "n_predict": limit, "temperature": temp, "top_p": 0.9,
                     "top_k": 40, "min_p": 0.05, "repeat_penalty": rep, "repeat_last_n": 64, "seed": random.randint(1, 2**31 - 1),
                     "stream": True, "return_tokens": True, "cache_prompt": False})
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"): continue
            ev = json.loads(line[5:])
            for t in ev.get("tokens", []):
                if t in (EOSP, EOT): stopped = True; break
                out.append(t)
            if stopped or ev.get("stop"): break
        resp.close()
        if stopped: break
    a = [t for t in out if t >= AUDIO_START]
    codes = [t - AUDIO_START - (i % 7) * 4096 for i, t in enumerate(a)]; n = len(codes) // 7; codes = codes[: n * 7]
    if n == 0 or min(codes) < 0 or max(codes) > 4095: raise RuntimeError("no audio produced")
    l1, l2, l3 = [], [], []
    for f in range(n):
        c = codes[7*f:7*f+7]; l1 += [c[0]]; l2 += [c[1], c[4]]; l3 += [c[2], c[3], c[5], c[6]]
    torch = VOICE["torch"]
    with torch.inference_mode():
        wav = VOICE["snac"].decode([torch.tensor([l], dtype=torch.long) for l in (l1, l2, l3)]).squeeze().numpy()
    pcm = (wav.clip(-1, 1) * 32767).astype("int16").tobytes(); buf = io.BytesIO()
    with wave.open(buf, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    took = time.time() - t0; secs = len(wav) / 24000
    return buf.getvalue(), {"seconds": round(secs, 2), "took": round(took, 1), "rtf": round(took / max(secs, 1e-6), 1),
                            "attempts": attempt + 1, "tok_per_s": round(len(out) / max(took, 1e-6), 1), "where": "kaggle"}

# ---- IndicTrans2 (optional: only if attached as a dataset) ----
TR = {}
def load_translators():
    dirs = {json.load(open(c)).get("_name_or_path", c): os.path.dirname(c)
            for c in glob.glob("/kaggle/input/**/config.json", recursive=True) if "indictrans" in open(c).read().lower()}
    pick = lambda k: next((d for d in dirs.values() if k in d.lower()), None)
    en_ind, ind_en = pick("en-indic"), pick("indic-en")
    if not (en_ind and ind_en):
        log("IndicTrans2 not attached: running English-only"); return
    sh("pip install -q sentencepiece 'transformers>=4.40,<4.50' 2>&1 | tail -1")
    sh("pip install -q IndicTransToolkit 2>&1 | tail -1 || true")
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    class _MiniIP:  # fallback when IndicTransToolkit will not build: language tags in, plain text out
        def preprocess_batch(self, sents, src_lang, tgt_lang): return [f"{src_lang} {tgt_lang} {x.strip()}" for x in sents]
        def postprocess_batch(self, sents, lang): return [x.strip() for x in sents]
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except Exception:
        try: from IndicTransToolkit import IndicProcessor
        except Exception: IndicProcessor = None
    torch.set_num_threads(os.cpu_count() or 4)
    for k, d in (("en2ks", en_ind), ("ks2en", ind_en)):
        TR[k] = (AutoTokenizer.from_pretrained(d, trust_remote_code=True),
                 AutoModelForSeq2SeqLM.from_pretrained(d, trust_remote_code=True).eval())
    TR["ip"] = IndicProcessor(inference=True) if IndicProcessor else _MiniIP(); TR["torch"] = torch
    log("IndicProcessor:", "toolkit" if IndicProcessor else "built-in fallback")
    log("IndicTrans2 ready")
try: load_translators()
except Exception as e: log("IndicTrans2 failed:", repr(e)[:300]); TR.clear()

def split(text, kas):
    parts = re.split(r"(?<=[.!?۔؟])\s+", text.strip()) if text.strip() else []
    return [p for p in parts if p.strip()]

def translate(text, direction):
    if direction not in TR: return None
    tok, model = TR[direction]; ip = TR["ip"]
    src, tgt = ("eng_Latn", "kas_Arab") if direction == "en2ks" else ("kas_Arab", "eng_Latn")
    sents = split(text, src == "kas_Arab")
    if not sents: return ""
    batch = ip.preprocess_batch(sents, src_lang=src, tgt_lang=tgt)
    enc = tok(batch, truncation=True, padding="longest", return_tensors="pt")
    with TR["torch"].inference_mode():
        out = model.generate(**enc, num_beams=4, max_length=256, use_cache=True)
    dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return " ".join(ip.postprocess_batch(dec, lang=tgt))

SYSTEM = ("You are Harud, a friendly and knowledgeable assistant. Always write your reply in plain English only, "
          "never in Hindi, Urdu or any other language, whatever language the question seems to be in. "
          "Answer in at most three short, complete sentences. No lists, no markdown, no emojis. "
          "If you are not sure of a fact, say so.")

def chat(messages, lang):
    t = time.time(); hist = []
    for m in messages[-8:]:
        c = (m.get("content") or "")[:1200]
        if m.get("role") == "user" and lang == "ks":
            c = translate(c, "ks2en") or c
        role = "assistant" if m.get("role") == "assistant" else "user"
        hist.append({"role": role, "content": m.get("english") or c})
    asked = hist[-1]["content"] if hist else ""
    body = {"messages": [{"role": "system", "content": SYSTEM}] + hist, "temperature": 0.4, "top_p": 0.8,
            "max_tokens": 160, "stream": False}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300))
    en = re.sub(r"[*#_`]+", "", r["choices"][0]["message"]["content"]).strip()
    t_llm = time.time() - t
    ks = translate(en, "en2ks")
    return {"english": en, "kashmiri": ks, "understood": asked, "translated": ks is not None,
            "seconds": {"llm": round(t_llm, 1), "total": round(time.time() - t, 1)}}

KEY = secrets.token_urlsafe(24)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _j(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.headers.get("X-Key") != KEY: return self._j(401, {"error": "bad key"})
        self._j(200, {"ok": True, "translator": bool(TR), "voice": bool(VOICE), "model": "Qwen3-4B-Instruct-2507 Q4_K_M", "up_min": round((time.time()-T0)/60, 1)})
    def do_POST(self):
        if self.headers.get("X-Key") != KEY: return self._j(401, {"error": "bad key"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
            if self.path.startswith("/chat"): return self._j(200, chat(body.get("messages", []), body.get("lang", "en")))
            if self.path.startswith("/translate"): return self._j(200, {"text": translate(body.get("text", ""), body.get("direction", "en2ks"))})
            if self.path.startswith("/say"):
                wav, info = say((body.get("text") or "")[:400], body.get("voice") or "Kashmiri (Male)", body.get("emotion") or "")
                self.send_response(200); self.send_header("Content-Type", "audio/wav"); self.send_header("Content-Length", str(len(wav)))
                self.send_header("X-Harud-Info", json.dumps(info)); self.end_headers(); self.wfile.write(wav); return
            return self._j(404, {"error": "no such endpoint"})
        except Exception as e:
            log("error", repr(e)[:300]); return self._j(500, {"error": str(e)[:300]})
threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever, daemon=True).start()

# ---- quick tunnel ----
sh(f"curl -sL -o {W}/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x {W}/cloudflared")
tun = subprocess.Popen([f"{W}/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
url = None
for line in tun.stdout:
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if m: url = m.group(0); break
log("BRAIN_URL", url); log("BRAIN_KEY", KEY)
threading.Thread(target=lambda: [None for _ in tun.stdout], daemon=True).start()  # keep draining

# voice smoke test: how fast Naar speaks on this machine
if VOICE:
    try:
        _, i = say("اَز چھُ موسم واریاہ جان۔"); log("voice smoke", json.dumps(i))
    except Exception as e: log("voice smoke failed", repr(e)[:300])
# smoke test through the local API
try:
    r = chat([{"role": "user", "content": "What is the capital of Kashmir in summer?"}], "en"); log("smoke", json.dumps(r, ensure_ascii=False)[:400])
except Exception as e: log("smoke failed", repr(e)[:300])

# serve until Kaggle's session limit (CPU: 12 h); stop early by leaving a STOP file is not possible remotely, so cap at 11.5 h
while time.time() - T0 < 11.5 * 3600 and llm.poll() is None and tun.poll() is None:
    time.sleep(60)
log("brain stopping", "llm" if llm.poll() is not None else "tunnel" if tun.poll() is not None else "time limit")
