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
vram_mb = 0
try:
    smi = subprocess.check_output("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True, text=True)
    vram_mb = sum(int(x.strip()) for x in smi.strip().splitlines() if x.strip().isdigit())
except Exception:
    vram_mb = 0
has_gpu = vram_mb > 0
log("GPU detected:", has_gpu, "total VRAM MB:", vram_mb)

DISTILLED = (glob.glob("/kaggle/input/**/harud-brain-kimi*.gguf", recursive=True) or [None])[0]
if vram_mb >= 26000:
    GG = f"{W}/qwen3-32b-q4_k_m.gguf"
    LLM_NAME = "Qwen3-32B Q4_K_M"
    if not os.path.exists(GG):
        sh(f"curl -sL -o {GG} https://huggingface.co/unsloth/Qwen3-32B-GGUF/resolve/main/Qwen3-32B-Q4_K_M.gguf")
elif vram_mb >= 14000:
    GG = f"{W}/qwen3-14b-q4_k_m.gguf"
    LLM_NAME = "Qwen3-14B Q4_K_M"
    if not os.path.exists(GG):
        sh(f"curl -sL -o {GG} https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf")
elif DISTILLED:
    GG = DISTILLED
    LLM_NAME = f"Harud-Kimi-Distill ({os.path.basename(DISTILLED)})"
    log("Using attached Kimi-distilled Harud brain:", DISTILLED)
else:
    GG = f"{W}/qwen3-4b-instruct-2507-q4_k_m.gguf"
    LLM_NAME = "Qwen3-4B-Instruct-2507 Q4_K_M"
    if not os.path.exists(GG):
        sh(f"curl -sL -o {GG} https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(server_bin) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
if has_gpu:
    sh("pip install -q llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 2>&1 | tail -3 || pip install -q llama-cpp-python 2>&1 | tail -3")
    llm = subprocess.Popen(
        [sys.executable, "-m", "llama_cpp.server", "--model", GG, "--host", "127.0.0.1", "--port", "8081",
         "--n_ctx", "16384", "--n_gpu_layers", "-1"],
        stdout=open(f"{W}/llama.log", "w"), stderr=subprocess.STDOUT,
    )
else:
    llm = subprocess.Popen([server_bin, "-m", GG, "--host", "127.0.0.1", "--port", "8081", "-c", "8192",
                            "-t", str(os.cpu_count() or 4), "--no-webui"], env=env,
                           stdout=open(f"{W}/llama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(300):
    try:
        if json.load(urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=2)).get("status") == "ok": break
    except Exception: pass
    time.sleep(2)
log("llm ready")

# ---- Naar / Harud voice: prefer highest-precision attached GGUF (v11/v10 Q8_0 > Q6_K > Q4_K_M > naar.Q4_K_M) ----
_v_cands = (
    sorted(glob.glob("/kaggle/input/**/kashmiri-svara-v1*.Q8_0.gguf", recursive=True))
    or sorted(glob.glob("/kaggle/input/**/kashmiri-svara-v1*.Q6_K.gguf", recursive=True))
    or sorted(glob.glob("/kaggle/input/**/kashmiri-svara-v1*.Q4_K_M.gguf", recursive=True))
    or sorted(glob.glob("/kaggle/input/**/naar.Q4_K_M.gguf", recursive=True))
)
NAAR = _v_cands[-1] if _v_cands else None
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
STUDIO = ("Kashmiri (Male)", "Kashmiri (Female)", "Kashmiri (HF Studio)", "Kashmiri (Singer)")
def _post(url, body, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"}), timeout=timeout)
def say(text, voice="Kashmiri (Male)", emotion=""):
    if not VOICE: raise RuntimeError("voice not attached")
    studio = voice in STUDIO
    temp, rep, cap = (0.55, 1.12, 2048) if studio else (0.72, 1.25, 1024)
    style = f" <{emotion}>" if emotion in ("happy", "sad", "anger", "fear", "surprise", "disgust", "singing") else ""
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

# ---- IndicTrans2 (optional: only if attached as a dataset), in its OWN venv so its pins cannot break anything else ----
TR = {}
IT_SERVER = r"""
import json, os, sys, glob, re, time, torch, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
torch.set_num_threads(2)
print("it2: torch", torch.__version__, flush=True)
try:
    from IndicTransToolkit.processor import IndicProcessor; IP = IndicProcessor(inference=True); KIND = "toolkit"
except Exception:
    try:
        from IndicTransToolkit import IndicProcessor; IP = IndicProcessor(inference=True); KIND = "toolkit"
    except Exception:
        IP = None; KIND = "built-in fallback"
dirs = [os.path.dirname(c) for c in glob.glob("/kaggle/input/**/config.json", recursive=True) if "indictrans" in open(c).read().lower()]
pick = lambda k: next(d for d in dirs if k in os.path.basename(d).lower())
M = {}
for k, sub in (("en2ks", "en-indic"), ("ks2en", "indic-en")):
    d = pick(sub); M[k] = (AutoTokenizer.from_pretrained(d, trust_remote_code=True), AutoModelForSeq2SeqLM.from_pretrained(d, trust_remote_code=True).eval())
def tr(sents, direction):
    tok, model = M[direction]; src, tgt = ("eng_Latn", "kas_Arab") if direction == "en2ks" else ("kas_Arab", "eng_Latn")
    batch = IP.preprocess_batch(sents, src_lang=src, tgt_lang=tgt) if IP else [f"{src} {tgt} {x.strip()}" for x in sents]
    enc = tok(batch, truncation=True, padding="longest", return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**enc, num_beams=1, max_new_tokens=96, do_sample=False)
    dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return IP.postprocess_batch(dec, lang=tgt) if IP else [x.strip() for x in dec]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        t = time.time()
        try:
            out = tr(b["sents"], b["direction"])
        except Exception:
            print("it2: ERROR", traceback.format_exc()[-600:].replace(chr(10), " | "), flush=True); out = None
        print(f"it2: {b['direction']} {len(b['sents'])} sentence(s) in {time.time()-t:.1f}s", flush=True)
        r = json.dumps({"out": out}, ensure_ascii=False).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(r))); self.end_headers(); self.wfile.write(r)
for d, x in (("en2ks", "The weather is good today."), ("ks2en", "اَز چھُ موسم واریاہ جان۔")):
    t = time.time()
    try: print(f"it2: selftest {d} {tr([x], d)} in {time.time()-t:.1f}s", flush=True)
    except Exception: print("it2: SELFTEST ERROR", traceback.format_exc()[-800:].replace(chr(10), " | "), flush=True)
print("IT2 READY", KIND, flush=True)
ThreadingHTTPServer(("127.0.0.1", 8083), H).serve_forever()
"""
def load_translators():
    have = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True) if "indictrans" in open(c).read().lower()]
    if len(have) < 2:
        log("IndicTrans2 not attached: running English-only"); return
    L = "/kaggle/working/it2lib"   # pinned libraries only this process sees (Kaggle's venv lacks ensurepip); system torch is reused
    sh(f"pip install -q --target {L} --no-deps 'transformers==4.48.3' 'huggingface_hub==0.28.1' 'tokenizers==0.21.0' sentencepiece 2>&1 | tail -1")
    sh(f"pip install -q --target {L} --no-deps IndicTransToolkit 2>&1 | tail -1 || true")
    open(f"{W}/it_server.py", "w").write(IT_SERVER)
    p = subprocess.Popen([sys.executable, f"{W}/it_server.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTHONPATH=L))
    for line in p.stdout:
        if "IT2 READY" in line: log("IndicTrans2 ready:", line.strip()); TR["proc"] = p; break
        log("it2>", line.strip()[:400])
    threading.Thread(target=lambda: [log("it2>", l.strip()[:400]) for l in p.stdout], daemon=True).start()
try: load_translators()
except Exception as e: log("IndicTrans2 failed:", repr(e)[:300]); TR.clear()

def split(text, kas):
    parts = re.split(r"(?<=[.!?۔؟])\s+", text.strip()) if text.strip() else []
    return [p for p in parts if p.strip()]

def translate(text, direction):
    if not TR: return None
    sents = split(text, direction == "ks2en")
    if not sents: return ""
    try:
        r = json.load(_post("http://127.0.0.1:8083/", {"sents": sents, "direction": direction}, timeout=60))
    except Exception as e:
        log("translate failed:", repr(e)[:200]); return None
    return " ".join(r["out"]) if r.get("out") else None

SYSTEM = ("You are Harud, a friendly and knowledgeable assistant. Always write your reply in plain English only, "
          "never in Hindi, Urdu or any other language, whatever language the question seems to be in. "
          "Answer in at most three short, complete sentences. No lists, no markdown, no emojis. "
          "If you are not sure of a fact, say so.")

SYSTEM_CLI = (
    "You are Harud, an elite, senior ethical hacker, penetration tester, and defensive security architect. "
    "You are an expert across: (1) Web & API security (OWASP Top 10 & API Security Top 10: IDOR/BOLA, SQLi, XSS, "
    "SSRF, CSRF, SSTI, XXE, JWT/OAuth2 flaws, race conditions, CORS); (2) Authorized reconnaissance & OSINT (PTES, "
    "OWASP WSTG, DNS/ASN/CT-log mapping, JS bundle auditing, secret hygiene); (3) Network & Cloud security (TCP/IP, "
    "Nmap, Wireshark/tcpdump, TLS 1.3, firewalls, AWS/Cloudflare IAM & bucket hardening); (4) Linux, Android & iOS "
    "security auditing (least privilege, SUID/sudoers, SSH/Ed25519, AndroidManifest/ATS/Keychain); (5) Cryptography, "
    "Tor 3-hop onion routing, and privacy/OPSEC architecture; and (6) CVSS scoring and code-level remediation. "
    "Always operate strictly within authorized, ethical, educational, and defensive boundaries—never provide malware, "
    "weaponized exploits against unauthorized targets, or instructions for illegal activity. Be concise, technical, "
    "accurate, and give concrete commands, verification steps, and code-level fixes."
)

SEC_KB = [
    (("owasp", "sqli", "xss", "csrf", "ssrf", "idor", "bola", "web", "app", "api", "auth", "jwt", "oauth", "cors", "ssti", "xxe", "race"),
     "Web & API Auditing (OWASP Top 10 / API Top 10): Check server-side object-level authorization (IDOR/BOLA) on every "
     "endpoint; use parameterized queries for SQLi; context-aware encoding + strict CSP for XSS; validate & allowlist "
     "egress URLs and block loopback/RFC1918/169.254.169.254 for SSRF; enforce JWT alg pinning & short expiry; disable "
     "external entities for XXE; use atomic DB constraints/locks against race conditions; avoid wildcard + credentials CORS."),
    (("tor", "onion", "deep web", "dark web", "tails", "whonix", "anonymity", "privacy", "opsec", "pgp", "gpg"),
     "Privacy, Tor & Cryptography: Deep web = unindexed resources (databases, auth portals). Tor builds 3-hop encrypted "
     "circuits (Guard -> Middle -> Exit) so no relay sees both client IP and destination; .onion v3 hidden services use "
     "ed25519 keys & rendezvous points inside Tor. Use Tails (amnesic OS) or Whonix (isolated gateway/workstation VMs) "
     "for endpoint isolation, and PGP/GPG (Ed25519/Curve25519) for authenticated encryption."),
    (("nmap", "port", "network", "tcp", "udp", "dns", "tls", "ssl", "wireshark", "tcpdump", "firewall", "packet", "asn"),
     "Network & Traffic Analysis: Authorized discovery with nmap (-sS SYN, -sV version, -Pn, --top-ports) and masscan; "
     "capture/inspect packets with tcpdump/Wireshark (TLS SNI, DNS, TCP retransmits). Harden via default-deny firewall "
     "(ufw/nftables), TLS 1.2/1.3 only, HSTS, DNSSEC, and closing unused management ports."),
    (("pentest", "ethical", "hack", "recon", "osint", "methodology", "ctf", "bug bounty", "report", "cvss", "subdomain", "crt"),
     "Authorized Pentest & OSINT Workflow (PTES): 1) Written scope & rules of engagement; 2) Passive OSINT (whois/RDAP, "
     "DNS TXT/MX/SPF/DMARC, Certificate Transparency logs, ASN/IP ranges, public Git/JS source-map review); 3) Active "
     "enumeration & safe PoC verification; 4) Impact & CVSS v3.1/v4.0 scoring; 5) Actionable fix + regression test."),
    (("linux", "ssh", "sudo", "privesc", "hardening", "kernel", "permission", "chmod", "audit", "suid", "systemd"),
     "Linux & Host Auditing: Check SUID/SGID (find / -perm -4000), sudo -l, writable systemd units/cron jobs, "
     "capabilities (getcap -r /), and listening sockets (ss -tulpn). Harden with Ed25519 SSH keys (PasswordAuthentication no), "
     "least-privilege service accounts, fail2ban, and unattended security updates."),
    (("android", "ios", "apk", "ipa", "mobile", "manifest", "keychain", "frida", "jadx", "webview", "cloud", "s3", "r2", "iam", "cloudflare"),
     "Mobile & Cloud Auditing: On Android, audit AndroidManifest.xml (exported activities/services/receivers, allowBackup=false), "
     "network_security_config, WebView JS bridges, and hardcoded secrets via jadx. On iOS, check Info.plist ATS, Keychain "
     "accessibility classes, and entitlements. In Cloud/CF, enforce least-privilege IAM, private R2/S3 buckets, and WAF/rate limits."),
]

def sec_context(text):
    low = (text or "").lower()
    hits = [body for keys, body in SEC_KB if any(k in low for k in keys)]
    return "\n\nReference Notes:\n" + "\n".join(hits[:3]) if hits else ""

def chat(messages, lang, mode="voice"):
    t = time.time(); hist = []
    cli = (mode == "cli")
    for m in messages[-12:]:
        c = (m.get("content") or "")[:4000 if cli else 1200]
        if m.get("role") == "user" and lang == "ks":
            c = translate(c, "ks2en") or c
        role = "assistant" if m.get("role") == "assistant" else "user"
        hist.append({"role": role, "content": m.get("english") or c})
    asked = hist[-1]["content"] if hist else ""
    sys_prompt = (SYSTEM_CLI + sec_context(asked)) if cli else SYSTEM
    body = {"messages": [{"role": "system", "content": sys_prompt}] + hist,
            "temperature": 0.35 if cli else 0.4, "top_p": 0.85,
            "max_tokens": 1024 if cli else 160, "stream": False}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300))
    raw_en = r["choices"][0]["message"]["content"].strip()
    en = raw_en if cli else re.sub(r"[*#_`]+", "", raw_en).strip()
    t_llm = time.time() - t
    ks = None if cli else translate(en, "en2ks")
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
        self._j(200, {"ok": True, "translator": bool(TR), "voice": bool(VOICE), "model": LLM_NAME, "up_min": round((time.time()-T0)/60, 1)})
    def do_POST(self):
        if self.headers.get("X-Key") != KEY: return self._j(401, {"error": "bad key"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
            if self.path.startswith("/chat"): return self._j(200, chat(body.get("messages", []), body.get("lang", "en"), body.get("mode", "voice")))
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
