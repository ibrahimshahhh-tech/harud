"""Harud local server: serves the site and the live API on http://localhost:8642
  POST /api/kashlish {"text"}                    -> {"kashmiri", "words":[{in,out,from}]}
  POST /api/say {"text","voice","emotion","model"} -> audio/wav (X-Harud-Info header carries timing JSON)
  GET  /api/voices                               -> {"voices":[{tag,label,group,meta}], "emotions":[...]}
run: ~/kashmiri-tts/.venv/bin/python -I ~/kashmiri-tts/site/server.py
"""
import json, os, sys, traceback, urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "prep"))
from harud_engine import Engine, STUDIO, EMOTIONS
from kashlish import to_kashmiri
import brain_link, threading

PORT = int(os.environ.get("PORT", "8642"))
PUBLIC = os.path.join(HERE, "public")
VOICES = [{"tag": "Kashmiri (Male)", "label": "Studio male", "group": "studio", "meta": "RASA studio recordings, 22.8 h"},
          {"tag": "Kashmiri (Female)", "label": "Studio female", "group": "studio", "meta": "RASA studio recordings, 9.3 h"}]
_spk = os.path.join(ROOT, "out", "kaggle_iv2", "iv2_speakers.json")
if os.path.exists(_spk):
    for s in json.load(open(_spk, encoding="utf-8"))["speakers"]:
        g, n = s["tag"].split("(")[1].rstrip(")").split()
        VOICES.append({"tag": s["tag"], "label": f"{g} {n}", "group": g.lower(),
                       "meta": f"{s.get('district', '')}, {s.get('age', '')}, {s.get('minutes', '?')} min of speech"})
DEFAULT = os.environ.get("HARUD_MODEL", "naar")
_ENGINE = None; _ELOCK = threading.Lock()


def engine():
    """The voice model loads on the first speak request, not at start-up (8 GB Mac: chat and the page work without it)."""
    global _ENGINE
    with _ELOCK:
        if _ENGINE is None:
            print(f"loading Harud ({DEFAULT})...", flush=True)
            _ENGINE = Engine(DEFAULT)
        return _ENGINE


print(f"ready on http://localhost:{PORT} (voice {DEFAULT} loads on first use)", flush=True)


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=PUBLIC, **kw)

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s\n" % (fmt % args))

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/api/brain"):
            try:
                return self._json(200, brain_link.call("", None, timeout=20))
            except ConnectionError as e:
                return self._json(503, {"error": str(e)})
        if self.path.startswith("/api/voices"):
            return self._json(200, {"voices": VOICES, "emotions": list(EMOTIONS), "model": DEFAULT})
        return super().do_GET()

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
        except Exception:
            return self._json(400, {"error": "The request body was not valid JSON."})
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/kashlish":
                k, words = to_kashmiri(body.get("text", ""))
                return self._json(200, {"kashmiri": k, "words": words})
            if path == "/api/say":
                text = (body.get("text") or "").strip()
                if not text:
                    return self._json(400, {"error": "Type something for Harud to say."})
                if len(text) > 400:
                    return self._json(400, {"error": "That is longer than 400 characters. Split it into shorter sentences."})
                voice = body.get("voice") or STUDIO[0]
                if voice not in {v["tag"] for v in VOICES}:
                    return self._json(400, {"error": f"Unknown voice: {voice}"})
                emo = body.get("emotion") or ""
                try:   # the online Naar on Kaggle first: no load on this Mac's memory
                    wav, info = brain_link.say({"text": text, "voice": voice, "emotion": emo})
                except ConnectionError as online_err:
                    print("online voice unavailable, using this Mac:", online_err, flush=True)
                    wav, info = engine().say(text, voice=voice, emotion=emo, model=body.get("model") or DEFAULT)
                    info["where"] = "mac"
                self.send_response(200); self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.send_header("X-Harud-Info", json.dumps(info, ensure_ascii=True)); self.end_headers(); self.wfile.write(wav)
                return
            if path == "/api/chat":
                msgs = [m for m in (body.get("messages") or []) if isinstance(m, dict)][-8:]
                lang = body.get("lang") or "ks"
                if not msgs or not (msgs[-1].get("content") or "").strip():
                    return self._json(400, {"error": "Type a question first."})
                if lang == "kashlish":  # romanized Kashmiri: convert the newest message to Kashmiri script first
                    msgs[-1] = dict(msgs[-1], content=to_kashmiri(msgs[-1]["content"])[0]); lang = "ks"
                try:
                    return self._json(200, brain_link.call("/chat", {"messages": msgs, "lang": lang}))
                except ConnectionError as e:
                    return self._json(503, {"error": str(e)})
            return self._json(404, {"error": "No such endpoint."})
        except (FileNotFoundError, MemoryError) as e:
            return self._json(503, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            return self._json(500, {"error": f"Harud could not speak that: {e}"})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
