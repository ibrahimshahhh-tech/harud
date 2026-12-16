"""Keeps harud.tech connected to the online Harud brain.
Every 2 minutes: if the brain answers, make sure Cloudflare KV holds its current address; if it does not, read the new address
from the Kaggle log, or restart the Kaggle kernel when its session has ended (each run lasts about 11.5 hours).
Light: no models load here. Run: ~/kashmiri-tts/.venv/bin/python -I ~/kashmiri-tts/site/brain_watch.py"""
import json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import brain_link
ENV = dict(l.strip().split("=", 1) for l in open(os.path.join(HERE, ".env")) if "=" in l)
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")
KERNEL_DIR = os.path.join(ROOT, "kaggle", "harud_brain")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def kv_put(info):
    url = f"https://api.cloudflare.com/client/v4/accounts/{ENV['CLOUDFLARE_ACCOUNT_ID']}/storage/kv/namespaces/{ENV['HARUD_KV']}/values/brain"
    req = urllib.request.Request(url, data=json.dumps({"url": info["url"], "key": info["key"]}).encode(), method="PUT",
                                 headers={"Authorization": f"Bearer {ENV['CLOUDFLARE_API_TOKEN']}", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=20)).get("success")

def healthy():
    try:
        return brain_link.call("", None, timeout=20).get("ok")
    except Exception:
        return False

def status():
    out = subprocess.run([KAGGLE, "kernels", "status", "ibrahimjavaidshah/harud-brain"], capture_output=True, text=True, timeout=60).stdout
    for s in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL"):
        if s in out: return s
    return "UNKNOWN"

pushed = None; restarted_at = 0
while True:
    try:
        if healthy():
            info = json.load(open(brain_link.CACHE))
            if info["url"] != pushed and kv_put(info):
                pushed = info["url"]; log("harud.tech now points at", pushed)
        else:
            st = status(); log("brain not answering; kernel", st)
            if st == "RUNNING":
                info = brain_link.refresh()
                if info and healthy() and kv_put(info):
                    pushed = info["url"]; log("harud.tech now points at", pushed)
            elif st in ("COMPLETE", "ERROR", "CANCEL") and time.time() - restarted_at > 900:
                r = subprocess.run([KAGGLE, "kernels", "push", "-p", KERNEL_DIR], capture_output=True, text=True, timeout=120)
                restarted_at = time.time(); log("restarted the brain:", (r.stdout or r.stderr).strip()[-120:])
    except Exception as e:
        log("watch error:", repr(e)[:200])
    time.sleep(120)
