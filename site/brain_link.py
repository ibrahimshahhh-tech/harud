"""Find the running Harud brain (Kaggle kernel ibrahimjavaidshah/harud-brain) and talk to it.
The kernel prints BRAIN_URL / BRAIN_KEY into its private log; we read that with the owner's Kaggle CLI and cache it."""
import json, os, re, socket, subprocess, time, urllib.error, urllib.request

# This Mac's system resolver negatively caches a brand-new trycloudflare.com name for a long time; resolve those names
# through Cloudflare's public DNS-over-HTTPS instead (TLS still verifies the real hostname).
_real_gai = socket.getaddrinfo
_doh_cache = {}


def _gai(host, *a, **kw):
    if isinstance(host, str) and host.endswith(".trycloudflare.com"):
        ip = _doh_cache.get(host)
        if not ip:
            req = urllib.request.Request(f"https://1.1.1.1/dns-query?name={host}&type=A", headers={"Accept": "application/dns-json"})
            ans = [x["data"] for x in json.load(urllib.request.urlopen(req, timeout=10)).get("Answer", []) if x.get("type") == 1]
            if ans:
                ip = _doh_cache[host] = ans[0]
        if ip:
            return _real_gai(ip, *a, **kw)
    return _real_gai(host, *a, **kw)


socket.getaddrinfo = _gai

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "out", "brain.json")
KERNEL = "ibrahimjavaidshah/harud-brain"


def refresh():
    # a running kernel's log is only readable as a live stream (-f); stop as soon as both lines have been seen
    proc = subprocess.Popen([os.path.join(ROOT, ".venv", "bin", "kaggle"), "kernels", "logs", "-f", KERNEL],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out, t0 = "", time.time()
    try:
        for line in proc.stdout:
            out += line
            if ("BRAIN_KEY" in out and "BRAIN_URL" in out) or time.time() - t0 > 90:
                break
    finally:
        proc.kill()
    urls = re.findall(r"BRAIN_URL (https://[a-z0-9-]+\.trycloudflare\.com)", out)
    keys = re.findall(r"BRAIN_KEY ([A-Za-z0-9_-]{20,})", out)
    if not (urls and keys):
        return None
    info = {"url": urls[-1], "key": keys[-1], "found": time.time()}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(info, f)
    os.chmod(CACHE, 0o600)
    return info


def _cached():
    try:
        return json.load(open(CACHE))
    except Exception:
        return None


def call(path, body=None, timeout=300):
    """POST (or GET when body is None) to the brain; re-reads the Kaggle log once if the cached address fails."""
    for attempt in range(2):
        info = _cached() if attempt == 0 else refresh()
        if not info:
            if attempt == 0:
                continue
            raise ConnectionError("The Harud brain is not running on Kaggle right now.")
        req = urllib.request.Request(info["url"] + path, method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-Key": info["key"]})
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except Exception as e:
            if attempt == 1:
                raise ConnectionError(f"The Harud brain did not answer: {e}")


def say(body, timeout=600):
    """Speech from the online Naar: returns (wav_bytes, info dict). Raises ConnectionError when the brain is not reachable."""
    for attempt in range(2):
        info = _cached() if attempt == 0 else refresh()
        if not info:
            if attempt == 0:
                continue
            raise ConnectionError("The online Harud is not running on Kaggle right now.")
        req = urllib.request.Request(info["url"] + "/say", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-Key": info["key"]})
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
            return r.read(), json.loads(r.headers.get("X-Harud-Info") or "{}")
        except urllib.error.HTTPError as e:
            raise ConnectionError(f"The online Harud could not speak that: {e.read()[:200].decode('utf-8', 'ignore')}")
        except Exception as e:
            if attempt == 1:
                raise ConnectionError(f"The online Harud did not answer: {e}")


if __name__ == "__main__":
    import sys
    print(json.dumps(refresh() and {"url": _cached()["url"]}, indent=1))
    if len(sys.argv) > 1:
        print(json.dumps(call("/chat", {"messages": [{"role": "user", "content": sys.argv[1]}], "lang": sys.argv[2] if len(sys.argv) > 2 else "en"}), ensure_ascii=False, indent=1))
