#!/usr/bin/env python3
"""Zero-Antigravity-usage local Kaggle autopilot watchdog for Harud (~8 MB RAM).
Monitors Kaggle every 10 minutes, advances each pipeline stage automatically, syncs Cloudflare KV
for harud.tech, and sends native macOS notifications when each stage completes.

Log: ~/kashmiri-tts/out/harud_autopilot.log
"""
import json, os, subprocess, sys, time, urllib.request

ROOT = "/Users/ibrahimshah/kashmiri-tts"
KAGGLE = "/Users/ibrahimshah/.local/bin/kaggle"
LOG_PATH = os.path.join(ROOT, "out", "harud_autopilot.log")
STATE_PATH = os.path.join(ROOT, "out", "harud_autopilot_state.json")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "site"))


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def notify(title, msg):
    log(f"NOTIFY: {title} — {msg}")
    safe_t = title.replace('"', "'")
    safe_m = msg.replace('"', "'")
    subprocess.run(
        ["osascript", "-e", f'display notification "{safe_m}" with title "{safe_t}" sound name "Glass"'],
        check=False,
    )


def _kaggle_env(token=None):
    if not token:
        return None
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    return env


def kstatus(slug, token=None):
    try:
        out = subprocess.run([KAGGLE, "kernels", "status", slug], capture_output=True, text=True, timeout=45, env=_kaggle_env(token)).stdout
        for s in ("COMPLETE", "RUNNING", "QUEUED", "ERROR", "CANCEL"):
            if s in out:
                return s
    except Exception as e:
        log(f"status error ({slug}): {e}")
    return "UNKNOWN"


def kpush(folder, token=None):
    log(f"Pushing Kaggle kernel: {folder}")
    try:
        r = subprocess.run([KAGGLE, "kernels", "push", "-p", folder], capture_output=True, text=True, timeout=90, env=_kaggle_env(token))
        log(f"Push output: {(r.stdout + ' ' + r.stderr).strip()[:240]}")
        return r.returncode == 0 and "error" not in (r.stdout + r.stderr).lower()
    except Exception as e:
        log(f"push error ({folder}): {e}")
        return False


def put_brain_kv(info):
    try:
        env = dict(l.strip().split("=", 1) for l in open(os.path.join(ROOT, "site", ".env")) if "=" in l)
        url = f"https://api.cloudflare.com/client/v4/accounts/{env['CLOUDFLARE_ACCOUNT_ID']}/storage/kv/namespaces/{env['HARUD_KV']}/values/brain"
        req = urllib.request.Request(
            url,
            data=json.dumps({"url": info["url"], "key": info["key"]}).encode(),
            method="PUT",
            headers={"Authorization": f"Bearer {env['CLOUDFLARE_API_TOKEN']}", "Content-Type": "application/json"},
        )
        ok = bool(json.load(urllib.request.urlopen(req, timeout=20)).get("success"))
        log(f"Cloudflare KV synced ({info['url']}): success={ok}")
        return ok
    except Exception as e:
        log(f"Cloudflare KV sync error: {e}")
        return False


def try_sync_running_brain(st):
    try:
        import brain_link
        info = brain_link.refresh()
        if info and info.get("url") and info["url"] != st.get("brain_url"):
            if put_brain_kv(info):
                st["brain_kv_synced"] = True
                st["brain_url"] = info["url"]
                save_state(st)
                return True
    except Exception as e:
        log(f"brain refresh error: {e}")
    return False


def sync_harud_brain(st):
    """Push harud-brain, wait for tunnel URL, update Cloudflare KV for harud.tech."""
    if not kpush(os.path.join(ROOT, "kaggle", "harud_brain")):
        return False
    st["brain_pushed_at"] = time.time()
    st["brain_kv_synced"] = False
    save_state(st)
    log("Waiting 6 minutes for harud-brain to boot & open cloudflared tunnel...")
    time.sleep(360)
    for _ in range(4):
        if try_sync_running_brain(st):
            return True
        time.sleep(90)
    return False


def load_state():
    st = {
        "omni_deployed": False,
        "v12_pushed": False,
        "gguf_pushed": False,
        "v12_deployed": False,
        "songs_warned": False,
        "brain_pushed_at": 0,
        "brain_kv_synced": False,
        "brain_url": "",
        "v12_brain_pushed": False,
    }
    if os.path.exists(STATE_PATH):
        try:
            st.update(json.load(open(STATE_PATH)))
        except Exception:
            pass
    return st


def save_state(st):
    with open(STATE_PATH, "w") as f:
        json.dump(st, f, indent=2)


def main():
    st = load_state()
    log(f"Harud Autopilot started (PID {os.getpid()}) | state={st}")
    notify("Harud Autopilot Active", "Watching Kaggle every 10 min (zero Antigravity usage).")

    v12_token = os.environ.get("KAGGLE_V12_TOKEN")
    while True:
        omni = kstatus("ibrahimjavaidshah/harud-kashmir-omni")
        songs = kstatus("ibrahimshahhh/kashmiri-songs-snac")
        v12 = kstatus("ibrahimshahibz/harud-v12-speaker", token=v12_token) if st["v12_pushed"] else "NOT_PUSHED"
        gguf = kstatus("ibrahimjavaidshah/kashmiri-svara-gguf") if st["gguf_pushed"] else "NOT_PUSHED"
        brain = kstatus("ibrahimjavaidshah/harud-brain") if (st["omni_deployed"] or st["v12_brain_pushed"]) else "NOT_CHECKED"
        log(f"Poll -> omni={omni} | songs={songs} | v12={v12} | gguf={gguf} | brain={brain}")

        # Stage 1: Deploy Complete Kashmir Literature Mega-Brain to harud.tech
        if omni == "COMPLETE" and not st["omni_deployed"]:
            notify("Harud Literature Brain Ready", "Deploying Omni-Kashmir v2 brain to harud.tech now...")
            if sync_harud_brain(st):
                st["omni_deployed"] = True
                save_state(st)
                notify("harud.tech Updated", "Complete Kashmir Literature + Kimi-K3 brain is LIVE!")

        # Sync KV whenever harud-brain is RUNNING and its new tunnel hasn't been synced yet (handles long Kaggle queues)
        if brain == "RUNNING" and not st.get("brain_kv_synced"):
            if try_sync_running_brain(st):
                notify("harud.tech Brain Synced", "Updated Cloudflare KV with live harud-brain tunnel.")

        # Keep harud-brain alive for harud.tech across 11.5h Kaggle session limits until Stage 4 starts
        if st["omni_deployed"] and not st["v12_deployed"] and not (st["gguf_pushed"] and gguf == "COMPLETE"):
            if brain in ("COMPLETE", "ERROR", "CANCEL") and time.time() - st.get("brain_pushed_at", 0) > 1200:
                log(f"harud-brain ended ({brain}); restarting to keep harud.tech live...")
                if sync_harud_brain(st):
                    notify("harud.tech Brain Refreshed", "Restarted harud-brain session & synced Cloudflare KV.")

        # Warn once if songs ended abnormally, without deadlocking Stage 2
        if songs in ("ERROR", "CANCEL") and not st.get("songs_warned"):
            st["songs_warned"] = True
            save_state(st)
            notify("Harud Songs Warning", f"kashmiri-songs-snac ended with {songs}; advancing to v12.")

        # Stage 2: Launch Harud v12 Voice Refinement once GPU is free & expanded songs finishes
        if omni in ("COMPLETE", "ERROR", "CANCEL") and songs in ("COMPLETE", "ERROR", "CANCEL") and not st["v12_pushed"]:
            if kpush(os.path.join(ROOT, "kaggle", "svara_ft_v12"), token=v12_token):
                st["v12_pushed"] = True
                save_state(st)
                notify("Harud v12 Started", "Refining all 63+ voices + 11 Kashmiri song collections on Kaggle 2xT4.")

        # Stage 3: Merge v12 LoRA -> Q8_0 / Q6_K / Q4_K_M on Kaggle 30 GB CPU
        if st["v12_pushed"] and v12 == "COMPLETE" and not st["gguf_pushed"]:
            meta_p = os.path.join(ROOT, "kaggle", "merge_gguf", "kernel-metadata.json")
            with open(meta_p, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["kernel_sources"] = ["ibrahimshahibz/harud-v12-speaker"]
            with open(meta_p, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            if kpush(os.path.join(ROOT, "kaggle", "merge_gguf")):
                st["gguf_pushed"] = True
                save_state(st)
                notify("Harud v12 Complete", "Exporting v12 Q8_0 GGUF on Kaggle 30 GB CPU...")

        # Stage 4: Deploy Harud v12 Q8_0 + Complete Literature Brain LIVE to harud.tech!
        if st["gguf_pushed"] and gguf == "COMPLETE" and not st["v12_deployed"]:
            if not st.get("v12_brain_pushed"):
                st["v12_brain_pushed"] = True
                save_state(st)
                sync_harud_brain(st)
            elif brain == "RUNNING" and not st.get("brain_kv_synced"):
                try_sync_running_brain(st)
            if st.get("brain_kv_synced") and st.get("v12_brain_pushed"):
                st["v12_deployed"] = True
                save_state(st)
                notify("Harud v12 Q8_0 is LIVE!", "Refined voices + 11 Kashmiri song collections + full literature brain deployed to harud.tech!")
                log("ALL STAGES COMPLETE — exiting autopilot cleanly.")
                return

        if v12 in ("ERROR", "CANCEL") or gguf in ("ERROR", "CANCEL"):
            notify("Harud Autopilot Alert", f"Kaggle kernel failure detected (v12={v12}, gguf={gguf}). Check log.")
            return

        time.sleep(600)


if __name__ == "__main__":
    main()
