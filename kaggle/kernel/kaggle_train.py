# Kashmiri TTS (Matcha-TTS from scratch) - one Kaggle GPU session.
# Downloads Bolbosh, preps the RASA male voice (KAS_M_*), trains, resumes from the
# previous version's last.ckpt if attached, stops cleanly before the session limit.
import glob, os, shutil, subprocess, sys, tarfile, time

T0 = time.time()
TRAIN_MINUTES = int(os.environ.get("TRAIN_MINUTES", "690"))  # 690 = whole 12 h session minus setup and save
BATCH = 32
MAX_STEPS = 300000
CKPT_EVERY = 20000
OUT = "/kaggle/working"
KS = "/tmp/ks"


def sh(cmd, **kw):
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def log(msg):
    print(f"[{(time.time()-T0)/60:6.1f} min] {msg}", flush=True)


# 1. code bundle
tgz = glob.glob("/kaggle/input/**/ks_code.tar.gz", recursive=True)
norm = glob.glob("/kaggle/input/**/prep/normalize.py", recursive=True)
os.makedirs(KS, exist_ok=True)
if tgz:
    tarfile.open(tgz[0]).extractall(KS)
elif norm:
    shutil.copytree(os.path.dirname(os.path.dirname(norm[0])), KS, dirs_exist_ok=True)
else:
    sys.exit("code bundle not found under /kaggle/input")
log("code ready: " + ", ".join(sorted(os.listdir(KS))))
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp /kaggle/working | tail -2; nproc; free -g | head -2")

# 2. deps (torch is preinstalled on Kaggle)
sh("pip install -q 'hydra-core==1.3.2' 'hydra-colorlog==1.2.0' rootutils 'conformer==0.3.2' diffusers pyloudnorm "
   "lightning torchmetrics soundfile librosa einops inflect unidecode cython tensorboard "
   "wget gdown rich phonemizer seaborn matplotlib pandas scipy 'hydra-optuna-sweeper==1.2.0' 2>&1 | tail -3")
sh("python -c 'import torch, lightning; print(torch.__version__, lightning.__version__, torch.cuda.is_available())'")
sh("python setup.py build_ext --inplace -q 2>&1 | tail -2", cwd=f"{KS}/matcha")
# pre-flight: every module train.py pulls in must import before we spend time on data
sh("PYTHONPATH=. python -c 'import matcha.utils, matcha.models.matcha_tts, matcha.data.text_mel_datamodule, "
   "matcha.utils.monotonic_align; from matcha.text import text_to_sequence; "
   "print(\"preflight OK\", text_to_sequence(\"کٲشُر\", [\"kashmiri_cleaners\"])[0])'", cwd=f"{KS}/matcha")

# 3. data: all 23 Bolbosh shards (KAS_M split is deterministic over the full set)
raw = f"{KS}/data/raw/bolbosh/data"
os.makedirs(raw, exist_ok=True)
shards = [f"test-0000{i}-of-00002" for i in range(2)] + [f"validation-0000{i}-of-00003" for i in range(3)] + \
         [f"train-{i:05d}-of-00018" for i in range(18)]
with open("/tmp/urls.txt", "w") as fh:
    for s in shards:
        fh.write(f"https://huggingface.co/datasets/GAASH-Lab/Bolbosh/resolve/main/data/{s}.parquet {raw}/{s}.parquet\n")
sh("cat /tmp/urls.txt | xargs -P 6 -n 2 sh -c 'curl -sSL --retry 5 -C - -o \"$1\" \"$0\"'")
sh(f"ls {raw} | wc -l; du -sh {raw}")
log("download done")
sh(f"python -I prep/prep_set.py kasm '{raw}/*.parquet' --path-regex '^KAS_M_' --val 200 2>&1 | grep -v -i warn | tail -4", cwd=KS)
shutil.rmtree(f"{KS}/data/raw")
sh(f"wc -l {KS}/data/filelists/kasm_train.txt {KS}/data/filelists/kasm_val.txt")
log("prep done")

# 4. resume point: last.ckpt from a previous version of this notebook, if attached
prev = sorted(glob.glob("/kaggle/input/**/last.ckpt", recursive=True), key=os.path.getmtime)
resume = f"ckpt_path={prev[-1]}" if prev else ""
log(f"resume from: {prev[-1] if prev else 'scratch'}")

# 5. train, leaving 20 min for checkpoint save + output commit
budget_min = min(TRAIN_MINUTES, int(11.5 * 60 - (time.time() - T0) / 60 - 20))
h, m = divmod(budget_min, 60)
env = dict(os.environ, PROJECT_ROOT=f"{KS}/matcha", PYTHONPATH=f"{KS}/matcha",MPLBACKEND="Agg", HYDRA_FULL_ERROR="1")
cmd = (f"python matcha/train.py experiment=kasm trainer=gpu trainer.devices=[0] trainer.precision=16-mixed "
       f"+trainer.max_steps={MAX_STEPS} +trainer.max_time=00:{h:02d}:{m:02d}:00 data.batch_size={BATCH} data.num_workers=4 "
       f"data.pin_memory=true data.train_filelist_path={KS}/data/filelists/kasm_train.txt "
       f"data.valid_filelist_path={KS}/data/filelists/kasm_val.txt test=false run_name=kasm "
       f"paths.log_dir={OUT}/logs callbacks.model_checkpoint.every_n_train_steps={CKPT_EVERY} "
       f"callbacks.model_checkpoint.every_n_epochs=null callbacks.model_checkpoint.save_top_k=-1 "
       f"{resume}")
sh(cmd.replace(f"+trainer.max_steps={MAX_STEPS}", "+trainer.fast_dev_run=true").replace(resume, "")
   + f" > {OUT}/devrun.log 2>&1 || (tail -40 {OUT}/devrun.log; exit 1)", cwd=f"{KS}/matcha", env=env)
log("fast_dev_run OK (one train + val batch on GPU)")
log(f"training for up to {budget_min} min")
t_train = time.time()
sh(cmd + f" > {OUT}/train_stdout.log 2>&1", cwd=f"{KS}/matcha", env=env)
log(f"training stopped after {(time.time()-t_train)/60:.1f} min")

# 6. report steps/sec from tensorboard, keep only what the next session + eval need
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ev = glob.glob(f"{OUT}/logs/**/events.out.tfevents*", recursive=True)
ea = EventAccumulator(os.path.dirname(sorted(ev, key=os.path.getmtime)[-1]), size_guidance={"scalars": 0}); ea.Reload()
s = ea.Scalars("loss/train_step")
rate = (s[-1].step - s[0].step) / max(1e-9, s[-1].wall_time - s[0].wall_time)
with open(f"{OUT}/REPORT.txt", "w") as fh:
    fh.write(f"steps {s[0].step}->{s[-1].step} | {rate:.2f} steps/s at batch {BATCH} | last train loss {s[-1].value:.4f}\n")
    for tag in ("loss/val_epoch", "sub_loss/val_dur_loss_epoch", "sub_loss/val_prior_loss_epoch", "sub_loss/val_diff_loss_epoch"):
        if tag in ea.Tags()["scalars"]:
            v = ea.Scalars(tag)[-1]; fh.write(f"{tag} @ {v.step}: {v.value:.4f}\n")
    fh.write(f"total session {(time.time()-T0)/60:.1f} min\n")
print(open(f"{OUT}/REPORT.txt").read())
sh(f"find {OUT} -name '*.ckpt' | xargs ls -la; du -sh {OUT}")
