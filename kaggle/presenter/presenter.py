# Talking presenter: a synthetic news-anchor portrait (SDXL-Turbo, no real person) lip-synced to Harud's Kashmiri
# audio with SadTalker. One Kaggle T4 session. Output: /kaggle/working/presenter_<clip>.mp4 + face.png
import glob, os, subprocess, sys, time
T0 = time.time(); OUT = "/kaggle/working"; os.environ.setdefault("HF_HOME", "/tmp/hf")


def log(m): print(f"[{(time.time()-T0)/60:6.1f} min] {m}", flush=True)


def sh(c, check=True):
    print("$", c, flush=True); return subprocess.run(c, shell=True, check=check)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
clips = sorted(glob.glob("/kaggle/input/**/kashmiri-presenter-audio/*.wav", recursive=True)) or sorted(glob.glob("/kaggle/input/**/*.wav", recursive=True))
log(f"audio clips: {clips}")

# 1. a synthetic presenter face (fictional person; prompt avoids any real individual)
sh("pip install -q diffusers transformers accelerate 2>&1 | tail -1")
import torch
from diffusers import AutoPipelineForText2Image
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to("cuda")
prompt = ("studio portrait photo of a fictional Kashmiri television news presenter, man in his thirties, short dark hair, "
          "trimmed beard, navy blazer, looking straight at the camera, neutral calm expression, mouth closed, "
          "soft studio lighting, plain dark grey background, sharp focus, head and shoulders, centered")
img = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0, height=512, width=512, generator=torch.Generator("cuda").manual_seed(7)).images[0]
img.save(f"{OUT}/face.png"); del pipe; torch.cuda.empty_cache()
log("face generated")

# 2. SadTalker (single image + audio -> talking head)
sh("git clone -q https://github.com/OpenTalker/SadTalker /tmp/SadTalker")
sh("pip install -q face_alignment imageio imageio-ffmpeg librosa numba resampy pydub scipy kornia yacs pyyaml joblib scikit-image "
   "basicsr facexlib gfpgan av safetensors 'numpy<2' 2>&1 | tail -1")
# torchvision moved functional_tensor; basicsr still imports the old path
sh("f=$(python -c 'import basicsr,os;print(os.path.dirname(basicsr.__file__))')/data/degradations.py; "
   "sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/' $f", check=False)
sh("cd /tmp/SadTalker && bash scripts/download_models.sh 2>&1 | tail -3")
sh("ls -la /tmp/SadTalker/checkpoints | head; ls /tmp/SadTalker/gfpgan/weights 2>/dev/null | head")
log("SadTalker ready")

for clip in clips:
    name = os.path.splitext(os.path.basename(clip))[0]
    for enh in ("--enhancer gfpgan", ""):  # try the face enhancer first, fall back to plain
        r = sh(f"cd /tmp/SadTalker && python inference.py --driven_audio {clip} --source_image {OUT}/face.png "
               f"--result_dir {OUT}/sad_{name} --still --preprocess full --size 512 --expression_scale 1.1 {enh} 2>&1 | tail -5", check=False)
        vids = glob.glob(f"{OUT}/sad_{name}/**/*.mp4", recursive=True)
        if r.returncode == 0 and vids:
            break
        log(f"{name}: run with '{enh}' failed, retrying plain")
    if vids:
        v = max(vids, key=os.path.getmtime)
        sh(f"ffmpeg -v error -y -i {v} -i {clip} -map 0:v -map 1:a -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac -b:a 160k -shortest {OUT}/presenter_{name}.mp4")
        log(f"{name}: done -> presenter_{name}.mp4")
    else:
        log(f"{name}: FAILED")
sh(f"rm -rf {OUT}/sad_*; ls -la {OUT}")
log("done")
