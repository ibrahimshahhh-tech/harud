#!/bin/zsh
# Full from-scratch training on the 22.8 h RASA male voice. Resumable: re-run to continue from last.ckpt.
cd ~/kashmiri-tts/matcha
LAST=$(ls -t logs/train/kasm/runs/*/checkpoints/last.ckpt 2>/dev/null | head -1)
export MPLBACKEND=Agg PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
exec caffeinate -i ../.venv/bin/python matcha/train.py experiment=kasm trainer=mps trainer.precision=32 \
  +trainer.max_steps=${MAX_STEPS:-300000} data.batch_size=8 data.num_workers=1 test=false run_name=kasm \
  callbacks.model_checkpoint.every_n_train_steps=10000 callbacks.model_checkpoint.every_n_epochs=null \
  callbacks.model_checkpoint.save_top_k=-1 ${LAST:+ckpt_path=$LAST}
