#!/usr/bin/env bash
set -u
export PATH=$HOME/.local/bin:$PATH
cd /root/DNN
GOLD="make the tube look like it is made of polished gold"
VG="paint the tube in the style of a Van Gogh painting, keep the background unchanged"
step() { echo "$(date -u +%FT%TZ) $*" >> /root/session.log; }
step "start"
uv run python -m nerfedit.edit.compare_editors --data data/tube/transforms.json --out runs/editors_h100 --editors qwen-lightning-8,qwen-lightning-4,kontext --prompts "$GOLD|$VG" >> /root/session.log 2>&1
step "editors compared"
uv run python -m nerfedit.edit.fast_edit --ckpt runs/tube_h100_full/ckpt.pt --out runs/gold_fast_ref --prompt "$GOLD" --editor qwen-lightning-8 --keyframes 6 --reference >> /root/session.log 2>&1
step "gold fast (reference) done"
uv run python -m nerfedit.edit.fast_edit --ckpt runs/tube_h100_full/ckpt.pt --out runs/gold_fast_noref --prompt "$GOLD" --editor qwen-lightning-8 --keyframes 6 --no-reference >> /root/session.log 2>&1
step "gold fast (no reference) done"
for r in gold_fast_ref gold_fast_noref; do
  uv run python -m nerfedit.render --ckpt runs/$r/ckpt.pt --out runs/$r/orbit.mp4 --frames 120 --downscale 2 --chunk 32768 --device cuda >> /root/session.log 2>&1
done
step "orbits rendered"
touch /root/SESSION_DONE
