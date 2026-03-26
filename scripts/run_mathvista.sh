#!/usr/bin/env bash
set -e

python main.py \
  --data-root /home/huyuxuan/hyx/vlm2.0/data/MathVista \
  --config configs/config.yaml \
  --output-root output
