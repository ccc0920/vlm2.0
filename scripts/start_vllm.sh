#!/usr/bin/env bash
set -e

cd /home/huyuxuan/hyx/vlm2.0

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,3}

python -m vllm.entrypoints.openai.api_server \
  --model /home/huyuxuan/hyx/vlm2.0/model/Qwen3-VL-8B-Instruct \
  --served-model-name qwen3-vl-8b-instruct \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --host 0.0.0.0 \
  --port 8000
