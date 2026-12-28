#!/bin/bash
# Kolibri-1 (Aleph Alpha, 78B MoE, FP8) on one DGX Spark with vLLM + the aleph-alpha-inference plugin.
# Image: your aarch64/sm_121 vLLM image with `pip install --no-deps aleph-alpha-inference==1.0.0` on top.
# KV cache stays BF16 (--kv-cache-dtype auto): 10 of the 50 layers attend over the full window, so 256k ~ 5 GB.
IMAGE=${IMAGE:-vllm-kolibri:dev}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
docker rm -f kolibri >/dev/null 2>&1
docker run -d --name kolibri --gpus all --ipc=host --network host \
  -v "$HF_CACHE":/root/.cache/huggingface -e HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} \
  "$IMAGE" Aleph-Alpha/Kolibri-1 --served-model-name kolibri-1 --port ${PORT:-8001} \
  --max-model-len ${CONTEXT:-262144} --kv-cache-dtype auto --gpu-memory-utilization ${GPU_UTIL:-0.90} \
  --reasoning-parser kolibri1 --tool-call-parser kolibri1 --enable-auto-tool-choice \
  --enable-prefix-caching --max-num-seqs ${SEQS:-4}
echo "kolibri starting on :${PORT:-8001}; docker logs -f kolibri"
