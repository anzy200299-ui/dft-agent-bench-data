#!/usr/bin/env bash
# 启动本地 vLLM OpenAI 兼容服务, 供 DFT-Agent Bench solver 调用
# 模型: 本地复制的 Qwen3.5-9B; GPU 1 (GPU 0 被其他任务占用)
set -euo pipefail

MODEL_DIR=/root/models/Qwen3.5-9B
PORT=8000
LOG=/root/dft-bench-logs/vllm-server.log
mkdir -p /root/dft-bench-logs

export CUDA_VISIBLE_DEVICES=1
export VLLM_USE_MODELSCOPE=False
# flashinfer JIT 需要 CUDA 13 (系统 /usr/local/cuda 是 12.1)
# pip 的 cu13 头文件是 13.0 而 nvcc 是 13.5, CCCL 强校验会报错;
# 用 13.5 nvcc + 13.5 自带 crt 头, 禁用 CCCL 的 CTK 版本强校验
CU13=/root/envs/vllm/lib/python3.11/site-packages/nvidia/cu13
export CUDA_HOME="$CU13"
export PATH="$CU13/bin:$PATH"
export NVCC_PREPEND_FLAGS="-I$CU13/include/crt -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"

exec /root/envs/vllm/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  >> "$LOG" 2>&1
