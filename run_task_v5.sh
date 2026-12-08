#!/usr/bin/env bash
# v5.1 scaffold 冒烟测试 (qwen3.5-9b, legacy 路径 + preflight 知识层 + lint + 磁性探针)
# 用法: bash run_task_v5.sh TASK_ID [port] [timeout_s]
set -euo pipefail

TASK_ID="${1:?usage: run_task_v5.sh TASK_ID [port] [timeout_s]}"
PORT="${2:-8000}"
TIMEOUT="${3:-7200}"

source /mnt/oss/yza/chem-cal/dft-agent-bench/env.sh

# v5.1 专用环境
export QE_BACKEND=cpu                          # CPU 版 QE, 系统提示走 -np N 模式
export QE_MPI_NP=2                             # wrapper 默认 rank 数(高并发保护)
export DFT_DISABLE_CONFIG_ADVISOR_LLM=1        # 知识层用确定性分类器(与论文 frozen 口径一致)
if [[ "$PORT" != "8000" ]]; then
  export DFT_SOLVER_CONFIG="/root/dft-bench/providers-$PORT.yaml"
fi

BENCH_BASE=/root/dft-bench
cd "$BENCH_BASE"
python artifact/harness/run.py \
  --task-id "$TASK_ID" \
  --solver "$BENCH_BASE/artifact/solvers/v5_1/solve.py" \
  --solver-args "--model qwen3.5-9b --no-experience --max-turns 100 --max-output-tokens 16384" \
  --runs-dir "$BENCH_BASE/runs/qwen35-9b-v5_1" \
  --timeout "$TIMEOUT"

REPORT_SRC=$(ls -td "$BENCH_BASE/runs/qwen35-9b-v5_1"/*_"$TASK_ID" 2>/dev/null | head -1)
if [[ -n "$REPORT_SRC" && -f "$REPORT_SRC/report.json" ]]; then
  DEST="/mnt/oss/yza/chem-cal/dft-agent-bench/reports/qwen35-9b-v5_1/$(basename "$REPORT_SRC")"
  mkdir -p "$DEST" && cp "$REPORT_SRC/report.json" "$DEST/" && echo "[sync] report -> $DEST"
fi
