#!/usr/bin/env bash
# 跑一个 DFT-Agent Bench 任务 (qwen3.5-9b @ 本地 vLLM, v1 ReAct baseline)
# 用法: bash run_task.sh M1_T1_Si_vc_relax [solver=v1|v5_1] [timeout_s]
set -euo pipefail

TASK_ID="${1:?usage: run_task.sh TASK_ID [v1|v5_1] [timeout_s]}"
SOLVER="${2:-v1}"
TIMEOUT="${3:-7200}"

source /mnt/oss/yza/chem-cal/dft-agent-bench/env.sh

if [[ "$SOLVER" == "v1" ]]; then
  SOLVER_PATH="$BENCH_BASE/artifact/solvers/v1/agent/solve.py"
  EXTRA=""
else
  SOLVER_PATH="$BENCH_BASE/artifact/solvers/v5_1/solve.py"
  EXTRA="--no-experience"
fi

cd "$BENCH_BASE"
python artifact/harness/run.py \
  --task-id "$TASK_ID" \
  --solver "$SOLVER_PATH" \
  --solver-args "--model qwen3.5-9b $EXTRA" \
  --runs-dir "$BENCH_BASE/runs/qwen35-9b-$SOLVER" \
  --timeout "$TIMEOUT"

# 跑成功之后同步 report.json 回 OSS 工作区留档
REPORT_SRC=$(ls -td "$BENCH_BASE/runs/qwen35-9b-$SOLVER"/*_"$TASK_ID" 2>/dev/null | head -1)
if [[ -n "$REPORT_SRC" && -f "$REPORT_SRC/report.json" ]]; then
  DEST="/mnt/oss/yza/chem-cal/dft-agent-bench/reports/qwen35-9b-$SOLVER/$(basename "$REPORT_SRC")"
  mkdir -p "$DEST" && cp "$REPORT_SRC/report.json" "$DEST/" && echo "[sync] report -> $DEST"
fi

