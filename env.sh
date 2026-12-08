#!/usr/bin/env bash
# DFT-Agent Bench 本地评测环境 (source 使用)
# 用法: source env.sh && python artifact/harness/run.py --task-id ... --solver ...

# artifact 运行副本在本地盘 (OSS 挂载不支持 symlink, workdir 需要软链赝势)
BENCH_BASE=/root/dft-bench

# solver/harness 共用 Python 环境 (pymatgen + seekpath + openai SDK)
export DFT_BENCH_CONDA_PREFIX=/root/envs/bench
export PATH="/root/envs/bench/bin:$PATH"

# QE 7.5 CPU 版 wrapper 目录 (处理 root 下 OpenMPI + 软链 pw.x/bands.x/dos.x)
export QE_GPU_WRAPPER_DIR=/root/dft-bench/qe-bin
export QE_GPU_NP=1

# solver 路由到本地 vLLM
export DFT_SOLVER_CONFIG=/mnt/oss/yza/chem-cal/dft-agent-bench/providers-local.yaml

# 赝势库 (harness 也会自动设 PSEUDO_DIR 并软链到 workdir)
export PSEUDO_DIR="$BENCH_BASE/artifact/pseudos/GBRV_USPP_PBE_v1.5"

# CPU 资源约束: 本机同时在跑其他模型的评测/training, 不限 rank 数时
# mpirun 默认绑满 64 核, 多个 QE 叠加会把机器打爆 (load 130+)。
# 默认 4 rank; 需要更多时外部覆盖 QE_MPI_NP。
export QE_MPI_NP="${QE_MPI_NP:-4}"
export OMPI_MCA_btl=self,vader,tcp
