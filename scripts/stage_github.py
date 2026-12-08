#!/usr/bin/env python3
"""组装 GitHub 数据仓库 staging: /root/dft-bench-upload
只拷评测数据/代码/文档, 排除 workdir(QE 输出)、赝势二进制、模型权重。
"""
import json
import re
import shutil
from pathlib import Path

OSS = Path("/mnt/oss/yza/chem-cal/dft-agent-bench")
LOCAL = Path("/root/dft-bench")
ST = Path("/root/dft-bench-upload")
TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z_(.+)$")

TAGS = ["deepseek-v4.1-flash-v1", "deepseek-v4.1-flash-v1-retry", "pilot-dsv41flash",
        "qwen3.8-27b-v1", "qwen35-9b-v1", "qwen35-9b-v5_1",
        "qwen35-9b-dft-sft-v1", "qwen35-9b-dft-ep1-v1", "teacher-dsv4pro-v1"]

if ST.exists():
    shutil.rmtree(ST)
ST.mkdir(parents=True)


def cp(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


n_files = 0
# 1) reports: report/usage/transcript/bash.log + summary/progress
for tag in TAGS:
    seen = {}
    for base in (OSS / "reports" / tag, LOCAL / "runs" / tag):
        if not base.is_dir():
            continue
        for rd in sorted(base.iterdir()):
            if not TS.match(rd.name):
                continue
            for name in ("report.json", "usage.json", "transcript.json", "bash.log"):
                for cand in (rd / name, rd / "workdir" / name):
                    if cand.exists():
                        seen.setdefault(name, cand)  # OSS 优先? 下面统一取最新存在
                        # 取体积更大/更晚的: 直接覆盖为本地 workdir 版本若存在
                        if (rd / "workdir" / name).exists():
                            seen[name] = rd / "workdir" / name
                        break
            for name, src in seen.items():
                cp(src, ST / "reports" / tag / rd.name / name)
                n_files += 1
            seen = {}
    for base in (LOCAL / "runs" / tag, OSS / "reports" / tag):
        for name in ("summary.json", "progress.jsonl"):
            if (base / name).exists():
                cp(base / name, ST / "reports" / tag / name)
                n_files += 1
                break

# 2) artifact: 除 pseudos 二进制
for sub in ("questions", "harness", "solvers", "schema", "analysis", "results"):
    for p in (OSS / "artifact" / sub).rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            cp(p, ST / "artifact" / sub / p.relative_to(OSS / "artifact" / sub))
            n_files += 1
cp(OSS / "artifact" / "README.md", ST / "artifact" / "README.md")
# SYN 题只在本地 artifact
for p in (LOCAL / "artifact" / "questions").glob("SYN_*/*.json"):
    cp(p, ST / "artifact" / "questions" / p.relative_to(LOCAL / "artifact" / "questions"))
    n_files += 1
# pseudos: 只留清单/下载脚本
for p in (OSS / "artifact" / "pseudos").rglob("*"):
    if p.is_file() and p.suffix in (".md", ".py", ".json", ".txt", ".sh"):
        cp(p, ST / "artifact" / "pseudos" / p.relative_to(OSS / "artifact" / "pseudos"))
        n_files += 1

# 3) 训练侧数据
for sub in ("synth-tasks", "teacher-trajectories"):
    for p in (OSS / sub).rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            cp(p, ST / sub / p.relative_to(OSS / sub))
            n_files += 1
for name in ("mix.jsonl", "stats.json"):
    cp(OSS / "sft_dft" / name, ST / "sft_dft" / name)
    n_files += 1
cp(OSS / "sft_dft" / "logs" / "train.log", ST / "sft_dft" / "logs" / "train.log")
for name in ("args.json", "trainer_state.json", "config.json"):
    src = OSS / "sft_dft" / "qwen35-9b-dft-sft" / name
    if src.exists():
        cp(src, ST / "training" / name)
        n_files += 1

# 4) 文档与脚本
for name in ("项目汇报.md", "评测结果汇总.md"):
    cp(OSS / name, ST / name)
for p in (OSS / "docs").glob("*"):
    if p.is_file() and p.suffix in (".md", ".html"):
        cp(p, ST / "docs" / p.name)
        n_files += 1
for p in (OSS / "scripts").glob("*.py"):
    cp(p, ST / "scripts" / p.name)
    n_files += 1
for name in ("run_batch.py", "rescore_run.py", "env.sh", "serve_qwen35.sh",
             "run_task.sh", "run_task_v5.sh", "providers-local.yaml"):
    if (OSS / name).exists():
        cp(OSS / name, ST / name)
        n_files += 1
cp(ST / "项目汇报.md", ST / "REPORT.md")

print("staged files:", n_files)
total = sum(p.stat().st_size for p in ST.rglob("*") if p.is_file())
print(f"total size: {total/1e6:.1f} MB")
