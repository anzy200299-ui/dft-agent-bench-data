#!/usr/bin/env python3
"""对已完赛但评分阶段崩溃的 run 重跑 Phase 4-7 (不重跑 solver/QE)。

用法: python rescore_run.py <run_dir> [--solver-wall-s N]
复用 run_dir/workdir/result.json + transcript.json, 修复后重评分并写 report.json。
"""
import argparse
import json
import sys
from pathlib import Path

BENCH = Path("/root/dft-bench/artifact")
sys.path.insert(0, str(BENCH))

from harness.lib.task_loader import get_network_allowed, load_task
from harness.lib.evaluator import (
    extract_t1_fields, extract_t2_fields, extract_t3_fields, extract_t4_fields,
)
from harness.lib.scoring import score_fields
from harness.lib.audit import audit_run, audit_passed, GATING_FLAGS
from harness.run import _extract, _resolve_workdir_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--solver-wall-s", type=float, default=None)
    args = ap.parse_args()
    rd = args.run_dir.resolve()
    workdir = rd / "workdir"
    result = json.loads((workdir / "result.json").read_text())
    if result.get("incomplete"):
        sys.exit(f"run incomplete: {result.get('reason')}")
    task_id = rd.name.split("Z_", 1)[-1]
    task = load_task(BENCH, task_id)
    task_outputs = result.get("task_outputs", {})

    # solver 墙钟: 优先命令行, 否则 transcript llm_wall + bash.log 时间跨度近似
    wall = args.solver_wall_s
    if wall is None:
        tp = workdir / "transcript.json"
        t = json.loads(tp.read_text()) if tp.exists() else []
        llm_s = sum((x.get("llm_wall_ms") or 0) / 1000 for x in t)
        # bash.log 首尾时间戳跨度 ≈ solver 总墙钟
        import re, datetime
        bl = (workdir / "bash.log").read_text() if (workdir / "bash.log").exists() else ""
        stamps = re.findall(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]", bl)
        if len(stamps) >= 2:
            t0 = datetime.datetime.strptime(stamps[0], "%Y-%m-%d %H:%M:%S")
            t1 = datetime.datetime.strptime(stamps[-1], "%Y-%m-%d %H:%M:%S")
            wall = max((t1 - t0).total_seconds(), llm_s)
        else:
            wall = llm_s
    wall = round(wall, 2)

    extracted = _extract(task, workdir, task_outputs)
    scoring = score_fields(
        ground_truth=task["ground_truth"], extracted=extracted,
        scoring=task["scoring"],
        space_group_number=task.get("material", {}).get("space_group_number"),
    )
    flags = audit_run(
        workdir=workdir, task_outputs=task_outputs,
        task_type=task["task"]["type"], solver_wall_s=wall,
        enforce_no_network=not get_network_allowed(task),
    )
    passed = audit_passed(flags)
    raw = scoring["total_score"]
    report = {
        "task_id": task_id,
        "model": "deepseek-v4.1-flash",
        "solver_exit_code": 0,
        "solver_status": "rescored",
        "solver_wall_clock_sec": wall,
        "extracted_fields": extracted,
        "per_field_scores": scoring["per_field_scores"],
        "total_score": raw if passed else 0.0,
        "total_score_raw": raw,
        "audit_passed": passed,
        "audit_flags": flags,
        "task_outputs": task_outputs,
        "notes": result.get("notes", ""),
        "run_dir": str(rd),
        "rescored": True,
    }
    (rd / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{task_id}: total={report['total_score']} raw={raw} audit={passed} wall={wall}s")
    if not passed:
        print("  failed flags:", [f for f in GATING_FLAGS if not flags.get(f, False)])


if __name__ == "__main__":
    main()