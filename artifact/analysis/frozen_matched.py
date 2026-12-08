#!/usr/bin/env python3
"""Export and reproduce the matched frozen comparison reported in the paper."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


V1_CELL = "v1_ds"
V51_CELL = "v51_ds"
V1_BATCH_PREFIX = "v1-ds-frozen"
V51_BATCH_PREFIX = "jobspec-2026-07-05"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_arm(rows: list[dict], cell: str, batch_prefix: str) -> dict[str, float]:
    candidates: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("excluded"):
            continue
        if row.get("cell") != cell:
            continue
        if not (row.get("batch") or "").startswith(batch_prefix):
            continue
        score = row.get("score")
        candidates[row["task"]].append(0.0 if score is None else float(score))

    # Frozen-batch infrastructure retries are resolved by the same deterministic
    # per-task rule used by the authoritative corrected-snapshot analysis.
    return {task: max(scores) for task, scores in candidates.items()}


def export_scores(snapshot: Path, headroom_path: Path, output: Path) -> None:
    rows = read_jsonl(snapshot)
    v1 = select_arm(rows, V1_CELL, V1_BATCH_PREFIX)
    v51 = select_arm(rows, V51_CELL, V51_BATCH_PREFIX)
    tasks = sorted(v1.keys() & v51.keys())
    headroom = set(json.loads(headroom_path.read_text(encoding="utf-8")))

    if len(tasks) != 100:
        raise ValueError(f"expected 100 paired tasks, found {len(tasks)}")
    if len(set(tasks) & headroom) != 73:
        raise ValueError("expected 73 headroom tasks in the paired slice")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task_id", "slice", "v1_frozen", "v5_1_no_experience", "paired_delta"])
        for task in tasks:
            group = "headroom" if task in headroom else "saturated_control"
            writer.writerow([task, group, f"{v1[task]:.6f}", f"{v51[task]:.6f}", f"{v51[task] - v1[task]:.6f}"])


def read_scores(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["v1_frozen"] = float(row["v1_frozen"])
        row["v5_1_no_experience"] = float(row["v5_1_no_experience"])
        row["paired_delta"] = float(row["paired_delta"])
    return rows


def paired_bootstrap_ci(values: list[float], samples: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    count = len(values)
    means = sorted(
        sum(values[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    )
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def summarize(scores_path: Path, samples: int, seed: int) -> dict:
    rows = read_scores(scores_path)
    if len(rows) != 100:
        raise ValueError(f"expected 100 paired rows, found {len(rows)}")

    headroom_count = sum(row["slice"] == "headroom" for row in rows)
    control_count = sum(row["slice"] == "saturated_control" for row in rows)
    if (headroom_count, control_count) != (73, 27):
        raise ValueError(
            f"expected a 73/27 diagnostic slice, found {headroom_count}/{control_count}"
        )

    v1 = [row["v1_frozen"] for row in rows]
    v51 = [row["v5_1_no_experience"] for row in rows]
    deltas = [row["paired_delta"] for row in rows]
    low, high = paired_bootstrap_ci(deltas, samples, seed)
    return {
        "paired_tasks": len(rows),
        "headroom_tasks": headroom_count,
        "saturated_controls": control_count,
        "failures_scored_as_zero": True,
        "v1_frozen_mean": statistics.mean(v1),
        "v5_1_no_experience_mean": statistics.mean(v51),
        "paired_delta_mean": statistics.mean(deltas),
        "paired_task_bootstrap_ci_95": [low, high],
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="export anonymized paired scores")
    export_parser.add_argument("--snapshot", type=Path, required=True)
    export_parser.add_argument("--headroom-tasks", type=Path, required=True)
    export_parser.add_argument("--output", type=Path, required=True)

    summary_parser = subparsers.add_parser("summarize", help="reproduce paper statistics")
    summary_parser.add_argument("--scores", type=Path, required=True)
    summary_parser.add_argument("--samples", type=int, default=100_000)
    summary_parser.add_argument("--seed", type=int, default=20_260_817)
    summary_parser.add_argument("--json-output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "export":
        export_scores(args.snapshot, args.headroom_tasks, args.output)
        return

    result = summarize(args.scores, args.samples, args.seed)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
