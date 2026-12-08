#!/usr/bin/env python3
"""汇总所有评测结果为 Markdown: python make_summary_md.py [输出.md]

数据来源:
  /root/dft-bench/runs/<tag>/*/report.json     (本地, 最新)
  <OSS>/reports/<tag>/*/report.json            (OSS 留档)
  <OSS>/reports/<tag>/*/usage.json             (token 用量, run_batch.py 写入)
  <OSS>/artifact/results/frozen_matched_*.json (论文冻结对比)
规则:
  - 同一题多次 run 取时间戳最新一次为准 (last-write-wins)
  - 主榜口径: 失败/未评分/审计不过一律记 0 (leaderboard zero policy)
  - 附 raw 均分、完赛均分、审计通过数、失败原因分布
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

OSS = Path("/mnt/oss/yza/chem-cal/dft-agent-bench")
LOCAL = Path("/root/dft-bench/runs")
# OSS artifact 是论文冻结版(仅 100 主题); SYN 题只在本地 artifact
ART_CANDIDATES = [Path("/root/dft-bench/artifact"), OSS / "artifact"]
ART = next((a for a in ART_CANDIDATES if (a / "questions").is_dir()), OSS / "artifact")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else OSS / "评测结果汇总.md"

TAGS = [
    ("deepseek-v4.1-flash-v1",       "DeepSeek-V4.1-Flash",        "v1",  "API (dawnfm)",  "主榜100题, 首轮"),
    ("deepseek-v4.1-flash-v1-retry", "DeepSeek-V4.1-Flash",        "v1",  "API (dawnfm)",  "40题基础设施失败重跑"),
    ("qwen3.8-27b-v1",               "Qwen3.8-27B",                "v1",  "API (dawnfm)",  "主榜100题, 进行中"),
    ("qwen35-9b-v1",                 "Qwen3.5-9B (base)",          "v1",  "本地 vLLM ×4",  "主榜100题"),
    ("qwen35-9b-v5_1",               "Qwen3.5-9B (base)",          "v5.1","本地 vLLM",     "v5.1 试点"),
    ("qwen35-9b-dft-sft-v1",         "Qwen3.5-9B-DFT-SFT (LoRA)",  "v1",  "本地 vLLM ×4",  "SYN 23题"),
    ("qwen35-9b-dft-ep1-v1",         "Qwen3.5-9B-DFT-ep1 (merge)", "v1",  "本地 vLLM ×4",  "SYN 23题, 进行中"),
    ("teacher-dsv4pro-v1",           "DeepSeek-V4-Pro (教师)",     "v1",  "API (dawnfm)",  "SYN 教师轨迹采集"),
    ("pilot-dsv41flash",             "DeepSeek-V4.1-Flash",        "v1",  "API (dawnfm)",  "冒烟试点 1 题"),
    ("glm-5.3-v1",                   "GLM-5.3",                    "v1",  "API (dawnfm)",  "已启动, 无完赛结果"),
    ("glm-5.3-flash-v1",             "GLM-5.3-Flash",              "v1",  "API (dawnfm)",  "已启动, 无完赛结果"),
]

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z_(.+)$")


def load_reports(tag: str) -> dict[str, tuple[str, dict, dict]]:
    """task_id -> (run_name, report, usage); 本地+OSS 合并, 时间戳最新者胜。"""
    best: dict[str, tuple[str, dict, dict]] = {}
    for base in (LOCAL / tag, OSS / "reports" / tag):
        if not base.is_dir():
            continue
        for rd in sorted(base.iterdir()):
            m = TS_RE.match(rd.name)
            rp = rd / "report.json"
            if not m or not rp.exists():
                continue
            tid = m.group(1)
            try:
                r = json.loads(rp.read_text())
            except Exception:
                continue
            if tid not in best or rd.name > best[tid][0]:
                best[tid] = (rd.name, r, {})
    # usage.json 独立回填(可能只存在于另一份目录)
    for tid, (name, r, _) in best.items():
        for base in (LOCAL / tag, OSS / "reports" / tag):
            up = base / name / "usage.json"
            if up.exists():
                try:
                    best[tid] = (name, r, json.loads(up.read_text()))
                    break
                except Exception:
                    pass
    return best


def task_ids() -> list[str]:
    ids = []
    for p in sorted(ART.glob("questions/*/*.json")):
        if "gt_data" in p.parts:
            continue
        ids.append(p.stem)
    return ids


def group_of(tid: str) -> str:
    parts = tid.split("_")
    return "_".join(parts[:3]) if tid.startswith("SYN") else "_".join(parts[:2])


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "—"


def short_reason(fr: str) -> str:
    if "turn_budget" in fr:
        return "超轮数"
    if "result.json" in fr:
        return "无result"
    if "without_submit" in fr:
        return "未submit"
    if "extraction" in fr or "extract" in fr:
        return "提取失败"
    return (fr[:40] + "…") if len(fr) > 40 else (fr or "失败")


def main():
    all_ids = task_ids()
    main_ids = [t for t in all_ids if not t.startswith("SYN")]
    syn_ids = [t for t in all_ids if t.startswith("SYN")]
    groups_main = sorted({group_of(t) for t in main_ids})
    group_n = Counter(group_of(t) for t in main_ids)

    data = {tag: load_reports(tag) for tag, *_ in TAGS}

    # deepseek 合并口径: retry 覆盖首轮
    ds_merged = dict(data["deepseek-v4.1-flash-v1"])
    ds_merged.update(data["deepseek-v4.1-flash-v1-retry"])

    def stats(reports: dict, universe: list[str]):
        n = len(universe)
        scored, raws, gated, audits = [], [], [], 0
        fails = Counter()
        per_task = {}
        for tid in universe:
            ent = reports.get(tid)
            if ent is None:
                per_task[tid] = None
                fails["未运行/无报告"] += 1
                gated.append(0.0)
                raws.append(0.0)
                continue
            r = ent[1]
            s = r.get("total_score")
            raw = r.get("total_score_raw")
            per_task[tid] = r
            if isinstance(s, (int, float)):
                scored.append(s)
                gated.append(s)
                raws.append(raw if isinstance(raw, (int, float)) else s)
                if r.get("audit_passed"):
                    audits += 1
                if not r.get("audit_passed"):
                    fails["审计不过 (记0)"] += 1
            else:
                gated.append(0.0)
                raws.append(raw if isinstance(raw, (int, float)) else 0.0)
                fails[r.get("failure_reason", "未知失败") or "未知失败"] += 1
        return {
            "n": n, "n_report": sum(1 for t in universe if reports.get(t)),
            "n_scored": len(scored), "n_audit": audits,
            "zero_mean": sum(gated) / n if n else 0.0,
            "raw_mean": sum(raws) / n if n else 0.0,
            "scored_mean": sum(scored) / len(scored) if scored else None,
            "fails": fails, "per_task": per_task,
        }

    lines = []
    w = lines.append
    w("# DFT-Agent Bench 评测结果与评分汇总")
    w("")
    w(f"> 生成时间: 2026-12-08 · 数据快照: `/root/dft-bench/runs/` + `dft-agent-bench/reports/`(OSS) 中各 run 的 `report.json`")
    w("> 汇总脚本: `dft-agent-bench/scripts/make_summary_md.py`(可重跑刷新本文件)")
    w("")
    w("## 1. 评测设置与判分口径")
    w("")
    w(f"- **题集**: DFT-Agent Bench 预定义诊断切片 **{len(main_ids)} 题**(M1 简单晶体 / M2 复杂晶体 / M3 磁性体系;T1 变胞弛豫、T2 能带+DOS、T3 状态方程),另有自合成 **SYN {len(syn_ids)} 题** 用于教师轨迹采集与 SFT 学生评测(不与主榜混算)。")
    w("- **Solver**: `v1`(近裸 ReAct 基线,bash/write_file/read_file/submit 四工具,max_turns=100)为主;`v5_1`(工程化 agent,`--no-experience`)仅少量试点。")
    w("- **引擎**: Quantum ESPRESSO 7.5 + GBRV USPP PBE v1.5 赝势;GPU wrapper 每题 1–2 rank。")
    w("- **判分**: 逐字段容差打分 → `total_score_raw`;六项溯源审计(qe_invoked / job_done / paths_in_workdir / files_nonempty / qe_wallclock_ok / no_network_access)全过才生效,否则 `total_score` 强制记 0。")
    w("- **主榜口径(zero policy)**: 失败、未评分、审计不过的题一律按 **0 分** 计入均分(与论文冻结分析一致);同时给出 raw 均分与完赛题均分供诊断。")
    w("- **同题多次 run**: 以时间戳最新一次为准(断点续跑 / retry 覆盖旧结果)。")
    w("")

    # ---- 总览 ----
    w("## 2. 各模型总览(主榜 100 题,失败记 0)")
    w("")
    w("| 模型 / 实验 | Solver | 有报告 | 完赛评分 | 审计通过 | **主榜均分(记0)** | raw 均分 | 完赛题均分 | 状态 |")
    w("|---|---|---|---|---|---|---|---|---|")
    rows = [
        ("DeepSeek-V4.1-Flash(首轮+retry 合并)", "v1", stats(ds_merged, main_ids), "100/100 完成"),
        ("DeepSeek-V4.1-Flash(仅首轮)", "v1", stats(data["deepseek-v4.1-flash-v1"], main_ids), "100/100 完成"),
        ("Qwen3.8-27B", "v1", stats(data["qwen3.8-27b-v1"], main_ids), "进行中"),
        ("Qwen3.5-9B base (v1)", "v1", stats(data["qwen35-9b-v1"], main_ids), "已跑完(大量超轮数)"),
        ("Qwen3.5-9B base (v5.1 试点)", "v5.1", stats(data["qwen35-9b-v5_1"], main_ids), "仅 3 题试点"),
        ("GLM-5.3 / GLM-5.3-Flash", "v1", stats({}, main_ids), "已启动,0 完赛"),
    ]
    for name, solver, st, status in rows:
        w(f"| {name} | {solver} | {st['n_report']}/100 | {st['n_scored']} | {st['n_audit']} | **{fmt(st['zero_mean'])}** | {fmt(st['raw_mean'])} | {fmt(st['scored_mean'])} | {status} |")
    w("")
    w("SYN 合成题(23 题,单独口径):")
    w("")
    w("| 模型 | 有报告 | 完赛评分 | 主口径均分(记0) | 完赛题均分 | 用途 |")
    w("|---|---|---|---|---|---|")
    for tag, label, solver, backend, note in TAGS:
        if tag not in ("teacher-dsv4pro-v1", "qwen35-9b-dft-sft-v1", "qwen35-9b-dft-ep1-v1"):
            continue
        st = stats(data[tag], syn_ids)
        w(f"| {label} | {st['n_report']}/23 | {st['n_scored']} | {fmt(st['zero_mean'])} | {fmt(st['scored_mean'])} | {note} |")
    w("")

    # ---- 分组均分 ----
    w("## 3. 分组均分(主榜,失败记 0)")
    w("")
    hdr = "| 分组 | 题数 | " + " | ".join(n for n, *_ in rows[:5]) + " |"
    w(hdr)
    w("|---|---|" + "---|" * 5)
    for g in groups_main:
        ids = [t for t in main_ids if group_of(t) == g]
        cells = []
        for _, _, st, _ in rows[:5]:
            vals = []
            for t in ids:
                r = st["per_task"].get(t)
                vals.append(r.get("total_score") if r and isinstance(r.get("total_score"), (int, float)) else 0.0)
            cells.append(fmt(sum(vals) / len(vals)))
        w(f"| {g} | {group_n[g]} | " + " | ".join(cells) + " |")
    w("")

    # ---- 失败原因 ----
    w("## 4. 失败原因分布")
    w("")
    for name, _, st, _ in rows[:5]:
        if not st["fails"]:
            continue
        w(f"**{name}**:")
        w("")
        agg = Counter()
        for reason, cnt in st["fails"].items():
            key = reason if reason in ("未运行/无报告", "审计不过 (记0)") else short_reason(reason)
            agg[key] += cnt
        for reason, cnt in agg.most_common():
            w(f"- `{reason}` × {cnt}")
        w("")
    for tag in ("teacher-dsv4pro-v1", "qwen35-9b-dft-sft-v1", "qwen35-9b-dft-ep1-v1"):
        st = stats(data[tag], syn_ids)
        if st["fails"]:
            label = next(l for t, l, *_ in TAGS if t == tag)
            w(f"**{label}(SYN)**:")
            w("")
            agg = Counter()
            for reason, cnt in st["fails"].items():
                key = reason if reason in ("未运行/无报告", "审计不过 (记0)") else short_reason(reason)
                agg[key] += cnt
            for reason, cnt in agg.most_common():
                w(f"- `{reason}` × {cnt}")
            w("")

    # ---- token / 耗时 ----
    w("## 5. Token 用量与耗时(usage.json 留档部分)")
    w("")
    w("| 实验 | 有 usage 的题数 | 输入 tokens | 输出 tokens | LLM 轮数 | solver 墙钟合计 (h) |")
    w("|---|---|---|---|---|---|")
    for tag, label, *_ in TAGS:
        reps = data[tag]
        if not reps:
            continue
        n_u = tin = tout = turns = 0
        wall = 0.0
        for _, r, u in reps.values():
            if u:
                n_u += 1
                tin += u.get("input_tokens") or 0
                tout += u.get("output_tokens") or 0
                turns += u.get("llm_turns") or 0
            wall += r.get("solver_wall_clock_sec") or 0
        w(f"| {label} (`{tag}`) | {n_u} | {tin:,} | {tout:,} | {turns:,} | {wall/3600:.1f} |")
    w("")
    w("> 注: qwen 系列由 `batch_eval.py` 驱动,早期 run 未回写 usage.json,token 列为低估;墙钟合计为各题 `solver_wall_clock_sec` 之和(并行执行,非日历时长)。")
    w("")
    w("### 运行状态备注(截至本快照)")
    w("")
    w("- **Qwen3.8-27B**: 批跑推进到 61/100 后,12-08 19:19 起剩余任务全部以 `solver_exit_code=-9`(进程被 SIGKILL,疑似 OOM/被清理)秒退,无一完赛;需排查后重跑。")
    w("- **DeepSeek retry**: 40/40 已跑完(12-08 19:18),仍有 15 题失败(12 无result / 2 超轮数 / 1 未submit),多为 M3 磁性大体系。")
    w("- **GLM-5.3 / GLM-5.3-Flash**: 两次启动(12-07 20:12、12-08 10:58)均无任何完赛报告。")
    w("- **ep1 学生**: SYN 评测进行中,vLLM 8000–8003 当前在服 `qwen35-9b-dft-ep1`;SFT/ep1 学生大量 `无result`/`超轮数`,后训练效果尚未体现,需先排查 solver 崩溃再下结论。")
    w("")

    # ---- 教师 + SFT ----
    w("## 6. 教师轨迹采集与 SFT 后训练")
    w("")
    w("- **教师**: DeepSeek-V4-Pro + v1 solver,在 SYN 23 题上采集;只收 `score==1.0 且 audit_passed` 的轨迹。")
    idx = OSS / "teacher-trajectories/index.jsonl"
    n_traj = len(idx.read_text().splitlines()) if idx.exists() else 0
    w(f"- **入库轨迹**: {n_traj} 条(`teacher-trajectories/index.jsonl`);6 道 SYN_M1_T2 能带题 3 次尝试均未达 1.0,未入库(`missing.json`,best_score 0.65–0.87)。")
    w("- **SFT 数据**: `sft_dft/mix.jsonl` 17 条完整 episode(ms-swift messages 格式,含 4 工具 schema;剥离 thinking,`loss_scale=last_round+ignore_empty_think`);单条估计 8.2k–18.6k tokens,均值 13.6k。")
    w("- **训练**: Qwen3.5-9B + LoRA(r=8, α=32, all-linear),2 epochs,lr 5e-6,max_length 49152,bf16 + DeepSpeed ZeRO-3(CPU offload);4 步完成,loss 0.571 → 0.401。")
    w("- **产物**: `sft_dft/qwen35-9b-dft-sft`(LoRA/合并权重)与 `/root/models/qwen35-9b-dft-ep1`(epoch1 合并版,当前 vLLM 8000–8003 在服)。")
    w("")

    # ---- 冻结对比 ----
    w("## 7. 论文冻结对比(artifact,deepseek-v4-pro,v1 vs v5.1)")
    fz = ART / "results/frozen_matched_summary.json"
    if fz.exists():
        f = json.loads(fz.read_text())
        w("")
        w("同一 `deepseek-v4-pro` 模型、同一 100 题、v5.1 关闭经验检索、失败记 0、全部配对:")
        w("")
        w(f"- v1 均分 **{f['v1_frozen_mean']:.4f}**,v5.1(no-experience)均分 **{f['v5_1_no_experience_mean']:.4f}**")
        w(f"- 配对差 **+{f['paired_delta_mean']:.4f}**,95% 配对任务 bootstrap CI **[{f['paired_task_bootstrap_ci_95'][0]:.3f}, {f['paired_task_bootstrap_ci_95'][1]:.3f}]**({f['bootstrap_samples']:,} 次重采样,seed {f['bootstrap_seed']})")
        w(f"- 切片构成: {f['headroom_tasks']} 题有提升空间 + {f['saturated_controls']} 题饱和对照(预先定义的诊断切片,非随机抽样)")
        w("")

    # ---- 明细 ----
    w("## 8. 主榜逐题得分明细(official 分,失败记 0)")
    w("")
    w("`超轮数` = turn_budget_exceeded(max_turns=100);`无result` = solver 崩溃未产出 result.json;`未submit` = 对话结束但未提交;`提取失败` = 输出文件缺关键量。")
    w("")
    detail_cols = [
        ("DSv4.1F 合并", ds_merged),
        ("Qwen3.8-27B", data["qwen3.8-27b-v1"]),
        ("Qwen3.5-9B", data["qwen35-9b-v1"]),
    ]
    w("| 题目 | " + " | ".join(n for n, _ in detail_cols) + " |")
    w("|---|" + "---|" * len(detail_cols))
    for tid in main_ids:
        cells = []
        for _, reps in detail_cols:
            ent = reps.get(tid)
            if ent is None:
                cells.append("—")
                continue
            r = ent[1]
            s = r.get("total_score")
            raw = r.get("total_score_raw")
            if isinstance(s, (int, float)):
                mark = "" if r.get("audit_passed") else " ⛔"
                cells.append(f"{s:.3f}{mark}")
            else:
                cells.append(f"0 ({short_reason(r.get('failure_reason', ''))})")
        w(f"| {tid} | " + " | ".join(cells) + " |")
    w("")
    w("⛔ = 审计不过,raw 有分但 official 记 0。`—` = 该模型尚无此题报告。")
    w("")

    # ---- SYN 明细 ----
    w("## 9. SYN 合成题逐题得分(教师 / SFT / ep1)")
    w("")
    syn_cols = [
        ("教师 DSv4-Pro", data["teacher-dsv4pro-v1"]),
        ("SFT (LoRA)", data["qwen35-9b-dft-sft-v1"]),
        ("ep1 (merge)", data["qwen35-9b-dft-ep1-v1"]),
    ]
    w("| 题目 | " + " | ".join(n for n, _ in syn_cols) + " |")
    w("|---|" + "---|" * len(syn_cols))
    for tid in syn_ids:
        cells = []
        for _, reps in syn_cols:
            ent = reps.get(tid)
            if ent is None:
                cells.append("—")
                continue
            r = ent[1]
            s = r.get("total_score")
            if isinstance(s, (int, float)):
                cells.append(f"{s:.3f}" + ("" if r.get("audit_passed") else " ⛔"))
            else:
                cells.append(f"0 ({short_reason(r.get('failure_reason', ''))})")
        w(f"| {tid} | " + " | ".join(cells) + " |")
    w("")

    # ---- 文件索引 ----
    w("## 10. 结果文件索引")
    w("")
    w("| 内容 | 路径 |")
    w("|---|---|")
    w("| 各模型逐题报告/轨迹/用量(OSS 留档) | `dft-agent-bench/reports/<tag>/<ts>_<task>/{report.json, usage.json, transcript.json, bash.log}` |")
    w("| 本地最新 run(含 workdir 与 QE 输出) | `/root/dft-bench/runs/<tag>/` |")
    w("| 批量驱动与汇总 | `run_batch.py`(API 模型)、`/root/dft-bench/batch_eval.py`(本地 vLLM)、`rescore_run.py`(评分崩溃重评) |")
    w("| 论文冻结分数与分析 | `artifact/results/frozen_matched_scores.csv`、`frozen_matched_summary.json`、`artifact/analysis/frozen_matched.py` |")
    w("| 题目定义(100 主榜 + 23 SYN) | `artifact/questions/`、`synth-tasks/` |")
    w("| 教师轨迹与 SFT 数据 | `teacher-trajectories/`(17 条 + missing.json)、`sft_dft/mix.jsonl`、`sft_dft/stats.json` |")
    w("| SFT 训练日志与权重 | `sft_dft/logs/train.log`、`sft_dft/qwen35-9b-dft-sft/`、`/root/models/qwen35-9b-dft-ep1` |")
    w("| 判分/审计实现 | `artifact/harness/lib/{scoring.py, audit.py, evaluator.py}`、`artifact/harness/run.py` |")
    w("")

    # ---- 后续方向 ----
    w("## 11. 后续方向:9B 后训练路线与数据需求")
    w("")
    w("> 详细方案见 `docs/实习生学习手册-DFT基础与9B后训练.md` §4–5;本节是结合当前评测快照的执行版。")
    w("> 配套教学材料: `docs/轨迹案例精讲-实习生讲解.md`(5 个真实轨迹案例:满分模板 / 同题 9B 对照 / 超轮数死循环 / 审计归零 / 磁性恢复闭环)。")
    w("")
    w("### 11.1 为什么要后训练(本次评测给出的证据)")
    w("")
    w("- **9B base 不是\"不会做\",是\"走不完\"**: 100 题里 92 题耗尽 100 轮预算,仅 4 题完赛(均分 0.40);而 DeepSeek-V4.1-Flash 同一 v1 scaffold 完赛题均分 0.79。差距集中在长程稳定性、QE 协议知识与错误恢复效率——正是蒸馏/RL 最能压缩的部分。")
    w("- **scaffold 增益已被论文冻结对比证实**: 同模型 v1→v5.1 +0.170(CI [0.108, 0.234])。策略是 **scaffold 承担确定性知识(模板/lint/验证 gate),9B 只学决策与恢复**。")
    w("- **教师-学生差距即蒸馏空间**: SYN 上教师 0.90 vs 学生 ~0.05;但当前学生失败多为 solver 崩溃/超轮数,**先修基础设施,再谈训练效果**。")
    w("- **RL 边界预期**: RLVR 主要是\"锐化\"(提 pass@1),base 全错的格子必须先 SFT 扩界;长时间 RL + KL 控制 + reference 重置(ProRL 配方)才可能真正扩界。")
    w("")
    w("### 11.2 训练路线(Stage 0–5,含当前状态)")
    w("")
    w("| Stage | 内容 | 状态 | 关键动作 |")
    w("|---|---|---|---|")
    w("| 0 教师轨迹采集 | 强模型跑题留档完整轨迹 | **已就绪但量不足**(17 条) | 教师换/加 DSv4.1-Flash(合并 0.65)与 v5.1 scaffold 扩池;T2 能带题 6 道 3 试未见 1.0,放宽到 ≥0.9 或换 v5.1 采 |")
    w("| 1 能力边界诊断 | pass@k 测量,分配训练预算 | **计划,优先做** | base 在 v1/v5.1 下每题采样 8–16 次(升温);pass@8 高→RL 收割区,pass@8≈0→必须先蒸馏 |")
    w("| 2 SFT 冷启动 | 蒸馏教师轨迹 | **首轮已跑通,需扩数据** | 当前 17 条/2ep/4 步远不够;扩到数百 episode 后全参或高 rank LoRA;课程 M1 T1/T3→T2→M3 |")
    w("| 3 RL(GRPO) | bench harness 即现成环境 | 计划 | 三层 reward:gated rubric 主分 + 效率 shaping(轮数/token/墙钟)+ 格式契约;审计 gate 硬归零防 hacking;QE 分钟级 rollout 用并行+命令缓存(CacheRL)控成本;先训 M1 短管线 |")
    w("| 4 评测协议 | 冻结切片重复评测 | **已就绪** | 100 题固定、关检索、每题 ≥3 重复(单次 std≈0.15);报 gated mean + 配对 bootstrap CI;对照臂 base/SFT-only/SFT+RL/教师/v5.1 分开归因 |")
    w("| 5 迭代消融 | 按诊断分配预算 | 计划 | 消融数据量/课程/masking/效率权重/缓存保真;每轮重测 pass@k,看解空间扩没扩,不只看 pass@1 |")
    w("")
    w("### 11.3 需要什么样的数据")
    w("")
    w("**A. SFT 蒸馏数据(当前主缺口)**")
    w("")
    w("| 维度 | 要求 | 现状与缺口 |")
    w("|---|---|---|")
    w("| 形态 | 完整多轮 tool-calling episode:system(v1 原版)+ task prompt + assistant 工具调用 + 环境返回,与 vLLM `qwen3_xml` 模板对齐 | `sft_dft/mix.jsonl` 已打通(ms-swift messages + tools 列) |")
    w("| 质量门槛 | `audit_passed` 一票否决 + 高分(≥0.9)+ 高效(轮数/token 少,usage.json 排序)| 当前只收 1.0,导致 T2 全缺 |")
    w("| 行为覆盖 | **优先保留含恢复行为的轨迹**(SCF 不收敛→诊断→改 occupations/mixing/ecut→成功);这是裸模型最缺的行为 | 17 条均为 T1/T3 一次性满分轨迹,未定向筛选/采集恢复行为样本 |")
    w("| 任务覆盖 | 按格子配平:T1/T3 模板化各 ~20–30 条即可;**T2 bands+DOS 是当前 0 条,最急**;M3 磁性/DFT+U 判断类需教师+scaffold 联合采 | SYN 23 题只覆盖 T1/T3,T2 6 题未入库 |")
    w("| 规模 | 首轮验证 17 条已见 loss 下降;正式冷启动目标 **300–1000 条 episode**(每题多材料变体 + 多教师),单条 8k–19k tokens | 差 1–2 个数量级 |")
    w("| 扩量手段 | ① synth-tasks 生成器换材料批量造题(`gen_t1/t2/t3.py`);② 多教师(DSv4-Pro / DSv4.1-Flash / v5.1)同题多解;③ 给轨迹补推理链(hybrid thinking,学\"为什么\") | 生成器已就绪,SYN 仅 23 题,可扩到数百 |")
    w("| 训练细节 | **环境 token 全部 mask**(bash/QE 输出不算 loss,Search-R1 做法),只训 assistant 决策;难度匹配当前能力,过难样本硬灌会伤性能 | 转换脚本已支持剥离 thinking / per-turn 切分 |")
    w("")
    w("**B. RL 数据 / 环境(Stage 3 用)**")
    w("")
    w("- **题目池**(不是标注数据):带 ground truth + rubric 的 task JSON,数百道、按 pass@k 诊断筛\"有梯度信号\"的题(组内非全对/全错);")
    w("- **可验证 reward**:harness 的 gated score 天然分级可验证;效率项来自 usage.json;审计不过硬归零;")
    w("- **rollout 基建**:并行 QE 环境 + 命令/输出缓存 + 断点续跑,先在分钟级 M1 题上训,T3/M3 后期上;")
    w("- **防泄漏**:训练用 SYN/变体题,评测用冻结 100 题;bench 材料多来自 MP,结论限定\"该 harness 下的工作流表现\"。")
    w("")
    w("**C. 评测数据(已有,保持冻结)**")
    w("")
    w("- 100 题诊断切片 + `frozen_matched.py` 配对 bootstrap;每题 ≥3 重复;SYN 题只进训练侧,永不进主榜。")
    w("")
    w("### 11.4 近期执行清单(按优先级)")
    w("")
    w("1. **修基础设施**:排查 SFT/ep1 学生与 Qwen3.8-27B 的 solver SIGKILL/崩溃(疑 OOM),否则一切训练结论无效;")
    w("2. **扩教师池**:DSv4.1-Flash + v5.1 在 SYN 扩量题上采 T2 与恢复行为轨迹,入库门槛 ≥0.9 + audit;")
    w("3. **扩 SYN 题集**:生成器换材料扩到 100–300 题,覆盖 T2/M3;")
    w("4. **pass@k 诊断**:base vs SFT-ep1 每题 8 次,确定 RL 收割区与蒸馏区;")
    w("5. **第二轮 SFT**:数百 episode、课程学习、验证 masking;重测 pass@k 与 SYN 均分;")
    w("6. **GRPO 试点**:M1 短管线 + gated reward + 效率 shaping,veRL/AReaL 起步。")
    w("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
