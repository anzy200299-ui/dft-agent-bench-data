# DFT-Agent Bench 评测数据仓库

9B 计算化学 agent 后训练项目的**全部评测数据**:逐题报告、完整 LLM 轨迹、审计 flag、token 用量、SFT 训练数据与配置。配套汇报见 [`REPORT.md`](REPORT.md)(中文)。

## 快速导航

| 内容 | 路径 |
|---|---|
| 项目汇报(结论+决策依据) | [`REPORT.md`](REPORT.md) / [`项目汇报.md`](项目汇报.md) |
| 评测结果汇总(100 题逐题明细表) | [`评测结果汇总.md`](评测结果汇总.md) |
| 实习生手册 / 五案例轨迹精讲 / 云文档版 | [`docs/`](docs/) |
| 逐题报告+轨迹+用量(9 个实验) | [`reports/`](reports/) |
| 题目定义(100 主榜 + 23 SYN)+ GT | [`artifact/questions/`](artifact/questions/)、[`synth-tasks/`](synth-tasks/) |
| 判分/审计/solver 冻结代码 | [`artifact/harness/`](artifact/harness/)、[`artifact/solvers/`](artifact/solvers/) |
| 论文冻结对比分数与分析 | [`artifact/results/`](artifact/results/)、[`artifact/analysis/`](artifact/analysis/) |
| 教师满分轨迹(17 条) | [`teacher-trajectories/`](teacher-trajectories/) |
| SFT 数据 / 训练配置 / 日志 | [`sft_dft/`](sft_dft/)、[`training/`](training/) |
| 汇总/转换/轨迹渲染脚本 | [`scripts/`](scripts/)、`run_batch.py`、`rescore_run.py` |

## reports/ 结构

```
reports/<tag>/<timestamp>_<task_id>/
├── report.json      # 分数、逐字段分、审计 flag、提取字段、agent notes
├── usage.json       # input/output tokens、LLM 轮数、LLM 墙钟(部分 run)
├── transcript.json  # LLM 逐轮完整轨迹(text + tool_use + usage)
├── bash.log         # 每条 shell 命令与输出(带时间戳)
└── solver_stderr.log # solver 崩溃时的 stderr(仅失败 run,崩溃根因诊断用)
reports/<tag>/summary.json / progress.jsonl   # 批跑汇总与逐题进度
```

实验 tag:

| tag | 模型 | solver | 说明 |
|---|---|---|---|
| `deepseek-v4.1-flash-v1` | DeepSeek-V4.1-Flash | v1 | 主榜 100 题首轮 |
| `deepseek-v4.1-flash-v1-retry` | 同上 | v1 | 40 题基础设施失败重跑 |
| `qwen3.8-27b-v1` | Qwen3.8-27B | v1 | 主榜,后段 SIGKILL 故障(见汇报 §3.3) |
| `qwen35-9b-v1` | Qwen3.5-9B base | v1 | 主榜 100 题 |
| `qwen35-9b-v5_1` | Qwen3.5-9B base | v5.1 | 3 题试点 |
| `qwen35-9b-dft-sft-v1` | 9B SFT(LoRA) | v1 | SYN 学生评测 |
| `qwen35-9b-dft-ep1-v1` | 9B SFT epoch1 合并 | v1 | SYN 学生评测 |
| `teacher-dsv4pro-v1` | DeepSeek-V4-Pro | v1 | SYN 教师轨迹采集 |
| `pilot-dsv41flash` | DeepSeek-V4.1-Flash | v1 | 冒烟 1 题 |

同题多次 run 以时间戳最新为准;主榜口径失败/未评分/审计不过记 0。

## 判分口径(两层)

1. 数值 rubric:相对误差 ≤0.3·tol 满分,线性衰减至 tol 硬归零,逐字段加权;
2. 溯源审计:`qe_invoked / job_done / qe_wallclock_ok / no_network_access` 任一不过 → 总分 0。

复现分析:

```bash
python3 artifact/analysis/frozen_matched.py summarize \
  --scores artifact/results/frozen_matched_scores.csv --samples 100000 --seed 20260817
# v1 0.706 / v5.1 0.876 / 配对差 +0.170, 95% CI [0.108, 0.234]
```

渲染任意轨迹:

```bash
python3 scripts/dump_traj.py reports/deepseek-v4.1-flash-v1/2026-12-07T12-12-12Z_M1_T1_Si_vc_relax --chars 300
```

## 未包含的内容(体积/许可)

- QE 运行 workdir(输出文件、tmp 目录,13 GB+):轨迹与 bash.log 已含全部命令与关键输出;
- GBRV USPP PBE v1.5 赝势二进制(38 MB):上游公开,见 `artifact/pseudos/` 内下载脚本与校验和;
- 模型权重(18 GB):Qwen3.5-9B 上游公开;SFT LoRA/合并权重如需请提 issue;
- API 密钥与私网端点:从未包含;provider 配置仅含环境变量名(`key_env`)。

## 许可与引用

- 代码与数据:MIT(见 LICENSE);
- 赝势与题目初始结构来自公开库(GBRV / Materials Project),遵循其原始许可;
- benchmark 方法论引用:DFT-Agent Bench, arXiv:2611.10629。

## 安全说明

上传前对全量文件做过密钥扫描(API key / token / 私网凭证),无泄漏。若发现任何敏感信息请提 issue,我们会立即重写历史。
