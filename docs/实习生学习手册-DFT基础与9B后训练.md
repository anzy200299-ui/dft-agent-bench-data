# DFT-Agent 后训练项目：实习生学习手册

> **适用对象**：刚进组、有 ML/CS 背景但不熟悉 DFT 的实习生
> **项目目标**：通过 SFT 蒸馏 + 强化学习后训练，把 **Qwen3.5-9B** 在 **DFT-Agent Bench**（Quantum ESPRESSO 自主计算 agent 基准）上的能力抬到接近 frontier 大模型的水平
> **更新日期**：2026-12-08
> **阅读方式**：第 1–3 章是基础知识（预计 3–5 天），第 4–6 章是项目与代码实操（预计 2–3 天），第 7–8 章是后训练方法论（边做边读）。第 9 章书单按分工选读。

---

## 1. DFT 基础知识：一小时概念版

### 1.1 DFT 在算什么

固体材料的性质（晶格常数、能带、弹性、磁性……）原则上由多电子薛定谔方程决定，但直接求解的代价随电子数指数增长。**密度泛函理论（DFT）** 换了个思路：

- **Hohenberg–Kohn 定理（1964）**：基态的一切性质由电子密度 \(n(\mathbf{r})\) 唯一决定——不需要 3N 维的多体波函数，只需要 3 维的密度；
- **Kohn–Sham 方程（1965）**：把相互作用电子体系映射为"在有效势场中运动的无相互作用电子"，得到一组单电子方程，自洽迭代求解：

\[
\left[-\frac{1}{2}\nabla^2 + V_{\text{ext}} + V_{\text{H}}[n] + V_{\text{xc}}[n]\right]\psi_i = \varepsilon_i \psi_i
\]

其中 \(V_{\text{xc}}\)（交换关联势）是唯一需要近似的地方。**我们全部任务用 PBE 泛函**（一种 GGA 近似）。Kohn 因此获 1998 年诺贝尔化学奖，他的诺贝尔演讲是最好的单篇入门（见第 9 章）。

**给 ML 同学的类比**：SCF 自洽迭代 ≈ 一个不动点迭代 \(n_{k+1} = F(n_k)\)，`conv_thr` 就是收敛判据，`mixing_beta` 就是步长/阻尼。不收敛 ≈ 优化发散，处理方式（换步长、换算法、给更好的初值）也类似。

### 1.2 平面波基组与三个核心数值参数

周期性固体中，波函数按 Bloch 定理展开为平面波。三个数值参数决定"算得准不准"：

| 参数 | QE 里的名字 | 含义 | 不收敛的后果 |
|---|---|---|---|
| 平面波截断能 | `ecutwfc`（Ry） | 基组大小，越大越准越贵 | 能量/应力系统性偏差 |
| 电荷密度截断 | `ecutrho`（Ry） | 密度网格分辨率；超软赝势要求 ≈ 8–12× ecutwfc | 力和应力出错 |
| k 点网格 | `K_POINTS automatic n1 n2 n3` | 布里渊区积分采样密度；金属需要更密 + smearing | 能量振荡、金属体系尤甚 |

**收敛测试**是 DFT 的第一纪律：任何"生产计算"之前，先扫 ecutwfc 和 k 网格，确认目标量（能量差、压强）变化小于阈值。我们的 ground truth 就是这么做来的（ΔE < 0.05 meV/atom，ΔP < 0.5 kbar，见任务 JSON 的 `convergence_evidence` 字段）。

### 1.3 赝势（pseudopotential）

芯电子不参与成键但让平面波展开极其昂贵。赝势把"原子核 + 芯电子"打包成一个有效势，只显式处理价电子。

- 我们用 **GBRV 超软赝势库 v1.5（PBE）**：开源、全元素统一 40 Ry 低截断、对应力/vc-relax 特别可靠（这是它被高通量 DFT 选中的原因，原始论文见第 9 章）；
- 赝势文件是 `.upf` 格式，放在 `artifact/pseudos/GBRV_USPP_PBE_v1.5/`，harness 会软链进每个 workdir 的 `pseudos/`；
- **注意**：赝势选错元素文件、价电子数配置错，是 agent 常见失败模式之一。

### 1.4 SCF、结构弛豫、vc-relax

- **SCF（自洽场）**：固定原子位置和晶胞，迭代电子密度到收敛，得到总能量、力、应力；
- **relax（离子弛豫）**：外层再套一个优化循环，按力移动原子（BFGS 算法），直到力小于阈值；
- **vc-relax（变胞弛豫）**：同时优化原子位置**和晶胞形状/体积**，直到力 + 应力都收敛（`tstress=.true.`, `press_conv_thr`）。这是我们的 **T1 任务**。

一个真实输入文件（NaCl T1，教师模型 deepseek-v4.1-flash 写的，最终满分）：

```text
&CONTROL
  calculation  = 'vc-relax'
  prefix       = 'nacl'
  outdir       = './tmp'
  pseudo_dir   = './pseudos'
  tstress      = .true.
  tprnfor      = .true.
/
&SYSTEM
  ibrav = 0, nat = 2, ntyp = 2
  ecutwfc = 60.0, ecutrho = 480.0
  occupations = 'fixed'
/
&ELECTRONS
  conv_thr = 1.0d-10
  mixing_beta = 0.7
/
&IONS
  ion_dynamics = 'bfgs'
/
&CELL
  cell_dynamics  = 'bfgs'
  press_conv_thr = 0.5
/
ATOMIC_SPECIES
  Na  22.98977  Na.upf
  Cl  35.453    Cl.upf
CELL_PARAMETERS angstrom
  ...（初始晶格，来自 Materials Project）
ATOMIC_POSITIONS crystal
  Na  0.0 0.0 0.0
  Cl  0.5 0.5 0.5
K_POINTS automatic
  8 8 8 0 0 0
```

要点：NaCl 是绝缘体所以 `occupations='fixed'`；金属则必须用 `occupations='smearing'`（否则 SCF 很难收敛）——这是**按材料类型选参数**的最典型例子，也是模型需要学会的领域决策。

### 1.5 我们的四条 pipeline（bench 的 T1–T4）

| 任务 | 流程 | 输出量 | 物理意义 |
|---|---|---|---|
| **T1 vc-relax** | 一次变胞弛豫 | 晶格常数 a/b/c、角度、空间群 | 平衡几何结构 |
| **T2 bands+DOS** | SCF → NSCF（能带路径）→ NSCF（密网格 DOS） | 能带结构、态密度曲线 | 电子结构：金属/半导体/绝缘体、带隙 |
| **T3 EOS** | 在 7 个不同体积下做 SCF，拟合 Birch–Murnaghan 状态方程 | 平衡体积 V₀、体弹模量 B₀ | 材料"多硬"（抗压能力） |
| **T4 elastic** | 先弛豫参考结构，再施加一组有限应变、各算应力，拟合 Cij | 6×6 弹性张量 | 完整的力学响应； hardest 任务 |

补充概念：
- **NSCF**：固定 SCF 收敛好的电荷密度，只在新的 k 点上求本征值（便宜）。能带要沿高对称路径（金属的 band path 协议是 T2 的主要难点），DOS 要密网格；
- **Birch–Murnaghan**：E(V) 曲线的解析拟合式，V₀ 是极小点、B₀ 联系曲率；
- **应力符号约定**：QE 输出的压强/应力符号与应变方向的约定容易搞反——bench 论文里 deepseek-v4-pro 裸 agent 在 T4 上就是"数值全对、符号全反"，得分 0.18。这类**约定性错误**是蒸馏一次就能修好的。

### 1.6 磁性与 DFT+U（M3 tier）

过渡金属氧化物（CoO、Cr₂O₃ 等）的 d 电子强关联：
- 需要**自旋极化**计算（`nspin=2` + `starting_magnetization`），且要指定铁磁/反铁磁初猜；
- PBE 常把这类材料算成金属（实际是绝缘体），需要 **DFT+U**（`Hubbard_U`）修正；
- 磁序初猜错误会收敛到亚稳态。这是"物理判断"而非"流程执行"，是当前所有 agent（包括 frontier）最弱的地方。

### 1.7 怎么判断"算对了"：verification vs validation

- **Verification（数值验证）**：结果是否收敛、不同代码/赝势是否一致——我们 bench 考的全是这个。社区基准：Lejaeghere 2016（Δ-factor，71 单质）、Bosoni 2024（960 EOS，全周期表）；
- **Validation（实验验证）**：和真实实验符不符——PBE 带隙偏小 ~30–50% 是泛函固有误差，**不是 agent 的错**，bench 的 ground truth 也是 PBE 算的，所以不考这个。

分清这两者对设计 reward 至关重要：**我们奖励"忠实地执行收敛的 PBE 计算"，不奖励"猜中实验值"**。

---

## 2. 我们的 Benchmark：DFT-Agent Bench

> 论文：*DFT-Agent Bench: Scaffold Effects and Execution Provenance in Autonomous DFT*（arXiv:2611.10629，组内在投 AI4Mat-NeurIPS 2026）

### 2.1 任务空间：两条正交轴

**任务 = 材料难度 tier × 管线长度 T**：

- **M1**：单质 + 二元简单固体（fcc/bcc/hcp 金属、金刚石、闪锌矿、岩盐），如 Si、NaCl、GaAs、Ag；
- **M2**：大晶胞氧化物/复杂化合物（钙钛矿、方钴矿等）；
- **M3**（探索性）：磁性 d 电子体系，需要自旋极化 + 磁序指定；
- **T1–T4**：见 1.5 节，管线长度递增。

发布集 245 个唯一任务 ID（M1+M2 × T1–T4）；我们日常跑的是 **100 题诊断切片**（73 题有提升空间 + 27 题饱和对照，非随机抽样）。任务 JSON 在 `artifact/questions/<tier_task>/<task_id>.json`。

### 2.2 任务 JSON 里有什么

以 `M1_T1_NaCl_vc_relax.json` 为例：

- `material`：化学式、空间群、**初始结构**（来自 Materials Project mp-22862）、赝势文件名；
- `task`：类型 + 是否允许联网（全部 `network_allowed: false`）；
- `ground_truth`：每个待评字段的参考值 + 容差（来自我们自己收敛的 QE 运行，两轮收敛扫描证据在 `convergence_evidence`）；
- `scoring`：字段权重与聚合方式（如 T1：a/b/c 各 0.2，角度各 0.05，空间群 0.25）；
- `evaluator`：从哪个输出文件、用什么方法提取字段（如 pymatgen SpacegroupAnalyzer）。

### 2.3 评分：分级 rubric + provenance 审计（两层）

**第一层：数值 rubric**（`harness/lib/scoring.py`）。2026-06 专家复核后收紧的分级曲线，对相对误差 err 和容差 tol：

```text
err ≤ 0.3·tol        → 满分 1.0
0.3·tol < err < tol  → 线性衰减
err ≥ tol            → 0 分（硬归零）
```

不同任务用不同误差度量：标量用相对误差；Cij 用特征值相对误差；EOS/应力-应变曲线用 RMSE；空间群等符号量用 exact 匹配。

**第二层：provenance 审计**（`harness/lib/audit.py`），四个 gating flag，**任一失败总分直接归零**：

| flag | 检查什么 |
|---|---|
| `qe_invoked` | QE 二进制真的运行过 |
| `job_done` | 方法论网格的**每个点**都有 QE 的 `JOB DONE` 完成标记 |
| `qe_wallclock_ok` | 墙钟时间物理上合理（防止没真算） |
| `no_network_access` | 无网络外联 |

为什么需要它：7 点 EOS 只真算 3 个点也可能数值达标；历史池里 ~1.6% 的 run 数值分 ≥0.85 却被审计抓出执行不完整。**对后训练的含义：reward 必须同时挂这两层，否则模型会学会 reward hacking（编数字、跳过计算）。**

### 2.4 两个参考 solver（scaffold）

| | v1（裸基线） | v5.1（工程化旗舰） |
|---|---|---|
| 循环 | 近裸 ReAct | 分层多 agent（strategist/executor/verifier/收敛子 agent） |
| 工具 | `bash`、`write_file`/`read_file`、`submit` 四个通用工具 | + 结构化 QE 工具、输入 lint、输出解析、验证 gate、领域 skills |
| 预算 | 100 轮 / 16384 输出 tokens / 7200 s | 同 harness 合同（默认 60 轮） |
| 经验库 | 无 | experience store（主对比中关闭 `--no-experience`） |

论文核心结论（也是我们后训练的出发点）：
1. **scaffold 只在基线弱的格子有效**：bands+DOS +0.08/+0.11，M3 vc-relax +0.17；vc-relax/EOS 基线已 ~0.95+，无提升空间；
2. **T4 弹性是模型依赖的**：deepseek 裸基线应力符号错误 0.18→0.40，opus 裸基线本来就对（0.62，scaffold 无增益）；
3. 冻结 100 题对照：v1 0.706 → v5.1 0.876（+0.170，95% CI [0.108, 0.234]）；
4. 单次 run 噪声大（组内 std ~0.15），**逐任务结论需要 ≥3 次重复**；
5. 最难的格子（弹性 0.40–0.62、M3 bands+DOS ~0.7）任何组合都没突破。

**解读**：大量"能力"其实是 scaffold 里的确定性协议知识。我们后训练的本质 = **把这些协议知识和高效执行行为蒸馏进 9B 的参数里，再用 RL 锐化**。

---

## 3. 仓库与实操：跑通第一个任务

### 3.1 目录结构

```text
/mnt/oss/yza/chem-cal/dft-agent-bench/     ← OSS 工作区（留档、脚本）
├── env.sh                  # source 后进入本地评测环境
├── serve_qwen35.sh         # 启动本地 vLLM (Qwen3.5-9B)
├── providers-local.yaml    # solver 路由到本地 vLLM 的 provider 配置
├── run_task.sh             # 跑单题（qwen3.5-9b）
├── run_batch.py            # 批量评测（API 模型），断点续跑 + 实时汇总
├── rescore_run.py          # 评分阶段崩溃后重评分（不重跑 QE）
├── artifact/               # bench 只读副本：questions/harness/solvers/pseudos
└── reports/<tag>/<ts>_<task_id>/
    ├── report.json         # 分数、审计 flag、提取字段、notes
    ├── usage.json          # token / LLM 轮数 / LLM 墙钟
    ├── transcript.json     # LLM 逐轮完整轨迹（后训练的原料！）
    └── bash.log            # 每条命令与输出（带时间戳）

/root/dft-bench/            ← 本地盘运行副本（OSS 不支持 symlink，workdir 需要软链赝势）
/root/models/Qwen3.5-9B     ← 本地模型权重
/root/envs/bench            ← solver/harness Python 环境（pymatgen、seekpath、openai SDK）
/root/envs/vllm             ← vLLM 服务环境
```

### 3.2 三步跑通

```bash
# ① 启动本地模型服务（GPU 1；GPU 0 被其他任务占用）
bash /mnt/oss/yza/chem-cal/dft-agent-bench/serve_qwen35.sh
# vLLM: qwen3.5-9b @ 127.0.0.1:8000, max-model-len 131072,
#       --enable-auto-tool-choice --tool-call-parser qwen3_xml

# ② 跑一个任务（默认 v1 solver, 7200s 超时）
bash /mnt/oss/yza/chem-cal/dft-agent-bench/run_task.sh M1_T1_NaCl_vc_relax
# 或 v5.1 scaffold:
bash /mnt/oss/yza/chem-cal/dft-agent-bench/run_task.sh M1_T1_NaCl_vc_relax v5_1

# ③ 看结果
# runs 目录: /root/dft-bench/runs/qwen35-9b-v1/<ts>_M1_T1_NaCl_vc_relax/
# report.json 自动同步回 OSS reports/qwen35-9b-v1/
```

批量评测（教师模型走 API）：

```bash
python run_batch.py --model deepseek-v4.1-flash --solver v1 \
    --parallel 6 --timeout 5400 --tag pilot
# 断点续跑: reports 里已有 report.json 的任务自动跳过
# 进度: runs/<tag>/progress.jsonl + summary.json 实时刷新
```

### 3.3 环境要点（踩坑记录）

- QE 7.5 **CPU 版**，wrapper 在 `/root/dft-bench/qe-bin`（处理 root 下 OpenMPI）；
- **`QE_MPI_NP` 默认 4**：机器同时跑评测/训练，不限 rank 时 mpirun 绑满 64 核会把 load 打到 130+。需要更多核时外部覆盖；
- 赝势由 harness 自动软链进 workdir，`PSEUDO_DIR` 指向 GBRV v1.5；
- 评分崩了不用重跑 QE：`python rescore_run.py <run_dir>` 复用 result.json 重评分。

### 3.4 读懂一条轨迹（必做练习）

打开 `reports/deepseek-v4.1-flash-v1/2026-12-07T12-12-12Z_M1_T1_NaCl_vc_relax/`：

1. `transcript.json`：每轮一个对象，含 `stop_reason`、`content`（tool_use：`bash`/`write_file`/`submit`）、`usage`（input/output tokens）、`llm_wall_ms`。这条满分轨迹只有 7 轮左右：探查环境 → 查赝势 → 写输入 → 跑 pw.x → 验证（力、应力、k 网格独立性检查）→ 提交；
2. `report.json`：`extracted_fields`（a=b=c=4.0324 Å，空间群 225）、`per_field_scores` 全 1.0、`audit_flags` 全 true、`notes` 里 agent 自述的验证过程；
3. 对照 1.4 节的输入文件逐参数理解，再看 `bash.log` 里 QE 输出的收敛轨迹。

**练习**：再挑一条失败轨迹（`summary.json` 里 `s: null` 的超时任务），对比它多绕了哪些路。这就是后训练要压缩的行为。

---

## 4. 为什么要后训练 9B：能力上限的证据

### 4.1 现状数据（deepseek-v4.1-flash @ v1，100 题）

- official_mean **0.44**，但 valid_mean（只算成功提交的）**0.77**；
- 43 个失败里 **40 个是 90 分钟超时**，2 个轮数耗尽，1 个没提交；
- 结论：**小模型当前主要输在效率（绕路、低效恢复），不是不会做**。效率恰恰是后训练最擅长压缩的。

### 4.2 原理层面：9B 的天花板在哪

- **知识容量不是瓶颈**：~2 bit/参数（Allen-Zhu & Li），9B ≈ 18B bits，装下整个 QE 领域知识绰绰有余；
- **硬约束是推理深度与长程稳定性**：多步误差累积、长轨迹"迷失"、分布外物理情形的组合泛化；
- **RL 默认是"锐化"不是"扩界"**：RLVR 提升 pass@1 但 pass@256 可能低于 base（Limit of RLVR）；机制是 winner-take-all（Reasoning Boundary Paradox）；base 太弱时 label-free RL 直接崩（You Need Reasoning to Learn Reasoning）；
- **但有条件突破**：ProRL（NVIDIA）证明长时间 RL + KL 控制 + reference 重置可以真正扩界，且 **base 越弱的领域扩界越多**；
- **蒸馏不受 RLVR 边界约束**：SFT 能把教师会而 base 不会的行为直接搬进参数。

### 4.3 对 bench 各格子的预期（工作假设，待实验验证）

| 格子 | 预期上限 | 依据 |
|---|---|---|
| M1/M2 T1、T3 | 0.95+ / ~0.9 | 短管线、模板化，flash 裸跑已满分 |
| T2 bands+DOS | 0.85–0.9 | 缺的是协议知识，可蒸馏 |
| T4 elastic | 0.5–0.7 | 长管线 + 约定错误；蒸馏高效轨迹 + 一次学会符号约定 |
| M3 物理判断类 | 明显差距 | frontier + scaffold 也近零分（CoO/Cr₂O₃ 案例） |

**核心策略：scaffold 承担确定性知识，模型承担决策与恢复。** 保留结构化工具/lint/验证 gate，9B 只学"何时调用什么 + 出错怎么诊断"。

---

## 5. 后训练全流程（Pipeline）

> 状态标注：【已就绪】= 仓库里已有；【进行中】；【计划】= 方案已定未实施。

### Stage 0：教师轨迹采集【已就绪】

用强模型在 bench 上跑题，留档完整轨迹：

- 教师：deepseek-v4.1-flash / deepseek-v4-pro / claude-opus-4-8（API），solver v1 和 v5.1 都跑；
- 产物：`reports/<tag>/` 下的 transcript.json + bash.log + report.json + usage.json；
- **筛选标准**（清洗时用）：
  1. `audit_passed == true`（执行契约完整，一票否决）；
  2. `total_score` 高（如 ≥0.9）；
  3. 效率好：LLM 轮数少、token 少、无冗余重跑（usage.json 可直接排序）；
  4. 轨迹里含**有价值的恢复行为**（收敛失败 → 诊断 → 改参数 → 成功）的优先保留——这是裸模型最缺、scaffold 增益最大的行为。

### Stage 1：能力边界诊断（pass@k 测量）【计划，优先做】

训练前先知道"哪里有的赚"：

- 候选 base：Qwen3.5-9B，在 v1 / v5.1 两种 scaffold 下，每题采样 8–16 次（温度调高）；
- 画每个 task-type 的 pass@1 vs pass@8：
  - **pass@8 高、pass@1 低** → RL 可收割区（锐化）；
  - **pass@8 ≈ 0** → RL 无梯度信号，必须先 SFT 蒸馏；
  - **pass@1 已高** → 只做轻度训练，防收窄。

### Stage 2：SFT 冷启动（蒸馏）【计划】

- **数据格式**：把 transcript.json 转成多轮 tool-calling 对话（system + task prompt + assistant tool_use + tool result …），与 vLLM 的 `qwen3_xml` tool 模板对齐；
- **loss masking（关键！）**：只对 assistant 生成的 token 算 loss；**环境返回（bash 输出、QE 日志、文件内容）全部 mask 掉**——否则模型在学"预测 QE 输出"而不是"决策"。这是 Search-R1 的标准做法；
- 可选增强：给教师轨迹补推理链（CacheRL 的 hybrid thinking pipeline：不仅学做什么，还学为什么）；
- 课程：先 M1 T1/T3（易）→ T2 → T4 / M3（难）。注意 Limits of Difficulty Scaling 的教训：**对 base 太难的样本硬灌会伤性能**，难度要匹配当前能力；
- 验收：SFT 后重测 pass@k，区分"知识缺失已补"vs"长管线仍不稳定"。

### Stage 3：RL（GRPO）【计划】

- **框架**：veRL 或 AReaL（Search-R1 / AReaL-SEA 的代码可直接参考）；
- **环境**：bench harness 本身就是现成的 RL environment——task JSON 进，gated score 出；
- **reward 设计**（三层）：
  1. **主 reward**：gated rubric score（数值分 × 审计 gate），天然分级、可验证，对应 ATLAS 的 rubric-based reward 思想；
  2. **效率 shaping**：轮数/token/墙钟惩罚（usage.json 的字段），压缩超时失败；
  3. **格式/契约项**：submit 格式正确、输出文件路径合法等小项；
- **rollout 成本控制**（QE 是分钟级 GPU/CPU 任务，这是本项目 RL 的最大工程难点）：
  - 并行环境 + 断点缓存；
  - CacheRL 思路：对重复出现的命令/输出建缓存，减少真实 QE 执行；注意 cache-aware reward，别让缓存噪声惩罚模型；
  - 早期先在 M1 短管线任务上训（单题 QE 分钟级），T3/T4 后期再上；
- **稳定性配方**（ProRL）：KL 正则 + 定期重置 reference policy + 动态过滤全对/全错的 group（GRPO 里 advantage 为零的组浪费算力）；
- **防 reward hacking**：审计 gate 必须在 reward 里硬归零；定期人工抽查高分轨迹的执行真实性。

### Stage 4：评测协议【已就绪】

- 固定 100 题切片、固定代码版本、关检索（`--no-experience`）；
- **每题 ≥3 次重复**（单次 std ~0.15，比重复间差异还大）；
- 报 gated mean + 配对 bootstrap CI（参考 `artifact/analysis/frozen_matched.py`）；
- 对照臂：base 裸跑、SFT-only、SFT+RL、教师模型、v5.1 scaffold——把"模型提升"和"scaffold 提升"分开归因。

### Stage 5：迭代与消融【计划】

- 按 Stage 1 的诊断分配预算：base 弱但教师强的格子（T4、M3 T1）扩界潜力最大；
- 消融：数据量/难度课程/masking 与否/efficiency reward 权重/缓存 fidelity；
- 每轮训练后重跑 pass@k，观察解空间是扩了还是缩了（不要只看 pass@1）。

### 流程图（文字版）

```text
教师模型(API) ──跑题──▶ reports/ 轨迹池
                          │  清洗: audit✓ + 高分 + 高效 + 含恢复行为
                          ▼
base Qwen3.5-9B ──pass@k 诊断──▶ 训练预算分配
                          │
                          ▼
              SFT 蒸馏 (mask 环境 token, 课程学习)
                          │  重测 pass@k
                          ▼
              GRPO RL (gated rubric + 效率 reward,
                       QE 环境/缓存, KL+重置)
                          │
                          ▼
              冻结 100 题 × ≥3 重复评测
                          │
                          └──▶ 未达标格子回到诊断, 迭代
```

---

## 6. 常见坑（先读，少踩）

1. **忘记 mask 环境 token** → 模型学会背 QE 输出格式而不是决策，rollout 一换材料就崩；
2. **reward 不带审计 gate** → 模型学会跳过计算编数字，pass@1 虚高；
3. **单次 run 下结论** → std ~0.15，任何 <0.1 的差异都可能是噪声；
4. **对 base 全错的题硬上 RL** → 无信号空转甚至崩溃，先 SFT；
5. **QE 不限 rank** → 机器 load 爆炸，影响所有并行实验（`QE_MPI_NP=4`）；
6. **金属用 fixed occupations** → SCF 不收敛，agent 反复重试烧预算；
7. **应力符号/单位**（Ry vs eV vs GPa、压强 vs 应力）→ T3/T4 数值全对仍零分；
8. **把 PBE 固有误差当 agent 错误**（带隙偏小等）→ 评的是 verification，不是 validation；
9. **OSS 挂载盘上建 symlink** → 失败，运行一律在 `/root/dft-bench` 本地盘；
10. **训练/评测数据泄漏**：bench 材料多来自公开库（MP），不能排除预训练见过；结论表述要限定在"该 harness 下的工作流表现"。

---

## 7. 论文书单（按阅读顺序）

### A. 定调与评测协议（全组必读）

| # | 论文 | 链接 | 为什么读 |
|---|---|---|---|
| A1 | Small Language Models are the Future of Agentic AI (NVIDIA) | arxiv.org/abs/2506.02153 | 项目 motivation；LLM→SLM 转换流程 |
| A2 | DFT-Agent Bench（组内） | arxiv.org/abs/2611.10629 | 评测协议、rubric、审计、scaffold 结论 |

### B. DFT 基础（不懂 DFT 的同学按序读）

| # | 文献 | 链接 | 内容 |
|---|---|---|---|
| B1 | Kohn 诺贝尔演讲 (RMP 1999) | doi:10.1103/RevModPhys.71.1253 | DFT 概念最佳单篇入口 |
| B2 | Sholl & Steckel《DFT: A Practical Introduction》(Wiley 2009/2022) | Wiley 官网 | 实操教材，第 1–5 章覆盖 T1/T2 全部概念 |
| B3 | QE 原始论文 (JPCM 2009) | doi:10.1088/0953-8984/21/39/395502 | 看懂输入文件每个参数 |
| B4 | GBRV 赝势 (CMS 2014) | arxiv.org/abs/1305.5973 | 我们用的赝势库；40 Ry 统一截断的由来 |
| B5 | Lejaeghere et al., Science 2016 | doi:10.1126/science.aad3000 | Δ-factor、EOS 验证、ground truth 方法论源头 |
| B6 | Bosoni et al., Nat. Rev. Phys. 2024 | arxiv.org/abs/2305.17274 | 960 EOS 参考集 + 自动化 workflow/错误恢复范本 |
| B7 | SSSP (npj CM 2018) | doi:10.1038/s41524-018-0127-2 | 收敛测试协议；verification ≠ validation |
| B8 | de Jong et al., Sci. Rep. 2015（弹性） | doi:10.1038/srep10883 | T4 的有限应变法与自动化流程 |

### C. 后训练方法论（做训练的同学精读）

| # | 论文 | 链接 | 关键点 |
|---|---|---|---|
| C1 | ToRL (GAIR) | arxiv.org/abs/2503.23383 | 执行反馈 RL；报错喂回学自纠错 |
| C2 | Search-R1 | arxiv.org/abs/2503.09516 | 多轮 rollout + **环境 token masking** 范本；veRL 代码 |
| C3 | CacheRL | arxiv.org/abs/2606.14179 | **缓存 rollout 省真实执行**；4B 逼近 GPT-5；数据质量>优化技巧 |
| C4 | ATLAS | arxiv.org/abs/2603.06713 | 小模型长程 agent；rubric-based reward |
| C5 | CoVe | arxiv.org/abs/2603.01940 | 约束引导数据合成；开源 12K 轨迹 |
| C6 | AReaL-SEA | arxiv.org/abs/2601.22607 | 自演化合成 + 可验证 RL 一条龙（AReaL 开源） |
| C7 | ProRL (NVIDIA) | arxiv.org/abs/2505.24864 | 长时 RL 真正扩界的条件与配方 |
| C8 | Limit of RLVR | limit-of-rlvr.github.io | pass@1 vs pass@k；RL 默认只锐化 |
| C9 | Reasoning Boundary Paradox | arxiv.org/abs/2510.02230 | winner-take-all 机制与数据筛选对策 |
| C10 | Limits of Difficulty Scaling | arxiv.org/abs/2604.06298 | 小模型硬灌难题反而伤性能 |
| C11 | Physics of LM 3.3（知识容量） | arxiv.org/abs/2404.05405 | 2 bit/参数；知识不是 9B 瓶颈 |

### D. 领域 agent 设计（负责 scaffold/数据的同学）

| # | 论文 | 链接 | 关键点 |
|---|---|---|---|
| D1 | AutoDFT / VASPBench | arxiv.org/abs/2605.26179 | 闭环规划-监控-恢复-反思；教师轨迹的行为范本；QE 后端已验证可移植 |
| D2 | El Agente Quntur (Chem 2026) | arxiv.org/abs/2602.04850 | 领域 scaffold 比裸模型重要；token 效率 |

---

## 8. 两周上手计划（建议）

**第 1 周：基础 + 跑通**
- Day 1–2：读 B1 + 本手册第 1 章；翻 B2 第 1–3 章；
- Day 3：对照 B3 读懂 NaCl 满分轨迹（3.4 节练习）；自己跑通 `run_task.sh M1_T1_Si_vc_relax`；
- Day 4：读 A2（组内 bench 论文）+ 本手册第 2 章；读一条失败轨迹并写 200 字失败归因；
- Day 5：读 B4/B5；理解 ground truth 与容差；练习用 `rescore_run.py` 重评分一个 run。

**第 2 周：方法论 + 第一个实验**
- Day 6–7：读 A1、C1、C2（重点 masking 与 GRPO 细节）；
- Day 8–9：读 C3、C7、C8；小组讨论：我们的 reward 该怎么设计、缓存 rollout 怎么做；
- Day 10–12：**第一个实验：Qwen3.5-9B 的 pass@k 诊断**（Stage 1），产出 per-task-type 的 pass@1/pass@8 表；
- Day 13–14：写一页纸报告：哪些格子先 SFT、哪些直接 RL、预算怎么分。这就是你的开题。

**提问渠道**：先查本手册第 6 章和 bench 论文附录 A（复现细节），再问 mentor。

---

*本手册由组内讨论整理，数据与代码细节以 `artifact/` 内冻结版本为准；发现错误请直接提 issue 或改这份 md。*