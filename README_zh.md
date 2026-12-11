# 启元 Q1 人形机器人足球 —— 课外拓展成果展示

<p align="center">
  <strong><a href="README.md">English</a></strong> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

> **交互式网页展示页（GitHub Pages）：** **[`https://icarus-3.github.io/7104_Extensions/`](https://icarus-3.github.io/7104_Extensions/)**（开启仓库 Public 与 Pages `main /docs` 后生效，本地亦可直接打开 [`docs/index.html`](docs/index.html) 浏览）  
> **完整复现指南（原生 Linux 与 Windows WSL2）：** **[`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md)**

本仓库汇总展示了基于 22 自由度 **启元 Q1（Humanoid Q1）** 人形机器人与 MuJoCo 物理引擎（`50 Hz` 策略控制 / `500 Hz` 扭矩受限物理仿真）完成的两项独立课外拓展研究，涵盖完整独立技术报告（中英双语 PDF + Typst 源码）、演示视频、冻结可部署权重、控制变量消融基准，以及原生 Linux 与 Windows WSL2 一键复现流程。

---

## 拓展项目总览

| 拓展任务 | 独立作者 | 核心挑战 | 部署机载策略 | 核验核心指标 | 独立技术报告 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. DSPS** *(Dribble around poles and take a shot，运球 S 型绕杆并射门)* | **Long Yongtu**（`MC64648`） | 任意 `360°` 随机开局找球与控球，承受多轴物理推搡完成三杆 S 型绕行，切入禁区高速射门得分，并减速保持 `2.50 s` 冷静直立且不冲入球门网 | 单一无相位时钟视觉-惯性 GRU 策略（`4.17M` 参数，`25 Hz` `32×32` RGB + `50 Hz` 本体/IMU，`1.47 ms/tick` 单核 CPU，零特权真值） | 官方 320 组冻结配对扰动留出集 **98.1%**（`314/320`，Wilson 95% CI `[96.0%, 99.1%]`），进球且 2.5 s 站稳 **99.7%**（`319/320`，均值 `3.19 m/s` 球速）；未见 `360°` 随机开局+推搡 **86.7%**（`111/128`）；极端多重推搡压力 **79.7%**（`51/64`） | **[中文报告 (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf)** · **[English (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf)** |
| **2. 接球并射门（Receive & Shoot）** *(目标区受控接球与正面射门)* | **Zhu Ruijie**（`MC65809`） | 在严格未修改的 `q1_soccer.xml` 零滚动阻力与固定 `25°` 俯视相机 `0.75 m` 近距盲区下，实现目标区 `[5.5, 0.0] ± 0.35 m` 受控入区、正面区内确认起脚、合法进球与射后稳态直立 | 单一有限时窗 MLP（`RouteStudent`，`401K` 参数，`1.61 MB`，`< 0.3 ms/tick` 单核 CPU，仅输入最新 `16×79` 原版 `25°` 机载传感历史，零状态机、零真值） | 正式 40 种子 **40/40（100%）** 合法进球（全 60 种子 **60/60**）；受控入区 **34/40（85.0%）**；严格标准正面区内进球 **20/40（50.0%）**（全 60 种子 `33/60`）；**0/60 跌倒**；区内首脚正面朝向误差中位数 **4.47°**；`124` 项自动化单元测试全过 | **[中文报告 (PDF)](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf)** · **[English (PDF)](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf)** |

---

## 拓展一：DSPS —— 运球 S 型绕杆并射门

**作者：** Long Yongtu（`MC64648`）

### 方法演进与两阶段架构

从最基础的开环名义动作回放与单窗局部恢复（`0.0%`，`0/320`）出发，历经多步 TV-LQR 与 Neural-LQG 蒸馏（`30.3%`，`97/320`）、光流残差 DAgger 集成（`49.7%`，`159/320`），到彻底摆脱名义相位时钟的 **无相位 GPU 并行 RL+AMP 教师（`mujoco-warp` `8,192` 并行环境 + CUDA Graph）→ 交互式视觉 DAgger 学生** 两阶段框架，先在三杆绕行任务上取得 **99.4%（`318/320`）**，最终无缝扩展至完整 5 阶段 **DSPS（寻球绕三杆 → 切入禁区 → 高速射门 → 2.50 s 直立稳态保持）**。

<p align="center">
  <img src="docs/assets/dsps/dsps_fig1_architecture.png" alt="DSPS 两阶段架构图" width="96%"/>
</p>

### 定量对比、消融与不确定性分析

<p align="center">
  <img src="docs/assets/dsps/dsps_fig3_benchmark_uncertainty.png" alt="DSPS 基准对比与置信区间" width="96%"/>
</p>

### DSPS 演示视频（纯机载 `32×32` RGB + IMU 学生策略）

| 演示场景 | 行为说明 | 视频文件 |
| :--- | :--- | :--- |
| **官方固定开局 → 绕杆 → 切入 → 射门 → 2.5 s 站稳** | 官方名义位姿起跑，流畅完成三杆 S 型绕行、斜向切入禁区、`~3.2 m/s` 高速破门，并在球门线外平稳刹停直立 `2.50 s` | [`dsps_official_slalom_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_official_slalom_goal_stand.mp4) |
| **未见 `360°` 随机开局 + 中途物理推搡** | 机器人与足球位姿完全随机初始化并叠加中途骨盆/球体冲量扰动，仍能自主找球、抗扰控球绕杆、射门得分并保持直立 | [`dsps_random_360_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_random_360_push_goal_stand.mp4) |
| **背向开局（`≈ 180°` 偏航）+ 中途物理推搡** | 机器人初始完全背对赛道与足球，通过机载视觉-惯性闭环完成 180° 转身寻球、三杆绕行、高速破门与 2.5 s 站稳 | [`dsps_backwards_yaw_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_backwards_yaw_push_goal_stand.mp4) |

---

## 拓展二：接球并射门（Receive & Shoot）—— 目标区受控接球与正面射门

**作者：** Zhu Ruijie（`MC65809`）

### 物理诊断驱动的渐进式框架

在严格保持上游 `q1_soccer.xml` 与 `Q1.yaml` 零改动（经 SHA-256 资产锁核验）的前提下，受控物理诊断揭示了两大结构性约束：（1）原版球地接触几乎无滚动阻力（减速度仅 `-4×10⁻⁶` 至 `-9×10⁻⁶ m/s²`），导致被动“等球停稳再射门”在物理上完全不可行（`0/20`）；（2）固定 `25°` 下倾机载相机存在 `0.75 m` 近距盲区、`≈ 0.12 s` 延迟及 `10%` 丢帧。据此项目分两条递进路线推进：**路线 A** 构建模块化路点接球-绕位-射门流水线与落地感知刹车（将独立射后站立进球由 `1/5–2/5` 提升至 `4/5`），并训练特权行进间射门教师；**路线 B** 以零状态机的单一紧凑网络 **`RouteStudent`（`401K` 参数）** 从随机初始化出发，经筛选 BC、5 轮迭代 DAgger 锚定正面步态，再结合 **策略锚定 GPU 并行 RL（`mujoco-warp`，`16.4 min` 完成 `2,294 万` 步）** 与视觉辅助线性退火（前 `150` 轮从 `0.50 → 0.00`，随后连续 `550` 轮 `100%` 纯原版 `25°` 机载视觉训练），彻底消除“螃蟹步”奖励作弊并实现零跌倒。

<p align="center">
  <img src="docs/assets/receive_and_shoot/rs_fig1_architecture.png" alt="接球并射门渐进式架构图" width="96%"/>
</p>

### 传感器/记忆/锚定消融与跨划分一致性

<p align="center">
  <img src="docs/assets/receive_and_shoot/rs_fig3_ablations_uncertainty.png" alt="接球并射门消融与不确定性分析" width="96%"/>
</p>

### 接球并射门演示视频（`100%` 原版 `25°` 机载视觉单一网络 `RouteStudent`）

| 演示场景 | 行为说明 | 视频文件 |
| :--- | :--- | :--- |
| **正式原始集（Original）种子 `1890000`** | 纯原版 `25°` 相机闭环控制，平稳受控带球入区、确认区内正面起脚，`6.92 s` 合法进球并射后保持直立 | [`zone_shoot_original_1890000.mp4`](experiments/receive_shoot_onboard_dagger_gpu_rl/videos/zone_shoot_original_1890000.mp4) |
| **正式留出集（Held-Out）种子 `1891011`** | 未见留出开局偏置，利用 `16` 帧有限时窗跨越 `0.75 m` 盲区，于 `[5.5, 0.0] ± 0.35 m` 目标区内正面射门破网且零跌倒 | [`zone_shoot_heldout_1891011.mp4`](experiments/receive_shoot_onboard_dagger_gpu_rl/videos/zone_shoot_heldout_1891011.mp4) |
| **正式留出集（Held-Out）种子 `1891019`** | 未见横向偏移开局，正面步态锚定保持自然正面姿态（中位朝向误差 `4.47°`），完成区内确认起脚、合法进球与射后稳态直立 | [`zone_shoot_heldout_1891019.mp4`](experiments/receive_shoot_onboard_dagger_gpu_rl/videos/zone_shoot_heldout_1891019.mp4) |

---

## 仓库目录结构（严格按方法命名）

```text
7104_Extensions/
├── README.md                                        # 英文仓库主页
├── README_zh.md                                     # 简体中文仓库主页（本文件）
├── REPRODUCTION_GUIDE.md                            # 原生 Linux 与 Windows WSL2 详细复现指南
├── SHA256SUMS.txt                                   # 报告、冻结权重与演示视频 SHA-256 校验清单
├── scripts/
│   └── setup_upstream_assets.sh                     # 从官方课程仓库一键软链 Q1 机器人 STL 网格
├── docs/                                            # 交互式网页展示页（GitHub Pages /docs 目录）
│   ├── index.html                                   # 自包含响应式网页（含视频、图表、PDF 与命令切换）
│   └── assets/                                      # 展示页所需高清图表、中英文 PDF 报告与 h264 视频
├── reports/
│   ├── DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf          # DSPS 简体中文独立报告
│   ├── DSPS_Technical_Report_Long_Yongtu_MC64648.pdf             # DSPS 英文独立报告
│   ├── Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf  # 接球并射门简体中文独立报告
│   ├── Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf     # 接球并射门英文独立报告
│   └── src/                                         # Typst 报告源码、Matplotlib 绘图脚本与一键编译脚本
└── experiments/
    ├── dsps_multistep_tvlqr_dagger/                 # DSPS 基线：320 组冻结清单、多步 TV-LQR 与光流 DAgger（49.7%）
    ├── dsps_gpu_rl_amp_slalom/                      # DSPS 里程碑：无相位 GPU RL+AMP 三杆绕行（99.4%）与场景 XML
    ├── dsps_gpu_rl_amp_slalom_shoot/                # DSPS 最终冠军：五阶段绕杆射门站稳（98.1%）、冻结权重与演示视频
    ├── receive_shoot_waypoint_modular/              # 接球并射门路线 A：模块化路点接球/射门流水线、消融数据与 124 项测试
    └── receive_shoot_onboard_dagger_gpu_rl/         # 接球并射门路线 B：最终 V2 RouteStudent（40/40 进球、0/60 跌倒）与视频
```

---

## 快速复现命令（原生 Linux 与 Windows WSL2）

详细依赖安装、Windows `.wslconfig` 内存调优与 GPU 重训练命令请参阅 **[`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md)**。

```bash
# 1. 克隆本拓展仓库与官方课程仓库（提供 Q1 STL 网格与未修改 q1_soccer.xml）
git clone https://github.com/icarus-3/7104_Extensions.git
git clone https://github.com/MohismLab/master_project_q1_robot_soccer.git
cd 7104_Extensions
bash scripts/setup_upstream_assets.sh ../master_project_q1_robot_soccer

# 2. 创建 Python 环境（Linux 与 WSL2 通用）
python3 -m venv .venv && source .venv/bin/activate
pip install "mujoco==3.17.0" numpy scipy pyyaml pytest matplotlib pillow typst
pip install torch --index-url https://download.pytorch.org/whl/cu124   # 无 GPU 时改用 .../whl/cpu

# 3. 核验拓展一 DSPS 视觉学生（原生 Linux NVIDIA 硬件 EGL，复现 98.1% 320 留出基准）：
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval.json --workers 16
# （Windows WSL2 / 纯 CPU 软件渲染环境请改用：
#  MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 python ... --software-gl --workers 8）

# 3b. 启动 DSPS 交互式 3D MuJoCo 实时播放窗口（Linux 桌面或 Windows 11 WSLg）：
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py --mode gen --seed 9001 --idx 0

# 4. 核验拓展二接球并射门 RouteStudent（原生 Linux 与 WSL2 纯 CPU < 30 秒，无需 GPU/OpenGL）：
python experiments/receive_shoot_onboard_dagger_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream ../master_project_q1_robot_soccer \
  --ckpt experiments/receive_shoot_onboard_dagger_gpu_rl/checkpoints/zone_shoot_student_final.pt \
  --split formal40 --out /tmp/zone_shoot_formal40.json

# 5. 运行接球并射门 124 项模块化单元测试 & 一键重编译中英双语技术报告 PDF：
PYTHONPATH=experiments/receive_shoot_waypoint_modular/src \
pytest -q experiments/receive_shoot_waypoint_modular/src/tests
PYTHON_BIN=.venv/bin/python bash reports/src/compile_reports.sh
```
