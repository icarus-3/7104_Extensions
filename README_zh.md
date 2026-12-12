# 启元 Q1 人形机器人足球 —— 拓展任务展示

<p align="center">
  <strong><a href="README.md">English</a></strong> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <strong><a href="https://icarus-3.github.io/7104_Extensions/?lang=zh">在线展示页（GitHub Pages）↗</a></strong>
</p>

本仓库汇总了基于 22 自由度 **启元 Q1** 人形机器人与 MuJoCo 仿真器（`50 Hz` 策略控制 / `500 Hz` 扭矩受限动力学）完成的两项独立拓展研究，包含中英双语技术报告（PDF + Typst 源码）、演示视频、冻结权重、评测日志以及锁定依赖的一键式 Linux / WSL2 复现流程。

---

## 拓展项目总览

| 拓展任务 | 作者 | 部署机载策略 | 核验结果 | 技术报告 |
| :--- | :--- | :--- | :--- | :--- |
| **1. DSPS** *(运球 S 型绕杆并射门)* | **Long Yongtu**（`MC64648`） | 无相位视觉-惯性 GRU（`4.17M` 参数，`25 Hz` `32×32` RGB + `50 Hz` IMU，单核 CPU `1.47 ms/tick`） | 原生 Linux NVIDIA EGL 留出集 **98.1%**（`314/320`，Windows WSL2 Mesa `llvmpipe` 零样本 **87.5%**，`280/320`）；未见 `360°` **86.7%**（`111/128`）；多重推搡 **79.7%**（`51/64`） | **[中文 PDF](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf)** · **[English PDF](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf)** |
| **2. 运球到指定位置并射门** *(V3 Power-Stop)* | **Zhu Ruijie**（`MC65809`） | 单一有限时窗 MLP（`RouteStudent`，`401K` 参数，`50×79` 多尺度池化原版 `25°` 相机历史 → `16×79`，CPU `<0.3 ms/tick`，零改动 `q1_soccer.xml`） | 正式 40 种子标准正面区内进球 **72.5%**（`29/40`，全 60 种子 `46/60`）；合法进球 **40/40（100%）**；模式 A/B **0/60 跌倒**；模式 B 停稳率 **62.1%**（`18/29`，末速 `0.009 m/s`）；朝向误差 `2.29°`；本仓 `107` 项测试全过 | **[中文 PDF](reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf)** · **[English PDF](reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf)** |

---

## 一、DSPS —— 运球 S 型绕杆并射门

**作者：** Long Yongtu（`MC64648`）

采用两阶段 **无相位 GPU 并行 RL+AMP 教师（`mujoco-warp` `8,192` CUDA Graph 环境）→ 交互式视觉 DAgger 学生** 框架，实现任意 `360°` 开局寻球、抗中途物理推搡三杆 S 型绕行、切入禁区高速射门（`~3.2 m/s`）及球门外 `2.50 s` 直立保持。

<p align="center">
  <img src="docs/assets/dsps/dsps_fig3_benchmark_uncertainty.png" alt="DSPS 基准与跨渲染器置信区间" width="96%"/>
</p>

**演示视频：**
- [`dsps_official_slalom_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_official_slalom_goal_stand.mp4) — 官方名义开局 → 三杆绕行 → 破门 → 2.5 s 站稳
- [`dsps_random_360_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_random_360_push_goal_stand.mp4) — 未见 `360°` 随机开局 + 中途推搡
- [`dsps_backwards_yaw_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_backwards_yaw_push_goal_stand.mp4) — 背向开局（`≈ 180°`）+ 中途推搡

---

## 二、运球到指定位置并射门（V3 Power-Stop）

**作者：** Zhu Ruijie（`MC65809`）

在严格零改动 `q1_soccer.xml` 与 `Q1.yaml`（`88` 个受保护文件 SHA-256 校验通过、本仓 `107` 项自动化测试全过——`100` 项模块单元测试 + `7` 项发布一致性测试，上游归档开发日志 `pytest-final.txt` 记录 `124` 项）条件下，由路线 A 模块化路点流水线与 V2 视觉退火锚点（`20/40`，停稳 `0%`）演进至 **V3 Power-Stop**（全程零视觉辅助、分阶段策略锚定 `1.0 → 0.10 → 0.0`、瞄准加权发力射门与滚出惩罚、平滑阶跃落地-刹车斜坡）：正式 40 种子标准正面区内进球达 **`29/40（72.5%）`**（原始 `14/20`、留出 `15/20`；全 60 种子 `46/60 = 76.7%`），模式 A/B 双 **`0/60` 跌倒**，模式 B 五项全达标停稳 **`18/29（62.1%）`**（末速降至 **`0.009 m/s`**），中位正面朝向误差 **`2.29°`**。

<p align="center">
  <img src="docs/assets/dribble_target_zone_shoot/v3_replay_qa.png" alt="V3 Power-Stop 四局闭环可视化切片" width="96%"/>
</p>

<p align="center">
  <img src="docs/assets/dribble_target_zone_shoot/tzs_fig3_ablations_uncertainty.png" alt="运球到指定位置并射门消融与 V2/V3 对比" width="96%"/>
</p>

**V3 Power-Stop 演示视频（进球后 `1.50 s` 纯闭环刹停）：**
- [`v3_original_1890019.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_original_1890019.mp4) — 原始 `1890019`：`2.12 m/s` 射门（`1.48°`），`5.20 s` 破门，`1.60 s` 停稳至 `0.005 m/s`
- [`v3_original_1890016.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_original_1890016.mp4) — 原始 `1890016`：`1.68 m/s` 射门（`0.16°`），`5.79 s` 破门，`1.63 s` 停稳至 `0.001 m/s`
- [`v3_held_1891007.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_held_1891007.mp4) — 留出 `1891007`：`2.24 m/s` 峰值射门（`1.53°`），`5.18 s` 破门，`1.67 s` 停稳至 `0.002 m/s`
- [`v3_held_1891001.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_held_1891001.mp4) — 留出 `1891001`：`1.49 m/s` 射门（`0.51°`），`5.98 s` 破门，`1.73 s` 停稳至 `0.001 m/s`

---

## 目录结构

```text
7104_Extensions/
├── reproduce.sh / RUN_WINDOWS.cmd / START_HERE.txt  # 锁定依赖的一键 870 局复现入口（Ubuntu 24.04 / WSL2）
├── README.md / README_zh.md                         # 中英文项目主页
├── REPRODUCTION_GUIDE.md                            # 原生 Linux 与 Windows WSL2 详细复现指南
├── SHA256SUMS.txt                                   # 覆盖全部追踪文件的 SHA-256 完整性校验清单
├── reproduce/                                       # 锁定 wheels.json、内置 Noto CJK 字体、870 局基准与校验测试
├── scripts/setup_upstream_assets.sh                 # 软链内置 Q1 STL 网格与资源（无需手动额外克隆）
├── docs/                                            # GitHub Pages 中英双语展示页
├── reports/                                         # 中英双语技术报告 PDF 与 Typst/绘图源码
└── experiments/
    ├── dsps_multistep_tvlqr_dagger/                 # DSPS 阶段 1–3 基线与 320 冻结评测清单
    ├── dsps_gpu_rl_amp_slalom/                      # DSPS 阶段 4 无相位 GPU RL+AMP 纯绕杆（99.4%）
    ├── dsps_gpu_rl_amp_slalom_shoot/                # DSPS 阶段 5 最终模型（98.1% EGL / 87.5% WSL2）与视频
    ├── dribble_target_zone_shoot_modular/           # 运球到指定位置并射门路线 A 模块化基线与 100 项模块测试
    └── dribble_target_zone_shoot_gpu_rl/            # 运球到指定位置并射门路线 B（V2 锚点 + V3 Power-Stop）
```

---

## 快速复现（推荐一键锁定验证 · Ubuntu 24.04 & Windows WSL2）

推荐直接使用仓库自带的一键脚本 `bash reproduce.sh`：自动校验 `SHA256SUMS.txt`、在隔离虚拟环境中安装经 SHA-256 锁定的 Python 3.12 依赖（`torch==2.9.0+cpu`、`mujoco==3.17.0`、`typst==0.15.2`，缓存于 `.q1-cache/`，零全局污染）、执行全部 `107` 项测试与 **`870` 局完整闭环评测**（`231` 局 DSPS 教师 + `519` 局 DSPS 视觉学生 Mesa `llvmpipe` + `60` 局 V3 Power-Stop A/B 双模式 + `60` 局 V2 锚点 A/B 双模式），并核对 `4/4` 逐字节一致的中英文 PDF 报告。

```bash
git clone https://github.com/icarus-3/7104_Extensions.git
cd 7104_Extensions

# 一键全量 870 局锁定复现（Ubuntu 24.04 或 Windows 11 WSL2，无需独立显卡）：
bash reproduce.sh

# 快捷校验模式：
bash reproduce.sh --check     # 107 项测试 + Mesa EGL 预检（约 25 秒）
bash reproduce.sh --rebuild   # 从 reference/ 重编并校验 4/4 逐字节一致 PDF（约 15 秒）
```

### 单模块手动复现命令（锁定环境）

完整依赖版本锁定（`reproduce/requirements.txt`）、原生 Linux NVIDIA EGL（`314/320 = 98.1%`）及可选 GPU 训练流程详见 [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md)：

```bash
bash scripts/setup_upstream_assets.sh

# 1a. DSPS 视觉学生 — 原生 Linux NVIDIA EGL（预期 314/320 = 98.1%）
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_egl.json --workers 16

# 1b. DSPS 视觉学生 — Windows WSL2 / CPU Mesa llvmpipe 完整 519 局（预期 280/320 = 87.5%）
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_GL_VERSION_OVERRIDE=4.5 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_wsl.json --workers 8 --software-gl --full

# 2. 运球到指定位置并射门 — V3 Power-Stop 模式 A/B（Linux / WSL2 纯 CPU < 20 秒）
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split formal40 --workers 8 --output /tmp/tzs_v3_formal40.json

# 3. 全部 107 项测试 & 安全重编报告至 runs/reports/（不修改 SHA256SUMS 追踪文件）
PYTHONPATH=experiments/dribble_target_zone_shoot_modular/src:experiments/dribble_target_zone_shoot_modular/src/vendor:experiments/dsps_gpu_rl_amp_slalom_shoot/src:experiments/dribble_target_zone_shoot_gpu_rl/src:reproduce \
pytest -q experiments/dribble_target_zone_shoot_modular/src/tests reproduce/tests
bash reports/src/compile_reports.sh
```
