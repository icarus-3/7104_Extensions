#import "metrics.typ": *
#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.45cm),
  numbering: "1",
  header: align(right)[#text(size: 7.4pt, fill: luma(110))[接球并射门（Receive & Shoot）：目标区受控接球与正面射门 —— 独立技术报告]],
)
#set text(
  font: ("Libertinus Serif", "Noto Sans CJK SC"),
  lang: "zh",
  region: "cn",
  size: 9.1pt,
  fill: rgb("#0f172a"),
)
#set par(justify: true, leading: 0.56em)
#show table: set par(justify: false)
#set heading(numbering: "1.1")
#set figure(supplement: [图])

#show heading.where(level: 1): it => {
  v(0.48em)
  text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  v(0.14em)
  line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))
  v(0.18em)
}
#show heading.where(level: 2): it => {
  v(0.32em)
  text(size: 8.95pt, weight: "bold", fill: rgb("#1e3a8a"))[#it]
  v(0.10em)
}

// ======================== 标题栏 ========================
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.75pt + rgb("#cbd5e1"),
  radius: 4pt,
  inset: 9pt,
)[
  #align(center)[
    #text(size: 12.2pt, weight: "bold", fill: rgb("#0f172a"))[
      接球并射门（Receive & Shoot）：\ 启元 Q1 在原版机载视觉下的目标区受控接球、绕位与正面射门
    ]
    #v(0.32em)
    #text(size: 8.4pt, fill: rgb("#334155"))[
      *作者：* Zhu Ruijie（`MC65809`） #h(1.2em) | #h(1.2em)
      *拓展任务：* 接球并射门（Receive & Shoot，目标区控制与正面射门）
    ]
  ]
]

#v(0.35em)
#block(width: 100%, fill: rgb("#eff6ff"), stroke: 0.5pt + rgb("#93c5fd"), radius: 3pt, inset: 7pt)[
  #text(size: 8.1pt)[
*摘要*　我们研究机器人如何将足球带入指定区域，正对球门完成射门并稳定站立。最终控制器使用 Q1 原生任务最近 16 帧含噪观测。在公开闭环评测中，正式集进球 *#ratio(f, field:"legal_goal")*，同时满足区域、朝向和站稳要求的严格成功数为 *#ratio(f, field:"frontal_zone_goal")*。本文将进球和进球后跌倒分别记录，分列原始组与留出组。开发组不计入正式成绩。
  ]
]

= 框架设计

== 控制与学习问题建模

所有物理与传感实验严格保持上游启元 Q1 足球环境零改动（`q1_soccer.xml` 与 `Q1.yaml` 均通过 SHA-256 资产锁核验），机器人以 `50 Hz` 控制频率（$Delta t_"ctrl" = 0.02$ s）驱动 `500 Hz` MuJoCo 物理仿真（`10` 个子步），保留原版 PD 限幅与 `50×79` 因果传感历史缓冲区。

*根因级物理与传感表征。* 策略设计前的受控滚球诊断锁定了两大结构性约束：
1. *足球近零滚动阻力：* 在 `0.3、0.5、0.7 m/s` 初速下自由滚动 `11.98 s`，实测线性减速度仅为 `-4×10⁻⁶` 至 `-9×10⁻⁶ m/s²`（`soccer_ball` 与 `floor` 均采用 `condim = 3` 且 `ball_free damping = 0`）。轻推足球后等待其自然停在目标区内成功率为 `0/20`——因此目标区接球必须重构为*速度受控的球体递送与行进间正面击球*。
2. *近距盲区与延迟。* 下倾 25° 的相机固定在躯干上。先前的诊断试验中，0.45 m 内的球很少被看到。除延迟外，原生观测还受视锥、距离以及高斯噪声影响。

*两条耦合递进的任务建模：*
- *路线 A —— 模块化路点接球并射门（`RUN → RECEIVE → ALIGN → SHOOT → POST_KICK_RECOVER`）：* 机器人自路点 `(4.6, 0.0) m` 后方 `0.90–1.10 m` 起跑，抵达路点 `0.25 m` 内（速度 `≤ 0.35 m/s` 保持 `0.06 s`）后触发外部滚动传球（`0.52–0.70 m/s` 带真实滚动自旋），缓冲接球（人球距 `≤ 0.80 m`、球速 `≤ 0.80 m/s` 持续 `0.12 s`），绕行进入实测专家击球包络（`dx ∈ [0.21, 0.47] m`，`dy ∈ [-0.15, 0.00] m`），完成确认踢球（脚冲量 `≥ 0.01 N·s`、`Δv_goal ≥ 0.05 m/s`、`v_goal > 0.20 m/s`）并切入落地感知射后刹车。
- *路线 B —— 端到端目标区控球与正面射门（最终部署基准）：* 球初始于 `x_ball = 4.5 m`（机器人距球后方 `0.70 m`，横向 `±0.24 m`、偏航 `±0.055 rad`、球偏 `±0.10 m`），*单一神经网络策略*输入本体感知与原版 `25°` 相机历史，需在持续控球下（连续控球 `≥ 0.20 s`、推进 `≥ 0.60 m`、`gap ≤ 0.85 m`）将球带入 `0.70 m × 0.70 m` 目标区 `[5.5, 0.0] ± [0.35, 0.35] m`，于区内完成确认*正面起脚*（朝向误差 `< 0.45 rad`）、合法破门（`x ≥ 7.10 m`、`|y| ≤ 1.20 m`、`z ≤ 0.90 m`、零前臂手球）并在进球后直立保持 `0.42 s` 且全程零跌倒。

#figure(
  image("figs/rs_fig1_architecture.pdf", width: 100%),
  caption: [从 *路线 A*（物理/传感诊断、模块化路点接球-绕位-射门、特权滚球教师与迭代 DAgger 锚定基座）到 *路线 B*（最终单一网络 `RouteStudent`，`401K` 参数，经策略锚定 GPU 并行 RL 与视觉辅助退火至 `0%` 训练于未修改原版 `25°` 机载视觉）的渐进架构。],
)


#tag[复现入口]　Windows 双击 `RUN_WINDOWS.cmd`，Linux 执行 `bash reproduce.sh`。入口从冻结权重开始仿真，论文和图表使用当次实测数据。

#pagebreak()
#set text(size: 9pt)
#set par(leading: 0.49em)

== 网络架构、观测空间与动作空间

*路线 A 模块化策略组件。*（i）`ReceivePolicy`（PPO 腿部残差）：以 `93D` 观测 `[o_t (79), h_(t-5)[6:13], h_(t-10)[6:13]]` 经 `93→64→64→12` ELU MLP（输出层零初始化）产生 `12D` 腿关节残差，经 `0.18 tanh(·)` 限幅并在 `5` 步（`0.10 s`）窗口保持；（ii）`ShotDDPG`（2D 滚球射门残差）：`79→64→2` ELU-Tanh MLP（`8` 步宏窗口）输出有界射门航向修正（`±0.18 rad`）与动作幅值增益（`±10%`）叠加于冻结滚球 PPO 基座；（iii）`ShotAlignment` 在 `0.68–0.90 m` 环形安全区规划分段径向绕位弧并引入追球速度方向反馈；（iv）`LandingGate` 监测摆动腿触地后再启动主动制动。

*路线 B 最终单一网络冠军（`RouteStudent`，`401,238` 参数，`1.61 MB`）。* 为根除多模块状态机交接脆弱性并严格遵守原版机载传感接口，`RouteStudent` 用一个紧凑前馈网络替代整条状态机链路，仅截取官方 `50×79` 传感历史的最新连续 `16` 帧（`50 Hz` 下 `0.32 s`）：
$ x_t = "vec"(H_t[0:16, :]) in RR^(1264) arrow.r "Linear"(1264, 256) arrow.r "LayerNorm" arrow.r "SiLU" arrow.r 192 arrow.r "SiLU" arrow.r 128 arrow.r "SiLU" arrow.r a_t in RR^(22). $
*设计依据：* 早期循环网络（`GRU + AuxHead`）因 `8.6–9.3 cm` 的盲区估计误差在隐藏状态内不断累积而发生严重闭环漂移（`32/40` 跌倒）。有限 `0.32 s`（`16` 帧）滑窗既足以捕捉球进入 `0.75 m` 盲区前的运动趋势，又从结构上严格截断误差累积，且单核 CPU 推理耗时低于 `0.3 ms/tick`。

== 奖励函数、模仿学习损失与策略锚定 GPU RL 建模

*路线 A 学习目标。* `ReceivePPO` 采用带参考策略 KL 惩罚（权重 `0.5`、硬上限 `0.10`、`lr = 10⁻⁵`）的截断 PPO 优化接球奖励：
$ r_t^"recv" = 0.004 bb(1)_"upr" + 1.5 bb(1)_"touch" + 0.55 r_"slow" + 0.40 r_"pos" + 0.12 r_"head" + 1.0 r_"hold" + 4.0 bb(1)_"recv" - c_"acc" - c_"esc" - 8.0 bb(1)_"fall", $
对触球瞬时过度加速（`c_acc ≤ 0.50`）与球体脱控逃逸（`c_esc ≤ 0.75`）施加惩罚。`ShotDDPG` 在 `8` 步宏转移上最小化 Smooth-L1 贝尔曼误差并附加锚定正则 `λ_anc ‖a - a_0‖²`。

*路线 B 三阶段训练流水线（筛选 BC → 5 轮迭代 DAgger → 策略锚定 GPU RL V2）。*
1. *阶段 1（筛选 BC + 5 轮迭代 DAgger）：* 从随机初始化开始，使用特权 `22D` PPO 滚球射门教师精选的 `120` 条轨迹完成冷启动，再开展 `5` 轮在线 DAgger 最小化动作模仿损失，同时*剔除跌倒后帧*并*提高轻度倾斜恢复帧权重*——将留出集跌倒削减 `2/3`，产出姿态端正的正面步态锚定基座。
2. *阶段 2（策略锚定 GPU 并行 RL 与视觉辅助退火）：* 未锚定的 GPU RL 虽达到 `15/40` 区内进球，却演化出非预期的*“侧身螃蟹步劈叉推球”*奖励作弊；而从不稳定 R1 学生（`75%` 跌倒率）在 `-25` 跌倒重罚下直接跑 PPO 则坍缩为原地静止站立（`0/40`）。我们在 `mujoco-warp`（`700` 次更新 × `32,768` 步 = `2,294 万` 步）中联合采用策略锚定目标解决两类病态：
$ cal(L)_"total" (theta) = cal(L)_"PPO" (theta) + lambda_"anc" EE_t [ norm(mu_theta (x_t) - mu_"anchor" (x_t))^2 ], $
并协同引入三项关键机制：（i）*视觉辅助线性退火*：前 `150` 次更新将近球特权引导从 `0.50` 线性衰减至 `0.00`，随后连续 *`550` 次完整更新（`1,800 万` 步）在 `0.0` 辅助*（`100%` 纯原版 `25°` 机载相机）下独立收敛；（ii）*正面步态锚定正则*（`anchor_loss` 全程紧密受控于 `1.0×10⁻⁵ → 4.4×10⁻³`，使正面起脚朝向误差稳守 `4.47°` 而杜绝螃蟹步）；（iii）*V2 区内再触球与正面起脚塑形*：鼓励受控入区、区内二次触球（每 20 更新窗口 `retouch_bonuses` 从 `59 → 670`）、正面区内释放（`73 → 1,085`）以及射后 `0.42 s` 稳态直立。


== 原始训练记录
发布的学生权重来自第 700 次更新，末轮视觉辅助系数为零。下图由归档 GPU 日志生成，展示训练分布上的表现。第 2 节另行报告固定种子下的闭环评测。

#figure(image("figs/rs_fig2_training_curves.pdf", width: 95%), caption: [原始训练中记录的成功率、视觉辅助及策略正则项。])

#pagebreak()
#set text(size: 9.35pt)
#set par(leading: 0.59em)

= 闭环评测

#tag[MuJoCo 3.17.0   ·   PyTorch 2.9.0 CPU   ·   #data.renderer]

== 初态、传感器与事件顺序

足球在 x = 4.5 m 处静止。最终任务考察拿球后的运球与射门，前期移动来球实验单独讨论。公开程序只在初始化时采样一次视觉延迟（#data.delay.first() 个控制帧），每局按种子重置可见性与噪声，并用同种子的独立随机流生成初态。原生观测含延迟带噪的球特征以及本体状态。裁判在每个物理步检查远端手臂触球和整球过线，使用插值判断首次边界事件。进球后跌倒仍计入进球数。

== 严格成功条件

足部触球后，必须连续 0.20 s 直立控球，人球间距小于 0.80 m，球速低于 1.50 m/s。入区时需向前推进至少 0.60 m、人球间距不超过 0.85 m，且球在目标区内。有效踢球要求足部冲量至少 0.01 N·s、朝门速度增量至少 0.05 m/s，朝门速度大于 0.20 m/s。最后一次有效踢球须在入区后从区内开始，朝向误差小于 0.45 rad，合法进球后 0.42 s 内不能触发高度跌倒判定。“区内触球”列统计入区后至少一次有效区内踢球。

原始组、留出组、开发组分别从 1890000、1891000、1892000 起连续取 20 个种子。正式集仅包含前两组。

#scores(false, true)

#figure(image("figs/rs_fig3_ablations_uncertainty.pdf",width: 96%), caption: [实测比例及描述性 95% Wilson 区间。表中各小计所含样本有重叠。])

正式集严格成功率的区间为 *#interval(f)*。严格成功局最后一脚的朝向误差中位数为 #fmt(f.median_heading_err_deg)°。有有效区内踢球的局中，首次区内踢球的朝向误差中位数为 #fmt(f.median_first_zone_heading_deg)°。正式集跌倒种子为 #if f.fall_seeds.len()>0 {f.fall_seeds.map(str).join(", ")} else {"无"}。

#pagebreak()
#set text(size: 9.1pt)
#set par(leading: 0.53em)

= 历史对照与局限

下表保留交接时的历史方法对照。原始组与留出组的计数依次为入区、区内进球和跌倒。早期方法的指标口径存在差异。V2 行属于旧版评测，*本次闭环结果见第 3 页*。

#block[
#set text(size: 7.3pt)
#set par(justify: false)
#table(
  columns: (2.40fr, 0.88fr, 0.96fr, 0.96fr, 0.80fr, 1.46fr),
  align: (left, left, right, right, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 15 { rgb("#eff6ff") } else if row == 9 { rgb("#fefce8") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.3pt, y: 2.1pt),
  [*方法变体*], [*传感模式*], [*原始 20* \ (入区/区进/倒)], [*留出 20* \ (入区/区进/倒)], [*中位球速* \ (m/s)], [*核心实验结论*],
  [0. 带球入区并等球停稳], [真值状态], [13 / 0 / 0], [—], [—], [零滚动摩擦（`0.76 m/s`）：`0/20` 停稳],
  [1. 匀速盲区外推控制], [原版 25°], [14 / 2 / 10], [12 / 5 / 6], [1.24–1.27], [`8.5 cm` 盲区触球定位误差],
  [2. 回拉重看盲区走廊], [原版 25°], [14 / 0 / 0–2], [15 / 0 / 1–2], [—], [盲区带横向漂移（`7/8` 偏出）],
  [3. 特权 2D DDPG 教师], [真值球位], [14 / 6 / 0], [14 / 8 / 3], [3.31 / 3.98], [证实滚球动态射门可行（`14/40`）],
  [4. 特权 22D PPO 教师], [真值球位], [14 / 7 / 2], [14 / 7 / 2], [4.94 / 5.47], [提供 120 精选演示与 DAgger 标注],
  [5. 随机初始化筛选 BC], [全局球位], [6 / 0 / 15 (dev)], [—], [—], [严重离线分布偏移，无进球],
  [6. R1 学生直接 PPO], [全局球位], [0 / 0 / 1], [0 / 0 / 0], [—], [跌倒重罚下坍缩为原地静止站立],
  [7. 迭代 DAgger R1 → R4], [全局球位], [12 / 4 / 8], [16 / 6 / 4], [1.72 / 5.03], [倾角加权使留出跌倒减少 `2/3`],
  [8. DAgger R5（全局上限）], [全局球位], [15 / 9 / 7], [15 / 5 / 7], [2.22 / 3.21], [无盲区上限（`14/40`，峰速 `7.15`）],
  [9. 原版 25° `VisionPolicy`], [原版 25°], [16 / 1 / 11], [15 / 1 / 15], [1.21 / 1.26], [`31/40` 入区，受限于盲区起脚],
  [10. 原版 25° `GRU+AuxHead`], [原版 25°], [0 / 0 / 14], [0 / 0 / 18], [—], [循环隐藏态漂移（`8.6–9.3 cm` 误差）],
  [11. 广角 `48°/120°` DAgger], [广角相机], [13 / 2 / 9], [13 / 3 / 12], [峰速 6.81], [消除盲区使区内进球 `2.5×`（`5/40`）],
  [12. 未锚定 GPU RL], [原版 25°], [17 / 9 / 1], [18 / 6 / 0], [1.10 / 1.91], [出现侧身“螃蟹步”奖励作弊],
  [13. 策略锚定 GPU RL V1], [原版 25°], [19 / 1 / 0], [19 / 1 / 1], [0.79 / 0.79], [恢复正面 `4.56°`，入区过快仅 `3/40` 踢],
  [*14. 最终 V2（`RouteStudent`）*], [*原版 25°*], [*17 / 8 / 0*], [*17 / 12 / 0*], [*1.01 / 1.37*], [*40/40 合法球、20/40 区进、0/60 倒、4.47°*],
)
]

== 结果解读与失败分析

原汇总的两组严格成功数为 8 与 12，正式集入区 34 次，含开发组严格成功 33 次，未记录跌倒。交接文件缺少最终版初始化程序和逐局轨迹。公开评测采用明确、可复核的初态流程。正式集合计相同也可能掩盖分组差异。发布参考记录中，种子 1890009 进球后跌倒，该局计入进球，未计入严格成功。

入区与有效区内踢球之间的差距揭示了控球难点。机器人可把球带入区域，却未必能在球滚出区域前向球门有效踢出。因此本版分别记录入区、至少一次区内踢球与最后一次有效踢球。20 个开发种子用于选模。Wilson 区间仅描述这一初态分布下的 40 个正式样本。原始 V2 训练和历史消融不在本次复现范围内。


= 参考文献

#set par(hanging-indent: 1.5em, leading: 0.52em)
#text(size: 7.9pt)[
  [1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," _arXiv:1707.06347_, 2017.

  [2] T. P. Lillicrap et al., "Continuous Control with Deep Reinforcement Learning (DDPG)," in _ICLR_, 2016.

  [3] S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," in _AISTATS_, 2011.

  [4] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," in _Robotics: Science and Systems (RSS)_, 2018.

  [5] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," in _IEEE/RSJ IROS_, 2012; and Google DeepMind, _MuJoCo Warp (v3.17.0)_, 2025.

  [6] MohismLab, _Master Project Q1 Robot Soccer_ (`q1_soccer.xml`, `BoundedSoccerPlayer`, and `q1-course-evaluation-v3`), GitHub, 2026.
]
