#let res = json("results.json")
#let v2 = res.receive_v2
#let v3 = res.receive_v3
#let r2o = v2.original
#let r2h = v2.held
#let r2f = v2.formal
#let r2a = v2.all
#let r3o = v3.original
#let r3h = v3.held
#let r3f = v3.formal
#let r3d = v3.dev
#let r3a = v3.all
#let f2(x) = if x == none { "—" } else { str(calc.round(x, digits: 2)) }
#let f3(x) = if x == none { "—" } else { str(calc.round(x, digits: 3)) }
#let zcell(r) = str(r.controlled_entry) + " / " + str(r.frontal_zone_goal) + " / " + str(r.fell)
#let zrate(r) = str(r.frontal_zone_goal) + "/" + str(r.n) + " (" + str(r.pct) + "%)"
#let srate(r) = str(r.stopped_goals) + "/" + str(r.frontal_zone_goal) + " (" + str(r.stopped_rate_pct) + "%)"

#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.42cm),
  numbering: "1",
  header: align(right)[#text(size: 7.4pt, fill: luma(110))[运球到指定位置并射门 —— 独立技术报告]],
)
#set text(
  font: "Noto Sans CJK SC",
  lang: "zh",
  region: "cn",
  size: 8.15pt,
  fill: rgb("#0f172a"),
)
#set par(justify: true, leading: 0.50em)
#show table: set par(justify: false)
#set heading(numbering: "1.1")
#set figure(supplement: [图])

#show heading.where(level: 1): it => {
  v(0.45em)
  text(size: 10.1pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  v(0.13em)
  line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))
  v(0.16em)
}
#show heading.where(level: 2): it => {
  v(0.30em)
  text(size: 8.85pt, weight: "bold", fill: rgb("#1e3a8a"))[#it]
  v(0.09em)
}

// ======================== 标题栏 ========================
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.75pt + rgb("#cbd5e1"),
  radius: 4pt,
  inset: 8.5pt,
)[
  #align(center)[
    #text(size: 12.2pt, weight: "bold", fill: rgb("#0f172a"))[
      运球到指定位置并射门：\ 启元 Q1 在原版 25° 机载视觉下的目标区发力射门与射后闭环刹停
    ]
    #v(0.30em)
    #text(size: 8.4pt, fill: rgb("#334155"))[
      *作者：* Zhu Ruijie（`MC65809`） #h(1.2em) | #h(1.2em)
      *拓展任务：* 运球到指定位置并射门（Dribble to Target Zone and Shoot）
    ]
  ]
]

#v(0.32em)
#block(width: 100%, fill: rgb("#ecfdf5"), stroke: 0.5pt + rgb("#6ee7b7"), radius: 3pt, inset: 6.5pt)[
  #text(size: 8.0pt)[
    *摘要 ——* 本文面向 22 自由度启元 Q1 人形机器人在严格未修改 MuJoCo 物理与传感环境（`q1_soccer.xml`、`Q1.yaml`）中的 *运球到指定位置并射门（Dribble to Target Zone and Shoot）* 任务，提出一套由物理诊断驱动的端到端学习与控制框架。受控物理测量首先揭示了原版仿真器的两大结构性约束：（1）球地滚动阻力近乎为零（`-4×10⁻⁶` 至 `-9×10⁻⁶ m/s²`），被动“等球停稳”完全不可行（`0/20`）；（2）固定下倾 `25°` 机载相机存在 `0.75 m` 近距盲区（`0.45 m` 内可见率 `< 1%`）与 `≈ 0.12 s` 延迟。在路线 A 模块化路点流水线（落地感知刹车将独立射后站立进球由 `1/5–2/5` 提升至 `4/5`）与 5 轮迭代 DAgger 基础上，路线 B 利用两阶段策略锚定 GPU 并行 RL（`mujoco-warp`）训练单一紧凑有限时窗网络 `RouteStudent`（`401K` 参数、`1.61 MB`、单核 CPU `< 0.3 ms/tick`、零状态机）。在锁定 V2 锚点（正式 40 种子标准区内进球 `20/40 = 50.0%`，模式 B 射后停稳率 `0%`，末速 `0.212 m/s`）之后，最终 *V3 Power-Stop* 阶段全程保持 *0% 视觉辅助*，综合引入分阶段策略锚定（`1.0 → 0.10 → 0.0`）、瞄准加权发力射门与滚出惩罚、5 维非对称评论家扩展以及平滑阶跃落地-刹车斜坡。在 40 组正式基准种子（`20` 原始 + `20` 留出）的 *100% 原版 `25°` 机载视觉*评测中，V3 Power-Stop 取得 *29/40（72.5%）* 严格标准正面区内进球（全 60 种子 *46/60 = 76.7%*）、*40/40（100%）* 合法进球、模式 A（`0.42 s`）与模式 B（`1.50 s` 闭环刹停）均 *0/40* 跌倒、*2.29°* 中位正面朝向误差、*1.52 m/s* 中位（峰值 *2.24 m/s*）进球球速，以及 *18/29（62.1%）* 五项全达标闭环停稳（进球后末速中位数降至 *0.009 m/s*，较 V2 降低 *24.4×*）。
  ]
]

= 框架设计

== 控制与学习问题建模

所有实验严格保持上游启元 Q1 足球环境零改动（`q1_soccer.xml`、`Q1.yaml` 及共计 `88` 个受保护文件训练前后均通过 SHA-256 校验），以 `50 Hz` 控制频率（$Delta t_"ctrl" = 0.02$ s）驱动 `500 Hz` MuJoCo 物理仿真（`10` 个子步），完整保留原版 PD 限幅与 `50×79` 因果传感历史缓冲区。

*物理与传感根因表征。* 受控滚球与视角测量揭示了决定网络与奖励设计的两大约束：
1. *足球近零滚动阻力：* 在 `0.3、0.5、0.7 m/s` 初速下自由滚动 `11.98 s`，实测线性减速度仅为 `-4×10⁻⁶` 至 `-9×10⁻⁶ m/s²`（`condim = 3`，`ball_free damping = 0`）。轻推足球等待其自然停在目标区内的成功率为 `0/20`，因此任务必须建模为*受控运球入区并衔接行进间正面起脚*。
2. *原版 `25°` 机载相机盲区与延迟：* 因 `head_link` 与 `torso_link` 刚性固连，固定 `25°` 相机在 `0.45 m` 内几乎失明（可见率 `< 1%`），行走姿态下需 `≥ 0.75 m` 才达 `≈ 90%` 可见率，且伴随 `≈ 6` 帧（`0.12 s`）延迟、高斯观测噪声与 `10%` 丢帧。

*双路线递进建模与 A/B 双模式评测协议：*
- *路线 A —— 模块化路点流水线（`RUN → RECEIVE → ALIGN → SHOOT → POST_KICK_RECOVER`）：* 机器人自路点 `(4.6, 0.0) m` 后方 `0.90–1.10 m` 起跑至 `0.25 m` 门限，缓冲外部滚动来球（`0.52–0.70 m/s`），绕行进入实测击球包络（`dx ∈ [0.21, 0.47] m`，`dy ∈ [-0.15, 0.00] m`），完成确认起脚并触发落地感知射后刹车。
- *路线 B —— 端到端运球到指定位置并射门（最终部署基准）：* 球初始于 `x_ball = 4.5 m`（机器人距球后方 `0.70 m`，横向 `±0.24 m`、偏航 `±0.055 rad`、球偏 `±0.10 m`），*单一机载策略*仅读取原版 `25°` 相机历史，需在受控条件下（已触发脚触球、推进 `≥ 0.60 m`、`gap ≤ 0.85 m`、首入目标区球速 `≤ 1.00 m/s`、正面朝向误差 `< 0.45 rad`）将球运入指定目标区 `[5.5, 0.0] ± [0.35, 0.35] m`，于区内完成确认*正面起脚*（脚冲量 `≥ 0.01 N·s`、`Δv_goal ≥ 0.05 m/s`、`v_goal > 0.20 m/s`、朝向误差 `< 0.45 rad`）并打入合法进球（`x ≥ 7.10 m`、`|y| ≤ 1.20 m`、`z ≤ 0.90 m`、零手球）。每局同步采用两套闭环评测模式：*模式 A（`0.42 s`）* 沿用 V2 进球后直立核验；*模式 B（`1.50 s`）* 在进球后由同一原版 `StudentControl` 网络继续闭环运行 `1.50 s`（零冻结帧），仅当末尾连续 `20` 帧（`0.40 s`）同时满足直立度 `> 0.88`、质心高度 `> 0.34 m`、平面平移速度 `< 0.12 m/s`、偏航角速度 `< 0.25 rad/s` 与平均关节角速度 `< 0.45 rad/s` 五项阈值时才计为*完全停稳*。

#figure(
  image("figs/tzs_fig1_architecture.pdf", width: 100%),
  caption: [*运球到指定位置并射门*渐进框架：从物理/传感诊断、路线 A 模块化路点流水线与落地感知恢复、5 轮正面 DAgger、V2 视觉退火锚点，演进至最终 *V3 Power-Stop* 全程零视觉辅助 GPU RL（分阶段策略锚定 + 平滑阶跃射后刹车）。],
)

== 网络架构、观测空间与动作空间

*路线 A 模块化组件。* 包括 `ReceivePolicy`（PPO `93→64→64→12` 腿部残差，`0.18 tanh(·)`，`5` 步保持）、`ShotAlignment`（`0.68–0.90 m` 分段径向绕位弧与速度方向反馈）、`ShotDDPG`（`79→64→2` 航向与幅值微调，`8` 步宏步）及 `LandingGate`（等待摆动腿触地后启动制动）。

*路线 B 单一部署网络（`RouteStudent`，`401,238` 参数，`1.54 MB`）。* 为根除多模块状态切换脆弱性并严守原版 `50×79`（`50 Hz` 下完整 `1.00 s`）传感接口，V2 与 V3 部署完全一致的紧凑有限时窗 MLP，对 `50` 帧历史做确定性多尺度时序池化——最新 `8` 帧原值 `H[0:8]`（`0–0.16 s`）、中段 `6` 组每 `3` 帧均值 `H[8:26]`（`0.16–0.52 s`）及远段 `2` 组每 `12` 帧均值 `H[26:50]`（`0.52–1.00 s`）——压缩为 `16×79 = 1,264` 维输入：
$ x_t = "Pool"_(8,6 times 3,2 times 12)(H_t) in RR^(1264) arrow.r "Linear"(1264, 256) arrow.r "LayerNorm" arrow.r "SiLU" arrow.r 192 arrow.r "SiLU" arrow.r 128 arrow.r "SiLU" arrow.r a_t in RR^(22). $
*设计依据：* 早期循环架构（`GRU + AuxHead`）因 `8.6–9.3 cm` 盲区定位误差在隐藏状态中不断累积而发生严重闭环崩溃（`32/40` 跌倒）。覆盖完整 `1.00 s` 的多尺度池化既能借远段 `0.52–1.00 s` 槽位保留球进入 `0.75 m` 盲区前的运动记忆，又通过近段 `0–0.16 s` 保持高频直立平衡控制，从结构上截断误差漂移且单核 CPU 耗时低于 `0.3 ms/tick`。V3 训练端另设 *非对称评论家*（`96→256→192→1`，LayerNorm-ELU），仅在训练期向 `91D` 基础评论家状态拼接 `5` 维射后特征 `[had_zone_release, min(t_post/75, 1), v_xy, |ω_z|, min(stopped_frames/20, 1)]`，准确估计 `1.50 s` 刹车回报而不改动推理端演员。

== V2 视觉退火锚点与 V3 Power-Stop 策略锚定 GPU RL

*从筛选 BC / 5 轮 DAgger 到 V2 锁定锚点。* 随机初始化的 `RouteStudent` 先由特权 `22D` PPO 滚球教师精选的 `120` 条演示与 `5` 轮在线 DAgger（剔除跌倒帧并加权轻倾恢复）建立正面步态先验；V2 策略锚定 GPU RL（`700` 更新、`2,294 万` 步、`16.4 min`）在前 `150` 轮将近球视觉辅助由 `0.50` 线性退火至 `0.00` 后再纯原版相机训练 `550` 轮，取得 `20/40` 标准区内进球与 `0/40` 跌倒，但仍存在 `14/40` 球滚穿目标区未补踢及 `0/20` 模式 B 停稳（末速 `0.212 m/s`）。

*V3 Power-Stop 纯原版相机 GPU RL（全程 `vision_assistance = 0.0`）。* 从锁定 V2 u700（`8e01735f...`）热启动并将其保留为冻结参考锚点 $mu_"V2"$，V3 在 `1,024` 并行 GPU 环境（`32` 步时域 = `32,768` 步/更新，相关探索噪声 `ρ = 0.65`，PPO 截断 `0.18`，余弦学习率 `4×10⁻⁵ → 8×10⁻⁶`，`std = 0.07`，`λ_anc = 0.028`）中全程零视觉辅助训练，引入三项关键机制：
1. *分阶段策略锚定权重（`w_anc(s_t)`）：* 最小化 $cal(L)_"PPO" + lambda_"anc" EE_t space [w_"anc"(s_t) norm(mu_theta(x_t) - mu_"V2"(x_t))^2]$，入区前取 $w_"anc" = 1.0$（稳固 V2 正面运球入区），入区起脚前降至 $w_"anc" = 0.10$（释放区内发力挥腿自由度），射门离脚后彻底清零 $w_"anc" = 0.0$（解除 V2 射后前滑惯性束缚，让网络自主学会闭环完全刹停）。
2. *瞄准加权发力射门与滚出目标区惩罚：* 首次确认区内正面再触球（`Δv_goal ≥ 0.25 m/s`、`heading < 0.45 rad`）奖励 $r_"shot" = bb(1)_"stable" (4.0 + "aim" (3.5 v + p_"pow" max(v - 1.6, 0)^(1.5)))$，其中 $"aim" = exp(-0.5 (y_"proj" / 0.70)^2)$ 按球速投影至球门线中心加权（第 1 轮 `p_pow = 2.5`）；若球在受控入区后未触发区内起脚即滚出远边界 `x > 5.85 m`，立即施加 `-2.0` 滚出惩罚，直击 V2 的 `14/40` 滑过目标区痛点。
3. *平滑阶跃落地-刹车斜坡与五项停稳奖励：* 离脚后先预留 `delay = 12` 帧（`0.24 s`）优先稳住摆腿落地直立姿态，再经 `16` 帧（`0.32 s`）三次平滑阶跃 $sigma(tau) = 3 tau^2 - 2 tau^3$ 过渡至全闭环刹车项：
$ r_"brake" = 0.115 bb(1)_"stable" e^(-8 v_(x y)^2 - 2 omega_z^2) + 0.06 bb(1)_("stop">0) - 0.105 v_(x y) - 0.022 |omega_z| - 0.004 overline(dot(q)^2) - 0.015 norm(Delta a)^2 - 0.12 overline((q - q_0)^2), $
并在 `75` 帧（`1.50 s`）射后窗口结束时叠加终局奖励 `22 + 3 v_shot + 8 · 1[stopped_frames ≥ 20]`。

= 数据、实验与消融分析

== 划分隔离、合规校验与纯开发集筛选

全部 `88` 个受保护上游文件（含 `q1_soccer.xml`、`Q1.yaml` 与网格配置）训练前后经 SHA-256 哈希锁确认零改动（`compliance.json`），本仓库配套 `107` 项自动化测试全部通过（`100` 项模块测试 + `7` 项发布一致性测试，含 `8` 项子测试；上游归档开发日志 `pytest-final.txt` 记录 `124` 项）。评测集严格互斥：路线 A 包含 `5` 组配对端到端种子（`1921101–1921105`）、`12` 组独立接球种子（`1950000+`）与 `5` 组独立切换恢复状态；路线 B 划分 `60` 个互斥种子——*开发筛选集* `1892000–1892019`（`20`）、*正式原始集* `1890000–1890019`（`20`）与 *正式留出集* `1891000–1891019`（`20`）。

*两轮训练与严格纯开发集锁定。* 第 1 轮（`u = 1..600`，`1,966 万` 步，`17.6 min`，种子 `61730001`）使开发集标准区内进球从 `u100` 的 `11/20`（停稳 `0%`）稳步跃升至 `u600` 的 *`17/20`*（停稳 *`64.7%`*、末速 `0.007 m/s`、朝向 `1.51°`、A/B 零跌倒）。第 2 轮（`u = 601..900`，`+983 万` 步，`7.9 min`，种子 `61730002`，提高射速权重 `7.5 v`、`p_pow = 4.5`、跌倒罚 `-10`）虽将 `u700` 开发集进球球速推高至 `1.75 m/s`（`4` 球 `≥ 2 m/s`），但损失了 `1–2` 局区内进球（`15–16/20`）且停稳率回落至 `31–53%`。按预设词典序开发集排序规则（`selection.json`），最终在触碰正式 40 集之前锁定 *`round1/ppo-00600.pt`*（`bed32aaf...`）为唯一最终模型（图 2）。

#figure(
  image("figs/tzs_fig2_training_curves.pdf", width: 99%),
  caption: [*(a)* 全程零视觉辅助 V3 Power-Stop GPU RL 在第 1 轮（`1,966 万` 步，`17.6 min`）与第 2 轮（`+983 万` 步，`7.9 min`）中的训练进程，分阶段锚定损失始终有界（`< 4.7×10⁻³`）。*(b)* 互斥开发集（`n = 20`，`1892000–1892019`）逐检查点筛选：`round1/ppo-00600` 同时取得最高区内进球（`17/20`）、最高停稳率（`64.7%`）、`0.007 m/s` 末速与零跌倒，于正式集评测前严格锁定。],
)

#pagebreak()
== 全部 16 类方法变体定量对比

表 1 汇总了在配对正式 40 种子基准（`Original 20` + `Held-Out 20`）上评测的全部 `16` 类基线、诊断、消融、V2 锚点与最终 V3 Power-Stop 的演进轨迹：

#block[
#set text(size: 7.35pt)
#table(
  columns: (2.36fr, 0.85fr, 0.94fr, 0.94fr, 0.85fr, 1.52fr),
  align: (left, left, right, right, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 16 { rgb("#ecfdf5") } else if row == 15 { rgb("#eff6ff") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.1pt, y: 1.95pt),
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
  [11. 广角 `48°/120°` DAgger], [广角相机], [13 / 2 / 9], [13 / 3 / 12], [峰速 6.81], [独立隔离盲区代价（`2.5×` vs. `25°`）],
  [12. 未锚定 GPU RL], [原版 25°], [17 / 9 / 1], [18 / 6 / 0], [1.10 / 1.91], [出现侧身“螃蟹步”奖励作弊],
  [13. 策略锚定 GPU RL V1], [原版 25°], [19 / 1 / 0], [19 / 1 / 1], [0.79 / 0.79], [恢复正面 `4.56°`，入区过快仅 `3/40` 踢],
  [14. V2 锚点（`RouteStudent`，实测）], [原版 25°], [#zcell(r2o)], [#zcell(r2h)], [#(f2(r2f.median_scoring_speed_m_s) + " (峰 " + f2(r2f.peak_x5_speed_m_s) + ")")], [#raw(str(r2f.frontal_zone_goal) + "/40") 区进、#raw(str(r2f.fell)) 倒、#raw(str(r2f.stopped_rate_pct) + "%") 停稳（#raw(f3(r2f.median_mode_b_final_speed_m_s) + " m/s")）],
  [*15. 最终 V3 Power-Stop（实测）*], [*原版 25°*], [*#zcell(r3o)*], [*#zcell(r3h)*], [*#(f2(r3f.median_scoring_speed_m_s) + " (峰 " + f2(r3f.peak_x5_speed_m_s) + ")")*], [*#(str(r3f.frontal_zone_goal) + "/40") 区进、A/B #(str(r3f.fell) + "/" + str(r3f.extended_fell)) 倒、#(str(r3f.stopped_rate_pct) + "%") 停稳、#(f3(r3f.median_mode_b_final_speed_m_s) + " m/s")*],
)
]

== V2 与 V3 逐项对比消融及不确定性分析

表 2 给出了 V2 与 V3 Power-Stop 在模式 A 与模式 B 下的同种子配对对比：

#block[
#set text(size: 7.6pt)
#table(
  columns: (2.05fr, 0.72fr, 0.96fr, 0.72fr, 0.76fr, 0.96fr, 0.84fr, 0.94fr),
  align: (left, right, right, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 6 { rgb("#ecfdf5") } else if row == 3 { rgb("#eff6ff") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.0pt, y: 2.2pt),
  [*策略与划分*], [*合法球*], [*标准区内进球*], [*跌倒 A/B*], [*朝向 °*], [*进/峰速 m/s*], [*末速 m/s*], [*模式 B 停稳*],
  [V2 原始集（`n=20`）], [#(str(r2o.legal_goal) + "/20")], [#zrate(r2o)], [#(str(r2o.fell) + " / " + str(r2o.extended_fell))], [#(f2(r2o.median_first_zone_heading_deg) + "°")], [#(f2(r2o.median_scoring_speed_m_s) + " / " + f2(r2o.peak_x5_speed_m_s))], [#f3(r2o.median_mode_b_final_speed_m_s)], [#srate(r2o)],
  [V2 留出集（`n=20`）], [#(str(r2h.legal_goal) + "/20")], [#zrate(r2h)], [#(str(r2h.fell) + " / " + str(r2h.extended_fell))], [#(f2(r2h.median_first_zone_heading_deg) + "°")], [#(f2(r2h.median_scoring_speed_m_s) + " / " + f2(r2h.peak_x5_speed_m_s))], [#f3(r2h.median_mode_b_final_speed_m_s)], [#srate(r2h)],
  [V2 正式 40 总计], [#(str(r2f.legal_goal) + "/40")], [#zrate(r2f)], [#(str(r2f.fell) + " / " + str(r2f.extended_fell))], [#(f2(r2f.median_first_zone_heading_deg) + "°")], [#(f2(r2f.median_scoring_speed_m_s) + " / " + f2(r2f.peak_x5_speed_m_s))], [#f3(r2f.median_mode_b_final_speed_m_s)], [#srate(r2f)],
  [V3 原始集（`n=20`）], [#(str(r3o.legal_goal) + "/20")], [#zrate(r3o)], [#(str(r3o.fell) + " / " + str(r3o.extended_fell))], [#(f2(r3o.median_first_zone_heading_deg) + "°")], [#(f2(r3o.median_scoring_speed_m_s) + " / " + f2(r3o.peak_x5_speed_m_s))], [#f3(r3o.median_mode_b_final_speed_m_s)], [#srate(r3o)],
  [V3 留出集（`n=20`）], [#(str(r3h.legal_goal) + "/20")], [#zrate(r3h)], [#(str(r3h.fell) + " / " + str(r3h.extended_fell))], [*#(f2(r3h.median_first_zone_heading_deg) + "°")*], [#(f2(r3h.median_scoring_speed_m_s) + " / ") *#f2(r3h.peak_x5_speed_m_s)*], [*#f3(r3h.median_mode_b_final_speed_m_s)*], [#srate(r3h)],
  [*V3 正式 40 总计*], [*#(str(r3f.legal_goal) + "/40")*], [*#zrate(r3f)*], [*#(str(r3f.fell) + " / " + str(r3f.extended_fell))*], [*#(f2(r3f.median_first_zone_heading_deg) + "°")*], [*#(f2(r3f.median_scoring_speed_m_s) + " / " + f2(r3f.peak_x5_speed_m_s))*], [*#f3(r3f.median_mode_b_final_speed_m_s)*], [*#srate(r3f)*],
)
]

#text(size: 7.6pt, fill: rgb("#475569"))[_路线 A 模块化消融：_ 落地感知刹车将独立射后站立进球从专家 `1/5 → 4/5`、DDPG `2/5 → 4/5`（球速 `5.9–6.3 m/s`）；`0.20 s` 混合窗与分段径向绕位使序列进球翻倍至 `2/5` 且 `0/5` 跌倒、峰值 `5.15 m/s`。]

#figure(
  image("figs/tzs_fig3_ablations_uncertainty.pdf", width: 100%),
  caption: [*(a)* 正式 40 种子基准上不同传感、记忆、锚定、V2 与 V3 Power-Stop 的配对演进（正面区内进球率 ± Wilson 95% CI vs. 跌倒率）。*(b)* V2 与 V3 在原始、留出、正式 40、全量 60 及模式 B 五项停稳率（`0% → 62.1%`）上的逐项对比。],
)

*不确定性量化与跨划分一致性。* 基于精确 Wilson 95% 二项分布置信区间（图 3）：
- *标准正面区内进球大幅跃升：* V3 将正式 40 种子表现净提升 *`+22.5 pp`*，从 `50.0%`（`20/40`，CI `[35.2%, 64.8%]`）增至 *`72.5%`*（`29/40`，CI *`[57.2%, 83.9%]`*）；全 60 种子净增 *`+21.7 pp`*，由 `55.0%`（`33/60`）升至 *`76.7%`*（`46/60`，CI *`[64.6%, 85.6%]`*）。且*留出集表现高于原始集*（`15/20 = 75%` vs. `14/20 = 70%`，开发集 `17/20 = 85%`），排除筛选过拟合。
- *稳定性、朝向与发力刹停协同收益：* 全 60 种子保持 *`60/60（100.0%）`* 合法进球（CI `[94.0%, 100.0%]`）与模式 A/B 双 *`0/60`* 跌倒（射后跌倒 `0` 例）。离脚后解除策略锚定使模式 B 进球后平面末速降低 *`24.4×`*（`0.212 → 0.009 m/s`，留出集低至 `0.003 m/s`），末态关节角速度降低 *`22×`*（`0.991 → 0.045 rad/s`），五项全达标停稳率达 *`18/29（62.1%）`*（CI `[44.0%, 77.3%]`，中位达标耗时 `1.671 s`）；同时正面朝向误差减半（`4.47° → 2.29°`），进球末脚球速由 `1.24` 提至 `1.52 m/s`（`≥ 2.0 m/s` 劲射由 `0` 局增至 `5` 局）。

= 深度讨论

== 失败案例细致剖析

1. *V3 正式集未获标准区内进球标签的样本（`11/40`，较 V2 的 `20/40` 减少近半）：* 正式集上零例跌倒（`0/40`）、零例射偏（`40/40` 合法破门）且零例手球。最关键的是，V3 引入的 `-2.0` 滚出惩罚与瞄准加权再触球塑形将 V2 最主要的失败模式——受控入区后未在区内补踢而径直滑过目标区——从 *`14/40` 压降至仅 `2/40`*（`1890003`、`1891019`），使受控入区后的区内进球转化率高达 *`93.5%`（`29/31`）*。其余 `9/40` 局未能触发严格的 `ZoneControl` 入区门限（接近阶段轻触横向或控球时长边界），但全部 `9/9` 仍打入合法进球（其中 `4/9` 甚至在 `[5.15, 5.85] m` 区域内完成了确认起脚）。
2. *V3 模式 B 未完全达标停稳的区内进球局（`11/29`）：* 在 `1.50 s` 窗口内未连续 `20` 帧同时满足五项停稳阈值的 `11` 局中，*零例跌倒（`0/29`）*；其中 `7/11` 已将平面速度刹至 `0.11 m/s` 以下（`0.020–0.105 m/s`），仅因轻微偏航角速度（`0.11–0.38 rad/s`）或上身收势关节微动（`0.23–0.54 rad/s`）未能连续满 `20` 帧，仅 `4/29` 保留缓慢前移惯性（`0.14–0.31 m/s`）。
3. *路线 A 模块化未达标样本（`3/5`）：* 种子 `1921101`（`0.387 m/s` 横向来球）追击航向滞后 `35°`；`1921104` 后撤冲出 `0.68–0.90 m` 绕位环（峰距 `2.52 m`）；`1921105` 接球第二次触球赋速 `1.26 m/s` 导致足球提前滚入球门。

== 方法局限性

1. *盲区视觉下的射速与入区率权衡：* 尽管 V3 将中位进球球速提升至 `1.52 m/s`（峰值 `2.24 m/s`，`5` 局 `≥ 2.0 m/s`）且第 2 轮在开发集展示出 `1.75 m/s` 潜力，但在固定 `25°` 相机的 `0.75 m` 近距盲区内继续追求更猛抽射会因 `8–9 cm` 深度不确定性轻微牺牲入区率（`u700` 开发集少 `2` 球）。引入短时程本体里程计局部球位记忆头是兼得 `3+ m/s` 劲射与高入区率的直接方向。
2. *入区门限瓶颈（`9/40` 未触发入区）：* 鉴于受控入区后的转化率已达 `93.5%`（`29/31`），针对大横向偏移开局（`±0.24 m`）加强入区前横向对齐与控球时长塑形，是把 V3 从 `72.5%` 进一步推升至 `90%+` 的首要抓手。
3. *零滚动阻力 Sim-to-Real 鸿沟：* 原版 `q1_soccer.xml` 滚动摩擦几乎为零，轻触即可滑行逾 `2 m`；实机人造草坪存在 `0.3–0.8 m/s²` 滚动减速，后续迁移至真机需加入地面摩擦与滚动阻尼域随机化。

== 算力与数据效率

- *GPU 并行 RL 训练效率：* 基于 `mujoco-warp` 在单张工作站 GPU 上完成 V2 锚点（`2,294 万` 步，`16.4 min`）与 V3 第 1 轮（`1,966 万` 步，`17.6 min` = `1,055.8 s`，吞吐 `≈ 18,600 transitions/s`）总计仅需 *`34.0 min`（`0.57 GPU-h`）*，第 2 轮（`983 万` 步）仅 `7.9 min`。以 V2 为热启动与分阶段锚点既杜绝了探索崩溃，又实现了全程纯原版 `25°` 机载相机高效微调。
- *轻量部署与推理开销：* `RouteStudent` 保持 *401,238 参数（`1.61 MB` float32）* 极简结构，单核 CPU 耗时低于 *`0.3 ms/tick`*（快于 `50 Hz` `20 ms` 实时预算 `65×` 以上），无需 GPU 或 OpenGL 即可在原生 Linux 与 Windows WSL2 下 `30 s` 内完成全 40 种子闭环核验。

#v(0.32em)
= 参考文献

#set par(hanging-indent: 1.5em, leading: 0.50em)
#text(size: 7.9pt)[
  [1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," _arXiv:1707.06347_, 2017.

  [2] T. P. Lillicrap et al., "Continuous Control with Deep Reinforcement Learning (DDPG)," in _ICLR_, 2016.

  [3] S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," in _AISTATS_, 2011.

  [4] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," in _Robotics: Science and Systems (RSS)_, 2018.

  [5] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," in _IEEE/RSJ IROS_, 2012; and Google DeepMind, _MuJoCo Warp (v3.17.0)_, 2025.

  [6] MohismLab, _Master Project Q1 Robot Soccer_ (`q1_soccer.xml`, `BoundedSoccerPlayer`, and `q1-course-evaluation-v3`), GitHub, 2026.
]
