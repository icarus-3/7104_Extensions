#import "metrics.typ": *
#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.45cm),
  numbering: "1",
  header: align(right)[#text(size: 7.4pt, fill: luma(110))[DSPS：运球 S 型绕杆并射门 —— 独立技术报告]],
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
    #text(size: 12.6pt, weight: "bold", fill: rgb("#0f172a"))[
      DSPS：面向启元 Q1 人形机器人的端到端视觉-惯性运球 S 型绕杆、射门与抗扰动恢复
    ]
    #v(0.32em)
    #text(size: 8.4pt, fill: rgb("#334155"))[
      *作者：* Long Yongtu（`MC64648`） #h(1.2em) | #h(1.2em)
      *拓展任务：* DSPS（Dribble around poles and take a shot，运球 S 型绕杆并射门）
    ]
  ]
]

#v(0.35em)
#block(width: 100%, fill: rgb("#eff6ff"), stroke: 0.5pt + rgb("#93c5fd"), radius: 3pt, inset: 7pt)[
  #text(size: 8.1pt)[
*摘要*　我们训练 Q1 人形机器人仅依靠 32 × 32 机载图像、关节与惯性观测完成绕杆、射门和站稳。通过引入动作先验的特权 PPO 教师，为循环视觉学生提供训练标签。在 PyTorch 2.9.0 CPU 与 Mesa llvmpipe 环境中，最终策略通过注册集 *#ratio(a)*、随机起点 *#ratio(d.unseen_generalized_128)*、单次强扰动 *#ratio(d.extreme_stress_64)*。本文单列曾参与验证的子集，并与原 GPU 渲染记录对照。
  ]
]

= 框架设计

== 控制与学习问题建模

22 自由度启元 Q1 人形机器人（$n_q = 29, n_v = 28, n_u = 22$，叠加 6 自由度自由滚动足球）以 `50 Hz` 控制频率（$Delta t_"ctrl" = 0.02$ s）运行于 `500 Hz` MuJoCo 物理仿真器之上（$Delta t_"sim" = 0.002$ s，每控制步 `10` 个物理子步）。每个子步中，策略输出的归一化关节动作 $a_t in [-4, 4]^(22)$ 映射为目标关节角 $q_"des" = q_0 + 0.5 a_t$，并经方向相关的速度-力矩包络限幅 PD 控制器产生驱动力矩：
$ tau_i = "clip"(K_(p,i)(q_("des",i) - q_i) - K_(d,i) dot(q)_i, space tau_"lim"^- (dot(q)_i), space tau_"lim"^+ (dot(q)_i)), $
精确还原 Q1 电机的速度-扭矩特性曲线与全额制动能力。

我们将 *DSPS* 建模为由单一无相位时钟策略统一驱动的五阶段连续控制链（推理端零显式有限状态机切换）：
1. *寻球。* 机器人从球附近启动，随机起点评测覆盖一周的初始朝向。
2. *绕杆。* 机器人和球均须按左、右、左的顺序绕过三根杆，过杆时的有向横向偏移须在 0.23 至 0.85 m 之间。
3. *受扰恢复。* 注册工况向骨盆或球施加冲量。触球节律和控球间距属于训练目标。
4. *切入与射门。* 通过第三根杆后，策略转向球门并将球踢过有效宽度内的门线。
5. *恢复平衡。* 设计目标为射门后站稳 2.50 s。第 2 节给出实际评分门槛及时间容差。


#figure(
  image("figs/dsps_fig1_architecture.pdf", width: 100%),
  caption: [DSPS 两阶段学习架构。*第一阶段* 在 `mujoco-warp` 中基于 8,192 个 CUDA Graph 并行环境训练无相位特权 RL+AMP 教师；*第二阶段* 通过交互式视觉 DAgger 将冻结教师蒸馏至 4.17M 参数的视觉-惯性学生网络，推理端仅使用机载 `25 Hz` `32×32` RGB 与 `50 Hz` 本体/IMU（单核 CPU `1.47 ms/tick`）。],
)


#tag[复现入口]　Windows 双击 `RUN_WINDOWS.cmd`，Linux 执行 `bash reproduce.sh`。入口从冻结权重开始仿真，论文和图表使用当次实测数据。

#pagebreak()
#set text(size: 8.3pt)
#set par(leading: 0.44em)
#show math.equation.where(block: true): set text(size: 7.35pt)

== 网络架构、观测空间与动作空间

*第一阶段特权教师（`TeacherActorCritic` + `AMPDiscriminator`）。* 为将全身动态平衡探索与视觉部分可观测性彻底解耦，教师策略接收 `310D` 局部坐标系观测 $o_t^"priv" = [h_"prop" (5 times 50), space a_(t-1) (22), space g_"task" (38)]$，其中本体历史包含关节角偏移 $q - q_0$、缩放关节角速度 $0.1 dot(q)$、重力投影向量及缩放角速度 $0.25 omega$；局部任务向量 $g_"task"$ 编码机器人本体坐标系下的球位、球速、当前杆与下一杆坐标、人/球相对球门位置、`4D` 阶段独热编码、控球/寻球标志位及进球标志位。非对称评论家额外拼接 `24D` 特权动力学状态（局部线速度、骨盆高度、双足位置/速度/触地标志、杆距、瞬时外推力、球速与站稳进度），构成 `334D` 输入。策略网络采用正交初始化的 `512→256→256→22` ELU MLP（输出层 `0.01` 增益以确保初期平稳站立），配双价值头 $V_"task"$ 与 $V_"AMP"$（`512→256→128→1`）及 Welford 运行归一化器。为在不依赖名义相位时钟的前提下保持自然拟人步态，引入最小二乘对抗运动先验判别器 `AMPDiscriminator`（`106D` 相邻状态转移 $(s_t, s_(t+1)) → 512 → 256 → 1$，SiLU），以 Q1 行走与转向参考片段为专家分布 [2]。

*第二阶段可部署机载视觉-惯性学生（`VisualInertialSlalomShootNet`，`4.17M` 参数）。* 推理部署时*严格屏蔽一切仿真真值与固定相位时钟*，仅读取两路机载传感流：
- *机载视觉流（`25 Hz`，`CAMERA_INTERVAL = 2`）：* 机载 `32×32×3` RGB 帧 $I_t$、帧间时序光流 $Delta I_t = I_t - I_(t-1)$ 与 2 通道归一化像素坐标（`CoordConv`）拼成 `8×32×32` 张量。`CoordFlowVisionEncoder` 提取 `16×16`（`64` 通道）与 `8×8`（`96` 通道）多尺度特征图，在双尺度上执行可微 *Spatial Soft-Argmax*（每尺度 `K = 16` 关键点坐标 + 存在置信度 = `48D`），与全局均值/最大池化特征（`192D`）拼接后投影为 `192D` 视觉表征。在无新图像到达的奇数 `50 Hz` 控制步直接复用缓存的 `192D` 视觉特征，使 CNN 计算量减半。
- *本体感知与惯性流（`50 Hz`，`275D`）：* `5×50` 机载编码器+IMU 历史、`22D` 上步动作、基于机载陀螺仪 $omega_z$ 数值积分的相对偏航编码 $[cos Delta psi_t, sin Delta psi_t]$（$Delta psi_t = sum 0.02 omega_(z,k)$）以及二值 `cam_fresh` 图像更新标志，经 `275→256→256` LayerNorm-SiLU MLP 编码。
- *循环信念状态与瓶颈动作头：* 2 层 `512D` LayerNorm GRU 对 `448D` 视-惯融合特征做跨时序积分，使机器人在大角度转向或球/杆短暂移出视野时仍维持稳定记忆。辅助几何头（`512→256→38`）显式预测 `38D` 局部几何量与阶段/进球概率，其解码结果与循环信念及瞬时本体特征拼接（`512+256+38 = 806D`）送入动作头（`806→512→256→22`），输出 `22D` 目标关节指令。

== 第一阶段 RL+AMP 奖励函数与第二阶段 DAgger 损失设计

*第一阶段非对称 PPO + AMP 目标。* 对任务与风格分别计算 GAE 优势（$gamma_"task" = 0.993, gamma_"AMP" = 0.985, lambda = 0.95$），各自归一化后按 $hat(A)_t = tilde(A)_t^"task" + 0.20 tilde(A)_t^"AMP"$ 加权融合，并以截断 PPO（$epsilon = 0.2$，目标 KL `0.012` 自适应学习率，$|mu| > 3.2$ 动作边界正则，熵权重 `0.0025`）优化。AMP 判别器采用带梯度惩罚（$lambda_"GP" = 5.0$）的 LSGAN 损失，产生风格奖励 $r_t^"AMP" = "clip"(1 - 0.25 (D(s_t, s_(t+1)) - 1)^2, 0, 1)$。复合五阶段任务奖励函数为：
$ r_t^"task" = underbrace(w_s (d_(t-1)^"go" - d_t^"go") + 4.0 Delta d_"ideal" - p_"gap" - p_"spd", "五阶段路点推进与绕三杆前控球约束")
  + underbrace(r_"tap"^"P1,P2" + r_"gate" + r_"scan", "触球节律、绕杆净空与视野寻球") \
  + underbrace(0.45 bb(1)_"tgt" v_"goal" + 10 bb(1)_"strike" + (28 + r_"ctr" + r_"spd") bb(1)_"goal" - p_"net", "阶段 3 切入瞄准与高速射门")
  + underbrace(bb(1)_"hold" (0.30 e^(-8 theta^2) + 0.35 e^(-3.5 v_r^2) + 0.18 e^(-18 Delta z^2) + 0.15 e^(-3 e_q^2) - 0.08 norm(omega)^2), "阶段 4 射后 2.50 s 冷静直立保持")
  - p_"pole" - p_"smooth" + r_"term". $
*设计依据：*（i）*居中触球节律塑形*（在 1、2 号杆弯道内对带内触球自由滚动 `fr ∈ [0.172, 0.235] m` 给予 `+8.0` 奖励并配合 `0.78 m/s` 弯道球速上限）杜绝球未受控滚过障碍杆；（ii）*单向逆时针视野扫描奖励*（当 `cos(face, ball) < 0.58` 时给予 `+0.14 ω_z`）打破 `±180°` 背向开局的左右对称性，使视觉学生继承确定性的转身寻球行为；（iii）*干脆起脚与禁区外停步约束*（在 `x < 6.45 m` 踢出 `v_goal ≥ 1.75 m/s` 射正球时触发 `+10` 一次性奖励，机身超过 `x > 6.20 m` 触发球门禁入惩罚）促使机器人从禁区外发力射门而非带球撞网；（iv）*非对称跌倒惩罚*（射后保持阶段跌倒罚 `-28`，绕杆阶段罚 `-14`）叠加 `+40..50` 完赛奖励，根除射门随挥前倾倒地。热启动时将收敛的三杆绕行教师 `305D` 输入层零填充扩展至 `310D`，既保留了极高精度的三杆控球，又加速了射门与站稳的联合收敛。

*第二阶段交互式视觉 DAgger 损失。* 在线混合/学生闭环采集教师动作标签 $a_t^*$ 与 `38D` 局部任务真值 $y_t^*$（教师介入率 `β = 0.25 → 0.00`），最小化复合监督损失：
$ cal(L)_"DAgger" = underbrace(cal(L)_"act"^"w" (hat(a)_t, a_t^*), "时空加权 Smooth-L1 (" beta_"SL1" "=0.12)") + 0.25 cal(L)_"vel" (Delta hat(a)_t, Delta a_t^*) + 0.50 (cal(L)_"c1" + 1.2 cal(L)_"c2" + 0.35 cal(L)_"stage"^"CE" + 0.25 cal(L)_"bin"^"BCE" + 0.60 cal(L)_"goal"^"BCE"). $
*设计依据：* 腿部与腰部关节（`0..13`）赋予 `1.4×` 权重，优先保障步态平衡与精准触球；时间维在 1/2 号杆绕行关键弧段赋予 `2.2×` 精度权重（消除毫米级触球链断链），射门与站稳阶段赋予 `1.5×` 权重；动作一阶差分 Smooth-L1（`0.25`）抑制 `50 Hz` 高频抖动；`38D` 辅助几何与阶段联合监督强制 `32×32` 视觉编码器与 GRU 形成显式度量级环境信念。


== 原始训练记录
冻结权重和日志来自原始训练。教师使用 8,192 个并行环境，学生从绕杆预训练权重出发，逐轮采集教师标签。下图来自历史日志。修订版的新训练流程在开发集上选模。

#figure(image("figs/dsps_fig2_training_ablations.pdf", width: 89%), caption: [教师训练与学生微调。原版在最后一轮扩大了验证集。])

#pagebreak()
#set text(size: 9.35pt)
#set par(leading: 0.59em)

= 闭环评测

#tag[MuJoCo 3.17.0   ·   PyTorch 2.9.0 CPU   ·   #data.renderer]

== 计分条件

评分器检测机器人和球过三根杆时的横向位置，排除超过 0.05 N 的碰杆接触。球心在 |y| ≤ 1.28 m 内越过 x = 7.05 m 即判进球，此二维判定不检查球高。完全通过还要求在站稳窗口内无跌倒，并在截止时机器人 x < 6.85 m。站稳目标为 2.50 s，时间容差为 0.05 s。若骨盆高度低于 0.25 m、姿态矩阵竖直分量低于 0.55，或前六个广义速度的平方和超过 100，则判跌倒。前两杆触球链为诊断项，连续人球间距未纳入通过条件。

== 注册工况与随机工况

注册集 320 个扰动的时间、目标、速度增量组合互异。*历史训练曾使用主组 96 局进行验证*，先每隔四局抽样，末轮使用整组。剔除该组，其余工况通过 *#ratio(d.other224)*。回归组含名义起点和六个晚期扰动。随机起点种子为 9999，强扰动种子为 7777，每局仅向骨盆或球施加一次强冲量。

#scores(true, true)

#figure(image("figs/dsps_fig3_benchmark_uncertainty.pdf",width: 96%), caption: [实测比例及描述性 95% Wilson 区间。表中各小计所含样本有重叠。])

注册集进球 *#ratio(a,field:"goal_scored")*，进球并站稳 *#ratio(a,field:"stand_ok")*。进球局平均用时 #fmt(a.mean_goal_time_s) s，平面射速 #fmt(a.mean_shot_speed_mps) m/s，横向绝对偏差均值 #fmt(a.mean_goal_y_m) m。特权教师在回归与主组合计通过 #ratio(t.official_shoot)，在种子 9001 的随机起点通过 #ratio(t.gen_shoot)。后者与学生使用的随机起点不同。

#pagebreak()
#set text(size: 9.1pt)
#set par(leading: 0.53em)

= 历史对照与局限

下表保留原开发记录。早期控制器的任务较短，终点条件也不同。末行来自 NVIDIA EGL 的历史归档，第 3 页给出本次软件渲染评测。*历史表格的数值均不参与复现比对。*

#block[
#set text(size: 7.3pt)
#set par(justify: false)
#table(
  columns: (2.45fr, 0.70fr, 0.84fr, 0.84fr, 0.86fr, 0.80fr, 1.08fr, 0.96fr),
  align: (left, right, right, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 9 { rgb("#ecfdf5") } else if row == 8 { rgb("#eff6ff") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.2pt, y: 2.8pt),
  [*方法阶段（仅机载传感器推理）*], [*回归 /7*], [*主留出 /96*], [*历史 /96*], [*多轴 /96*], [*高冲量 /32*], [*总计 /320 (未倒)*], [*360° /128*],
  [阶段 1a：开环名义动作回放], [3/7], [0/96], [0/96], [0/96], [0/32], [0.0% (0%)], [0.0%],
  [阶段 1b：旧 IMU / 单窗局部恢复], [7/7], [0/96], [0/96], [0/96], [0/32], [0.0% (0%)], [0.0%],
  [阶段 2a：多步 TV-LQR（纯本体）], [7/7], [15/96], [16/96], [8/96], [2/32], [12.8% (19.7%)], [0.0%],
  [阶段 2b：多步 TV-LQR（机载视觉）], [7/7], [27/96], [32/96], [30/96], [8/32], [30.3% (41.6%)], [0.0%],
  [阶段 3a：光流 DAgger（纯本体）], [7/7], [20/96], [22/96], [25/96], [4/32], [22.2% (51.9%)], [0.0%],
  [阶段 3b：光流 DAgger（视觉单模型）], [7/7], [50/96], [44/96], [48/96], [10/32], [47.5% (70.9%)], [0.0%],
  [阶段 3c：光流 DAgger（视觉集成）], [7/7], [50/96], [44/96], [49/96], [16/32], [49.7% (77.5%)], [0.0%],
  [阶段 4：无相位 GPU RL+AMP 绕杆（视觉）], [7/7], [96/96], [96/96], [94/96], [32/32], [*99.4%* (100%)], [*96.9%* (124)],
  [*阶段 5：最终 DSPS 全流程（视觉）*], [*7/7*], [*94/96*], [*94/96*], [*94/96*], [*32/32*], [*98.1%* (99.7%)], [*86.7%* (111)],
)
]

== 结果解读与失败分析

NVIDIA 历史记录为注册集 314/320、随机起点 111/128、强扰动 51/64。本次 WSL 抽样分别为 #ratio(d.regression)、#ratio(d.sample24)、#ratio(d.random24)。抽样复用完整评测中的同一批轨迹。早期教师日志另有一组泛化成绩 124/128，现有记录不能确认与本次完全配对的初态。

进球站稳与完全通过的差值体现了整条路线评测的必要性。碰杆或绕错方向后仍可能进球。发布参考记录的 320 局中有 39 局出现碰杆，详见 `student.jsonl`。渲染差异和计算内核的数值差异都可能通过反馈改变轨迹。要单独确认渲染器的影响，还需在原 GPU 图形环境中进行配对复测。Wilson 区间仅描述固定样本，不反映多次训练之间的变异。


= 参考文献

#set par(hanging-indent: 1.5em, leading: 0.52em)
#text(size: 7.9pt)[
  [1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," _arXiv:1707.06347_, 2017.

  [2] X. B. Peng, Z. Ma, P. Abbeel, S. Levine, and A. Kanazawa, "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control," _ACM Trans. Graph. (SIGGRAPH)_, 2021.

  [3] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," in _Robotics: Science and Systems (RSS)_, 2018.

  [4] S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," in _AISTATS_, 2011.

  [5] C. Finn, X. Y. Tan, Y. Duan, T. Darrell, S. Levine, and P. Abbeel, "Deep Spatial Autoencoders for Visuomotor Learning (Spatial Soft-Argmax)," in _IEEE ICRA_, 2016; and R. Liu et al., "An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution," in _NeurIPS_, 2018.

  [6] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," in _IEEE/RSJ IROS_, 2012; and Google DeepMind, _MuJoCo Warp (v3.17.0)_, 2025.
]
