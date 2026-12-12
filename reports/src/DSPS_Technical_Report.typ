#import "metrics.typ": *
#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.45cm),
  numbering: "1",
  header: align(right)[#text(size: 7.5pt, fill: luma(110))[DSPS: Dribble Around Poles and Take a Shot — Technical Report]],
)
#set text(font: ("Libertinus Serif", "Noto Sans CJK SC"), size: 9.6pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(0.5em)
  text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  v(0.14em)
  line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))
  v(0.18em)
}
#show heading.where(level: 2): it => {
  v(0.32em)
  text(size: 9.0pt, weight: "bold", fill: rgb("#1e3a8a"))[#it]
  v(0.10em)
}

// ======================== TITLE BANNER ========================
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.75pt + rgb("#cbd5e1"),
  radius: 4pt,
  inset: 9pt,
)[
  #align(center)[
    #text(size: 13.0pt, weight: "bold", fill: rgb("#0f172a"))[
      DSPS: End-to-End Visual-Inertial Dribble-Slalom, Goal Shooting, and Disturbance Recovery on the Humanoid Robot Q1
    ]
    #v(0.32em)
    #text(size: 8.5pt, fill: rgb("#334155"))[
      *Author:* Long Yongtu (`MC64648`) #h(1.0em) | #h(1.0em)
      *Task:* DSPS (Dribble around poles and take a shot)
    ]
  ]
]

#v(0.35em)
#block(width: 100%, fill: rgb("#eff6ff"), stroke: 0.5pt + rgb("#93c5fd"), radius: 3pt, inset: 7pt)[
  #text(size: 8.2pt)[
*Abstract*  We train a Q1 humanoid to weave around three poles, shoot and stay upright using a 32 × 32 onboard image stream and joint and inertial observations. A privileged PPO teacher with a motion prior provides labels to a recurrent vision student. With PyTorch 2.9.0 on CPU and Mesa llvmpipe, the deployed policy completes *#ratio(a)* registered trials. It completes *#ratio(d.unseen_generalized_128)* random starts and *#ratio(d.extreme_stress_64)* single-push stress trials. We separate a validation-exposed subset and compare the software result with the original GPU-rendered record.
  ]
]

= Framework Design

== Control & Learning Problem Formulation

The 22-DoF humanoid Q1 ($n_q = 29, n_v = 28, n_u = 22$, plus 6-DoF free-rolling soccer ball) operates at `50 Hz` ($Delta t_"ctrl" = 0.02$ s) over a `500 Hz` MuJoCo physics plant ($Delta t_"sim" = 0.002$ s, 10 substeps). At every substep, normalized policy actions $a_t in [-4, 4]^(22)$ map to joint position targets $q_"des" = q_0 + 0.5 a_t$ and torque-clamped PD commands
$ tau_i = "clip"(K_(p,i)(q_("des",i) - q_i) - K_(d,i) dot(q)_i, space tau_"lim"^- (dot(q)_i), space tau_"lim"^+ (dot(q)_i)), $
preserving the exact directional torque–speed curves and full braking torque of the Q1 actuators.

One policy handles five objectives without an explicit phase clock.
1. *Acquire the ball.* The robot starts near the ball. In the random-start tests its heading spans the full circle.
2. *Control the slalom.* The robot and ball must pass left, right and left of the three pole centers. Each signed lateral offset must lie between 0.23 and 0.85 m.
3. *Recover from perturbations.* A registered case applies an impulse to the pelvis or ball. Touch spacing and possession are training objectives.
4. *Shoot.* After clearing the third pole, the policy angles toward the goal and strikes the ball through the scoring width.
5. *Recover balance.* The nominal goal is a 2.50 s stand. The operational thresholds and tolerances are given in Section 2.


#figure(
  image("figs/dsps_fig1_architecture.pdf", width: 100%),
  caption: [Two-stage DSPS architecture. *Stage 1* trains a phase-free privileged RL+AMP teacher over 8,192 CUDA-Graph environments in `mujoco-warp`. *Stage 2* distills the frozen teacher via interactive Vision DAgger into a 4.17M-parameter visual-inertial student consuming strictly onboard `25 Hz` `32×32` RGB and `50 Hz` proprioception/IMU (`1.47 ms/tick` on 1 CPU thread).],
)


#tag[Evaluation package]  The launchers `RUN_WINDOWS.cmd` and `bash reproduce.sh` simulate all episodes from frozen weights. The papers and charts use the measurements from that run.

#pagebreak()
#set text(size: 8.45pt)
#set par(leading: 0.44em)
#show math.equation.where(block: true): set text(size: 7.35pt)

== Network Architectures, Observation & Action Spaces

*Stage 1 Privileged Teacher (`TeacherActorCritic` + `AMPDiscriminator`).* To decouple whole-body locomotion discovery from visual partial observability, the Stage 1 teacher receives a `310D` local-frame actor observation $o_t^"priv" = [h_"prop" (5 times 50), space a_(t-1) (22), space g_"task" (38)]$, where each proprioception frame contains joint offsets $q - q_0$, scaled velocities $0.1 dot(q)$, projected gravity, and scaled angular velocity $0.25 omega$, and $g_"task"$ encodes robot-frame vectors to the ball, ball velocity, active and next pole gates, goal mouth relative to robot and ball, one-hot stage indicator (`4D`), possession/acquisition flags, and `goal_scored`. The asymmetric critic appends `24D` privileged dynamics (local linear velocity, pelvis height, foot positions/velocities/ground contacts, pole clearances, active push force, ball speed, hold progress) for a `334D` input. The actor is an orthogonal-initialized `512→256→256→22` ELU MLP (`0.01`-gain output layer for calm initial standing), paired with dual value heads $V_"task"$ and $V_"AMP"$ (`512→256→128→1`) and Welford `RunningNormalizer` buffers. Natural humanoid gaits are enforced without nominal phase clocks by a least-squares `AMPDiscriminator` (`106D` consecutive state transition $(s_t, s_(t+1)) → 512 → 256 → 1$, SiLU) trained against Q1 walking/turning reference clips [Peng et al., 2021].

*Stage 2 Deployable Onboard Visual-Inertial Student (`VisualInertialSlalomShootNet`, `4.17M` params).* At deployment, *zero privileged simulator states and zero fixed timing clocks* are accessed. The student consumes strictly:
- *Visual Stream (`25 Hz`, `CAMERA_INTERVAL = 2`):* Onboard `32×32×3` RGB frame $I_t$, temporal optical flow $Delta I_t = I_t - I_(t-1)$, and 2-channel normalized pixel coordinates (`CoordConv`), forming an `8×32×32` tensor. `CoordFlowVisionEncoder` extracts `16×16` (`64` ch) and `8×8` (`96` ch) feature maps, applies dual-scale differentiable *Spatial Soft-Argmax* (`K = 16` keypoints + presence logits = `48D` per scale) concatenated with global average/max pooling (`192D`), and projects to a `192D` visual embedding. On odd `50 Hz` ticks where no new camera frame arrives, the encoder is skipped and the cached `192D` embedding is reused—halving CNN compute.
- *Proprioceptive & Inertial Stream (`50 Hz`, `275D`):* `5×50` onboard encoder+IMU history, `22D` previous action, onboard gyro-$z$ integrated relative heading $[cos Delta psi_t, sin Delta psi_t]$ ($Delta psi_t = sum 0.02 omega_(z,k)$), and a binary `cam_fresh` flag, encoded via `275→256→256` LayerNorm-SiLU MLP.
- *Recurrent Belief & Bottleneck Action Head:* A 2-layer `512D` LayerNorm GRU fuses the `448D` visual-inertial vector across time so the robot remembers ball and pole locations even when out of FOV or occluded during turns. An auxiliary head (`512→256→38`) explicitly predicts the `38D` local-frame geometry and stage/goal probabilities; its decoded output is concatenated with recurrent belief and instant proprioception (`512+256+38 = 806D`) into the action head (`806→512→256→22`), outputting 22D joint targets.

== Stage 1 RL+AMP Reward & Stage 2 Interactive DAgger Loss Design

*Stage 1 Asymmetric PPO + AMP Objective.* Separate GAE advantages ($gamma_"task" = 0.993, gamma_"AMP" = 0.985, lambda = 0.95$) are normalized and blended as $hat(A)_t = tilde(A)_t^"task" + 0.20 tilde(A)_t^"AMP"$, optimized with clipped PPO ($epsilon = 0.2$, adaptive KL targeting `0.012`, action-bound regularizer for $|mu| > 3.2$, entropy weight `0.0025`). The AMP discriminator minimizes LSGAN loss with gradient penalty ($lambda_"GP" = 5.0$) on expert transitions, yielding style reward $r_t^"AMP" = "clip"(1 - 0.25 (D(s_t, s_(t+1)) - 1)^2, 0, 1)$. The composite Stage 1 task reward balances five physical objectives:
$ r_t^"task" = underbrace(w_s (d_(t-1)^"go" - d_t^"go") + 4.0 Delta d_"ideal" - p_"gap" - p_"spd", "5-Stage Waypoint Progress & Pre-P3 Possession")
  + underbrace(r_"tap"^"P1,P2" + r_"gate" + r_"scan", "Retouch Rhythm, Clearances & FOV Scan") \
  + underbrace(0.45 bb(1)_"tgt" v_"goal" + 10 bb(1)_"strike" + (28 + r_"ctr" + r_"spd") bb(1)_"goal" - p_"net", "Stage 3 On-Target Cut-In & Athletic Strike")
  + underbrace(bb(1)_"hold" (0.30 e^(-8 theta^2) + 0.35 e^(-3.5 v_r^2) + 0.18 e^(-18 Delta z^2) + 0.15 e^(-3 e_q^2) - 0.08 norm(omega)^2), "Stage 4 Calm 2.50 s Post-Goal Stand Hold")
  - p_"pole" - p_"smooth" + r_"term". $
*Design Rationale:* (i) *Dead-centered retouch shaping* (`+8.0` per in-band retouch `fr ∈ [0.172, 0.235] m` inside Pole 1 & 2 arcs, paired with `0.78 m/s` arc speed caps) prevents the ball from rolling past a pole untouched; (ii) *Unimodal CCW FOV scanning* (`+0.14 ω_z` when `cos(face, ball) < 0.58`) breaks symmetry during `±180°` backwards spawns so the visual student inherits a deterministic search turn; (iii) *Crisp strike & net keep-out* (`+10` one-time bonus for on-target `v_goal ≥ 1.75 m/s` from `x < 6.45 m`, keep-out penalty past `x > 6.20 m`) encourages clean kicks from the penalty box rather than walking the ball into the net; (iv) *Asymmetric fall penalty* (`-28` during post-goal hold vs. `-14` during slalom) plus `+40..50` completion bonus eliminates follow-through tipping. Warm-starting DSPS from the converged Slalom-only teacher transfers `305→310D` input weights with zero-padded new goal columns, achieving rapid convergence without forgetting Pole 1–3 dribbling.

*Stage 2 Interactive Vision DAgger Loss.* Given teacher action labels $a_t^*$ and `38D` local-frame task targets $y_t^*$ collected online under mixed/student rollouts (`β = 0.25 → 0.00`), the student minimizes
$ cal(L)_"DAgger" = underbrace(cal(L)_"act"^"w" (hat(a)_t, a_t^*), "Weighted Smooth-L1 (" beta_"SL1" "=0.12)") + 0.25 cal(L)_"vel" (Delta hat(a)_t, Delta a_t^*) + 0.50 (cal(L)_"c1" + 1.2 cal(L)_"c2" + 0.35 cal(L)_"stage"^"CE" + 0.25 cal(L)_"bin"^"BCE" + 0.60 cal(L)_"goal"^"BCE"). $
*Design Rationale:* Leg joints (`0..13`) receive `1.4×` weight to prioritize balance and foot placement over arm posture; temporal weighting assigns `2.2×` inside Pole 1/2 arcs (eliminating sub-centimeter retouch-chain misses) and `1.5×` during shooting/standing; velocity-difference Smooth-L1 (`0.25`) suppresses 50 Hz motor jitter; and joint `38D` auxiliary supervision forces the `32×32` visual encoder and GRU to form an explicit metric belief of ball, poles, and goal mouth.


== Training evidence
The frozen weights and logs come from the original training runs. The teacher was trained in 8,192 parallel environments. The student starts from slalom pretraining and uses iterative teacher labels. The plots show the original training history. New training runs in this release use development cases for checkpoint selection.

#figure(image("figs/dsps_fig2_training_ablations.pdf", width: 89%), caption: [Teacher training and student refinement. The original validation denominator changes on the last round.])

#pagebreak()
#set text(size: 9.85pt)
#set par(leading: 0.59em)

= Closed-loop evaluation

#tag[MuJoCo 3.17.0   ·   PyTorch 2.9.0 CPU   ·   #data.renderer]

== Measured endpoint

The scorer checks both trajectories at the three pole crossings, rejects pole contacts above 0.05 N, and detects a goal when the ball center crosses x = 7.05 m within |y| ≤ 1.28 m. This planar goal test has no height cutoff. A full pass also requires no fall through the hold interval and robot x < 6.85 m at the cutoff. The 2.50 s hold allows 0.05 s tolerance. A fall occurs when pelvis height drops below 0.25 m, its vertical rotation entry falls below 0.55, or the squared norm of the first six generalized velocities exceeds 100. P1/P2 touch chains are diagnostic. The scorer does not enforce a continuous possession gap.

== Registered and generated suites

The 320 registered disturbances have distinct time, target and velocity tuples. *The primary 96 were available during historical model selection.* Validation used every fourth case and later the full group. Excluding this group leaves *#ratio(d.other224)* passes. The regression suite covers a nominal start and six late disturbances. Random starts use seed 9999. Stress cases use seed 7777 and apply one strong impulse to the pelvis or ball per episode.

#scores(true, false)

#figure(image("figs/dsps_fig3_benchmark_uncertainty.pdf",width: 96%), caption: [Observed rates and descriptive 95% Wilson intervals. Subtotals overlap.])

On registered trials, *#ratio(a,field:"goal_scored")* produce a goal and *#ratio(a,field:"stand_ok")* meet the hold test. Among scored goals, mean time is #fmt(a.mean_goal_time_s) s, planar speed is #fmt(a.mean_shot_speed_mps) m/s and mean absolute lateral offset is #fmt(a.mean_goal_y_m) m. The privileged teacher passes #ratio(t.official_shoot) regression plus primary cases and #ratio(t.gen_shoot) random starts with seed 9001. The latter uses different starts from the student.

#pagebreak()
#set text(size: 9.45pt)
#set par(leading: 0.53em)

= Historical comparisons and limitations

The table below preserves the original development record. Earlier controllers solve shorter tasks with different endpoints. The last row uses the archived NVIDIA EGL run. The current evaluation on page 3 uses software rendering. *None of the archived table values enter the reproduction check.*

#block[
#set text(size: 7.3pt)
#set par(justify: false)
#table(
  columns: (2.35fr, 0.72fr, 0.85fr, 0.85fr, 0.88fr, 0.82fr, 1.05fr, 0.95fr),
  align: (left, right, right, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 9 { rgb("#ecfdf5") } else if row == 8 { rgb("#eff6ff") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: 3.3pt,
  [*Method (Onboard Sensors Only)*], [*Reg /7*], [*Hold. /96*], [*Hist. /96*], [*Multi-Ax /96*], [*Hi-Imp /32*], [*Total /320 (NoF)*], [*360° /128*],
  [Stage 1a: Open-Loop Nominal Replay], [3/7], [0/96], [0/96], [0/96], [0/32], [0.0% (0%)], [0.0%],
  [Stage 1b: Legacy IMU / Single-Window], [7/7], [0/96], [0/96], [0/96], [0/32], [0.0% (0%)], [0.0%],
  [Stage 2a: Multi-Step TV-LQR (Proprio)], [7/7], [15/96], [16/96], [8/96], [2/32], [12.8% (19.7%)], [0.0%],
  [Stage 2b: Multi-Step TV-LQR (Vision)], [7/7], [27/96], [32/96], [30/96], [8/32], [30.3% (41.6%)], [0.0%],
  [Stage 3a: Opt.-Flow DAgger (Proprio)], [7/7], [20/96], [22/96], [25/96], [4/32], [22.2% (51.9%)], [0.0%],
  [Stage 3b: Opt.-Flow DAgger (Vis. Single)], [7/7], [50/96], [44/96], [48/96], [10/32], [47.5% (70.9%)], [0.0%],
  [Stage 3c: Opt.-Flow DAgger (Vis. Ens.)], [7/7], [50/96], [44/96], [49/96], [16/32], [49.7% (77.5%)], [0.0%],
  [Stage 4: GPU RL+AMP Slalom (Vision)], [7/7], [96/96], [96/96], [94/96], [32/32], [*99.4%* (100%)], [*96.9%* (124)],
  [*Stage 5: Final DSPS Full Chain (Vision)*], [*7/7*], [*94/96*], [*94/96*], [*94/96*], [*32/32*], [*98.1%* (99.7%)], [*86.7%* (111)],
)
]

== Interpretation and failure analysis

The historical NVIDIA record contains 314/320 passes, 111/128 random starts and 51/64 strong-push passes. On the shared WSL subset the current run gives #ratio(d.regression), #ratio(d.sample24) and #ratio(d.random24). These are nested checks, using the same episodes as the full run. The original teacher log also reports 124/128 for a generalized run. The available log does not identify a complete matched set of initial states for that comparison.

The difference between goals with a hold and full passes reflects the importance of checking the whole path. A successful shot can follow a pole collision or a gate miss. In the release reference, 39 of 320 trials register a pole contact. Cases are listed in `student.jsonl`. Rendering, numerical kernels and feedback can change the path. A paired rerun using the original GPU graphics stack would be needed to isolate the renderer's effect. The Wilson intervals summarize the fixed cases and do not measure variation over training seeds.


= References

#set par(hanging-indent: 1.5em, leading: 0.50em)
#text(size: 8.1pt)[
  [1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," _arXiv:1707.06347_, 2017.

  [2] X. B. Peng, Z. Ma, P. Abbeel, S. Levine, and A. Kanazawa, "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control," _ACM Trans. Graph. (SIGGRAPH)_, 2021.

  [3] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," in _Robotics: Science and Systems (RSS)_, 2018.

  [4] S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," in _AISTATS_, 2011.

  [5] C. Finn, X. Y. Tan, Y. Duan, T. Darrell, S. Levine, and P. Abbeel, "Deep Spatial Autoencoders for Visuomotor Learning (Spatial Soft-Argmax)," in _IEEE ICRA_, 2016; and R. Liu et al., "An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution," in _NeurIPS_, 2018.

  [6] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," in _IEEE/RSJ IROS_, 2012; and Google DeepMind, _MuJoCo Warp (v3.17.0)_, 2025.
]
