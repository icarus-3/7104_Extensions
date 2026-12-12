#import "metrics.typ": *
#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.45cm),
  numbering: "1",
  header: align(right)[#text(size: 7.5pt, fill: luma(110))[Receive & Shoot: Controlled Target-Zone Reception and Frontal Shooting — Technical Report]],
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
      Receive & Shoot: Controlled Target-Zone Ball Reception, Alignment, and Frontal Shooting Under Native Onboard Vision on Humanoid Q1
    ]
    #v(0.32em)
    #text(size: 8.5pt, fill: rgb("#334155"))[
      *Author:* Zhu Ruijie (`MC65809`) #h(1.0em) | #h(1.0em)
      *Task:* Receive & Shoot (Target-Zone Control & Frontal Shooting)
    ]
  ]
]

#v(0.35em)
#block(width: 100%, fill: rgb("#eff6ff"), stroke: 0.5pt + rgb("#93c5fd"), radius: 3pt, inset: 7pt)[
  #text(size: 8.2pt)[
*Abstract*  We study how to guide the ball to a shooting zone and strike it while facing the goal. The final controller uses 16 frames of noisy onboard observations from the native Q1 task. In the public closed-loop protocol, *#ratio(f, field:"legal_goal")* formal episodes end in goals. Of these, *#ratio(f, field:"frontal_zone_goal")* also meet the zone, heading and recovery requirements. We separate goal-line events from post-goal falls and report the original and held seed groups independently. The development set is excluded from the formal result.
  ]
]

= Framework Design

== Control & Learning Problem Formulation

All physics and sensor experiments preserve the unmodified Q1 soccer environment (`q1_soccer.xml`, `Q1.yaml`, verified via SHA-256 asset locks), stepping the 22-DoF humanoid at `50 Hz` ($Delta t_"ctrl" = 0.02$ s) over `500 Hz` MuJoCo physics (`10` substeps) with native PD bounds and `50×79` causal sensor history.

*Physical and sensing constraints.* Earlier roll tests at 0.3–0.7 m/s found less than 0.00001 m/s² of deceleration. After a nudge the ball can roll past the target. The fixed camera points 25° down and rarely sees the ball inside 0.45 m. Visibility depends on the viewing cone and distance. The sensor adds Gaussian noise and a delay. These constraints motivate early speed control and a short history of observations.

*Track A. Modular reception.* A controller approaches a waypoint at (4.6, 0) m and receives a rolling pass at 0.52–0.70 m/s. It cushions the ball, moves into kicking position, shoots and brakes after landing. This earlier experiment evaluates moving-pass reception.

*Track B. Zone control and shooting.* A single policy starts 0.70 m behind a stationary ball. The lateral start is randomized within ±0.24 m, yaw within ±0.055 rad and ball offset within ±0.10 m. The robot must bring the ball into a 0.70 m square centered at (5.5, 0) m, kick toward the goal and stay upright. This is the evaluated student task.

#figure(
  image("figs/rs_fig1_architecture.pdf", width: 100%),
  caption: [The modular experiment and the deployed single-network policy. Only the student acts at evaluation time.],
)


#tag[Evaluation package]  The launchers `RUN_WINDOWS.cmd` and `bash reproduce.sh` simulate all episodes from frozen weights. The papers and charts use the measurements from that run.

#pagebreak()
#set text(size: 9pt)
#set par(leading: 0.49em)

== Network Architectures, Observation & Action Spaces

*Track A Modular Policies.* (i) `ReceivePolicy` (PPO leg residual): takes a `93D` observation `[o_t (79), h_(t-5)[6:13], h_(t-10)[6:13]]` through `93→64→64→12` ELU MLP (zero-initialized output layer) producing `12D` leg-joint residuals scaled by `0.18 tanh(·)` held over `5`-tick (`0.10 s`) windows; (ii) `ShotDDPG` (2D rolling-shot residual): maps `79D` observation through `79→64→2` ELU-Tanh MLP (`8`-tick window) to bounded goal-heading rotation (`±0.18 rad`) and action gain (`±10%`) applied to a frozen rolling-shot PPO base; (iii) `ShotAlignment` plans segmented radial clearance arcs inside a `0.68–0.90 m` ring with pursuit velocity-direction feedback; (iv) `LandingGate` waits for swing-leg touchdown before applying active braking.

*Track B Final Single-Network Champion (`RouteStudent`, `401,238` params, `1.61 MB`).* To eliminate state-machine handoff fragility and operate purely from unmodified onboard sensors, `RouteStudent` replaces the entire modular chain with one compact feedforward network over the newest `16` consecutive frames (`0.32 s` at `50 Hz`) of the official `50×79` history buffer:
$ x_t = "vec"(H_t[0:16, :]) in RR^(1264) arrow.r "Linear"(1264, 256) arrow.r "LayerNorm" arrow.r "SiLU" arrow.r 192 arrow.r "SiLU" arrow.r 128 arrow.r "SiLU" arrow.r a_t in RR^(22). $
*Design Rationale:* Earlier recurrent architectures (`GRU + AuxHead`) suffered severe closed-loop drift (`32/40` falls) because `8.6–9.3 cm` blind-zone estimation error accumulated inside recurrent hidden states. A finite `0.32 s` (`16`-frame) observation window captures ball trajectory momentum right before the ball enters the `0.75 m` blind zone while strictly bounding error accumulation and executing in `< 0.3 ms/tick` on 1 CPU thread.

== Reward Functions, Imitation Loss & Anchored GPU RL Formulation

*Track A Learning Objectives.* `ReceivePPO` optimizes clipped PPO with a reference KL penalty (`0.5 KL`, hard cap `0.10`, `lr = 10⁻⁵`) over reward
$ r_t^"recv" = 0.004 bb(1)_"upr" + 1.5 bb(1)_"touch" + 0.55 r_"slow" + 0.40 r_"pos" + 0.12 r_"head" + 1.0 r_"hold" + 4.0 bb(1)_"recv" - c_"acc" - c_"esc" - 8.0 bb(1)_"fall", $
penalizing excessive ball acceleration on contact (`c_acc ≤ 0.50`) and ball escape (`c_esc ≤ 0.75`). `ShotDDPG` minimizes Smooth-L1 Bellman error on `8`-tick macro-transitions with an anchor regularizer `λ_anc ‖a - a_0‖²`.

*Track B Three-Stage Training Pipeline (Filtered BC → 5-Round DAgger → Anchored GPU RL V2).*
1. *Stage 1 (Filtered BC + 5-Round Iterative DAgger):* Starting from random initialization, `120` curated trajectories from the privileged 22D PPO rolling-ball teacher bootstrap a base student, followed by `5` online DAgger rounds minimizing action imitation loss while *discarding post-fall frames* and *upweighting mild-tilt recovery frames*—slashing held-out falls by `2/3` and yielding a clean frontal-gait anchor policy.
2. *Stage 2 (Policy-Anchored GPU-Parallel RL with Vision-Assistance Fading):* Naive GPU RL from a scratch/kicker warm start achieved `15/40` zone goals via an unintended *"crab-walk lateral split-push"* gait (reward hacking), while direct PPO from an unstable R1 student (`75%` falls) with a `-25` fall penalty collapsed to standing still (`0/40`). We resolve both failure modes in `mujoco-warp` (`700` updates × `32,768` transitions = `22.94M` steps) via:
$ cal(L)_"total" (theta) = cal(L)_"PPO" (theta) + lambda_"anc" EE_t [ norm(mu_theta (x_t) - mu_"anchor" (x_t))^2 ], $
coupled with: (i) *Vision-Assistance Fading* linearly decaying near-ball privileged guidance `0.50 → 0.00` over updates `1–150`, followed by *550 full updates (`18.0M` steps) at `0.0` assistance* (100% pure native `25°` camera); (ii) *Frontal Gait Anchor Regularization* (`anchor_loss` staying tightly bounded `1.0×10⁻⁵ → 4.4×10⁻³`, keeping frontal heading error at `4.47°` instead of crab-walking); and (iii) *V2 In-Zone Retouch & Frontal-Release Shaping* rewarding controlled zone entries, in-zone retouches (`retouch_bonuses` growing `59 → 670` per 20-update window), frontal in-zone releases (`73 → 1,085`), and `0.42 s` upright post-goal balance.


== Training evidence
The released student is the update-700 checkpoint. Its final vision-assistance coefficient is zero. Training curves come from the archived GPU log. They describe the training distribution and serve a different purpose from the fixed-seed evaluation below.

#figure(image("figs/rs_fig2_training_curves.pdf", width: 95%), caption: [Recorded training outcomes, visual guidance, and policy regularization.])

#pagebreak()
#set text(size: 9.85pt)
#set par(leading: 0.59em)

= Closed-loop evaluation

#tag[MuJoCo 3.17.0   ·   PyTorch 2.9.0 CPU   ·   #data.renderer]

== Reset, sensors and event order

The ball begins stationary at x = 4.5 m. The final task tests control and shooting after acquisition. The earlier moving-pass task is a separate experiment. The public harness samples the vision delay once at initialization (#data.delay.first() control frames) and resets visibility and noise from each episode seed. Each layout uses a separate random generator initialized with that same seed. Native observations include a delayed noisy ball feature and proprioception. A first-event referee rejects distal-arm contact and interpolates whole-ball boundary crossings at each physics step. A goal remains counted if the robot subsequently falls.

== What counts as strict success

After foot contact the robot must accumulate one continuous 0.20 s interval upright with gap below 0.80 m and ball speed below 1.50 m/s. Entry requires 0.60 m forward progress, gap at most 0.85 m and ball position within the zone. A qualifying release has foot impulse ≥ 0.01 N·s, goalward speed gain ≥ 0.05 m/s and goalward speed above 0.20 m/s. The last such kick must begin in the zone after entry with heading error below 0.45 rad. A valid goal and 0.42 s without a height-triggered fall complete the test. The kick column counts any qualifying in-zone kick after entry.

Original seeds begin at 1890000, held seeds at 1891000, and development seeds at 1892000. Each group has 20 consecutive seeds. Only the first two groups enter the formal rate.

#scores(false, false)

#figure(image("figs/rs_fig3_ablations_uncertainty.pdf",width: 96%), caption: [Observed rates and descriptive 95% Wilson intervals. Subtotals overlap.])

The formal strict-success interval is *#interval(f)*. Among strict successes, median final-kick heading error is #fmt(f.median_heading_err_deg)°. The median for first qualifying in-zone kicks is #fmt(f.median_first_zone_heading_deg)° across eligible episodes. Formal fall seeds are #if f.fall_seeds.len()>0 {f.fall_seeds.map(str).join(", ")} else {"none"}.

#pagebreak()
#set text(size: 9.45pt)
#set par(leading: 0.53em)

= Historical comparisons and limitations

The table below preserves the original handoff for method comparison. Counts in the original and held columns give entries, zone goals and falls. Definitions vary across earlier experiments. The V2 row belongs to the historical harness. *Live measurements appear on page 3.*

#block[
#set text(size: 7.3pt)
#set par(justify: false)
#table(
  columns: (2.42fr, 0.90fr, 0.98fr, 0.98fr, 0.80fr, 1.38fr),
  align: (left, left, right, right, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 15 { rgb("#eff6ff") } else if row == 9 { rgb("#fefce8") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.5pt, y: 2.3pt),
  [*Variant / Method*], [*Sensor Mode*], [*Orig. 20* \ (Ent/ZG/Fall)], [*Held 20* \ (Ent/ZG/Fall)], [*Med. Spd* \ (m/s)], [*Primary Finding*],
  [0. Carry & Wait-for-Stop], [GT State], [13 / 0 / 0], [—], [—], [Zero friction (`0.76 m/s`): `0/20` stop],
  [1. Uniform-Vel. Extrapolation], [Native 25°], [14 / 2 / 10], [12 / 5 / 6], [1.24–1.27], [`8.5 cm` blind-zone contact error],
  [2. Pull-Back Re-View Corridor], [Native 25°], [14 / 0 / 0–2], [15 / 0 / 1–2], [—], [Lateral blind-band drift (`7/8` wide)],
  [3. Privileged 2D DDPG Teacher], [GT Ball], [14 / 6 / 0], [14 / 8 / 3], [3.31 / 3.98], [Proves rolling-ball shots (`14/40`)],
  [4. Privileged 22D PPO Teacher], [GT Ball], [14 / 7 / 2], [14 / 7 / 2], [4.94 / 5.47], [Teacher for 120 demos & DAgger],
  [5. Random-Init Filtered BC], [Global Ball], [6 / 0 / 15 (dev)], [—], [—], [Severe offline covariate shift],
  [6. Direct PPO from R1 Student], [Global Ball], [0 / 0 / 1], [0 / 0 / 0], [—], [Collapse to stationary standing],
  [7. DAgger R1 → R4 Student], [Global Ball], [12 / 4 / 8], [16 / 6 / 4], [1.72 / 5.03], [Tilt weighting cuts held falls 2/3],
  [8. DAgger R5 (Upper Bound)], [Global Ball], [15 / 9 / 7], [15 / 5 / 7], [2.22 / 3.21], [No blind zone (`14/40`, peak `7.15`)],
  [9. Native 25° `VisionPolicy`], [Native 25°], [16 / 1 / 11], [15 / 1 / 15], [1.21 / 1.26], [`31/40` entries, blind-zone kick limit],
  [10. Native 25° `GRU+AuxHead`], [Native 25°], [0 / 0 / 14], [0 / 0 / 18], [—], [Hidden-state drift (`8.6–9.3 cm` err)],
  [11. Wide-Cam `48°/120°` DAgger], [Wide Cam], [13 / 2 / 9], [13 / 3 / 12], [peak 6.81], [No blind zone → `2.5×` goals (`5/40`)],
  [12. Unanchored GPU RL], [Native 25°], [17 / 9 / 1], [18 / 6 / 0], [1.10 / 1.91], [Sideways crab-walk reward hacking],
  [13. Anchored GPU RL V1], [Native 25°], [19 / 1 / 0], [19 / 1 / 1], [0.79 / 0.79], [Frontal `4.56°`, fast entry (`3/40` kick)],
  [*14. Final V2 (`RouteStudent`)*], [*Native 25°*], [*17 / 8 / 0*], [*17 / 12 / 0*], [*1.01 / 1.37*], [*40/40 goals, 20/40 ZG, 0/60 falls, 4.47°*],
)
]

== Interpretation and failure analysis

The original summary reports 8 and 12 strict successes, 34 formal entries, 33 strict successes including development, and no falls. Its exact V2 reset and per-seed trajectories were unavailable. The released benchmark specifies its own repeatable initialization. A matching total can hide different outcomes across the two formal groups. The reference run records a goal followed by a fall at seed 1890009. It contributes to goals and fails strict success.

The gap between entries and qualifying kicks identifies an important control problem. The robot can reach the zone and then let the ball roll out before a directed kick. The release distinguishes entry, any qualifying in-zone kick, and the last qualifying release. The 20 development seeds were used for checkpoint selection. The Wilson interval summarizes the 40 formal trials under this specific reset distribution. The original V2 training pipeline and historical ablations are outside the reproducible evaluation.


= References

#set par(hanging-indent: 1.5em, leading: 0.50em)
#text(size: 8.1pt)[
  [1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," _arXiv:1707.06347_, 2017.

  [2] T. P. Lillicrap et al., "Continuous Control with Deep Reinforcement Learning (DDPG)," in _ICLR_, 2016.

  [3] S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," in _AISTATS_, 2011.

  [4] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," in _Robotics: Science and Systems (RSS)_, 2018.

  [5] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," in _IEEE/RSJ IROS_, 2012; and Google DeepMind, _MuJoCo Warp (v3.17.0)_, 2025.

  [6] MohismLab, _Master Project Q1 Robot Soccer_ (`q1_soccer.xml`, `BoundedSoccerPlayer`, and `q1-course-evaluation-v3`), GitHub, 2026.
]
