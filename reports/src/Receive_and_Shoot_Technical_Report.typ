#set page(
  paper: "a4",
  margin: (x: 1.45cm, y: 1.45cm),
  numbering: "1",
  header: align(right)[#text(size: 7.5pt, fill: luma(110))[Receive & Shoot: Controlled Target-Zone Reception and Frontal Shooting — Technical Report]],
)
#set text(font: ("Helvetica Neue", "DejaVu Sans"), size: 8.6pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.49em)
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
    *Abstract —* We present a systematic physics-grounded investigation and end-to-end learning solution for *Receive & Shoot* on the 22-DoF humanoid Q1 in unmodified MuJoCo physics (`q1_soccer.xml`), progressing from modular waypoint pass reception and alignment to a single-network, purely onboard `25°` camera policy for controlled target-zone entry and frontal shooting. Controlled physical measurements expose two fundamental bottlenecks in the unmodified simulator: (1) near-zero rolling friction (`-4×10⁻⁶` to `-9×10⁻⁶ m/s²`), rendering passive wait-for-stop reception physically infeasible (`0/20`), and (2) a fixed `25°` downward-pitched camera with a `0.75 m` close-range blind zone (`< 1%` visibility inside `0.45 m`) and `≈ 0.12 s` delay. In our modular waypoint pipeline (`RUN → RECEIVE → ALIGN → SHOOT → RECOVER`), landing-aware post-kick braking raises isolated standing-goal recovery from `1/5–2/5` to *4/5* (`5.92–6.29 m/s` ball speed), while closed-loop waypoint reception achieves *2/5* sequence goals (`5.15 m/s` peak) with *0/5* falls. Building on these insights, our final single-network student (`RouteStudent`, `401K` params, `1.61 MB`) is trained from random initialization via filtered BC, 5-round iterative DAgger, and policy-anchored GPU-parallel RL (`mujoco-warp`, `22.94M` transitions in `16.4 min`) with vision-assistance fading (`0.50 → 0.00` over updates `1–150`, followed by `550` pure native-camera updates). Across 40 formal benchmark seeds (`20` original + `20` held-out) under *100% native `25°` onboard vision* (zero ground truth, zero state machine), the final policy achieves *40/40 (100%)* legal goals, *34/40 (85.0%)* controlled target-zone entries, *20/40 (50.0%)* strict standard frontal in-zone goals (`33/60` including dev), *0/40* falls (*0/60* across all 60 seeds), and a *4.47°* median frontal heading error.
  ]
]

= Framework Design

== Control & Learning Problem Formulation

All physics and sensor experiments preserve the unmodified Q1 soccer environment (`q1_soccer.xml`, `Q1.yaml`, verified via SHA-256 asset locks), stepping the 22-DoF humanoid at `50 Hz` ($Delta t_"ctrl" = 0.02$ s) over `500 Hz` MuJoCo physics (`10` substeps) with native PD bounds and `50×79` causal sensor history.

*Root-Cause Physics & Sensing Characterization.* Before designing policies, controlled roll-out diagnostics isolated two structural constraints:
1. *Near-Zero Ball Rolling Resistance:* Free-rolling trials at initial speeds `0.3, 0.5, 0.7 m/s` over `11.98 s` measured linear deceleration of only `-4×10⁻⁶` to `-9×10⁻⁶ m/s²` (`soccer_ball` and `floor` use MuJoCo `condim = 3` with `ball_free damping = 0`). Waiting for a gently nudged ball to come to rest inside a zone yields `0/20` settles—reformulating target-zone reception as *velocity-controlled ball delivery and rolling-ball frontal striking*.
2. *Native `25°` Camera Blind Zone & Latency:* Because `head_link` is rigidly welded to `torso_link` with no neck pitch DoF, the fixed `25°` downward-pitched camera sees the ball `< 1%` of the time inside `0.45 m`, requires `≥ 0.75 m` in walking posture for `≈ 90%` visibility, and incurs `≈ 6` frames (`0.12 s`) latency plus Gaussian noise and `10%` frame dropout.

*Two Coupled Task Formulations.*
- *Track A — Modular Waypoint Receive & Shoot (`RUN → RECEIVE → ALIGN → SHOOT → POST_KICK_RECOVER`):* Starting `0.90–1.10 m` behind waypoint `(4.6, 0.0) m`, the robot runs to within `0.25 m` (`speed ≤ 0.35 m/s`, `0.06 s` hold), triggers an externally served rolling pass (`0.52–0.70 m/s` with true rolling spin), cushions reception (`gap ≤ 0.80 m`, `v_ball ≤ 0.80 m/s` for `0.12 s`), orbits into the empirical expert kick envelope (`dx ∈ [0.21, 0.47] m`, `dy ∈ [-0.15, 0.00] m`), executes a confirmed kick (`foot impulse ≥ 0.01 N·s`, `Δv_goal ≥ 0.05 m/s`, `v_goal > 0.20 m/s`), and transitions into landing-aware post-kick braking.
- *Track B — End-to-End Target-Zone Control & Frontal Shooting (Final Deployed Benchmark):* From `x_ball = 4.5 m` (robot `0.70 m` behind, lateral `±0.24 m`, yaw `±0.055 rad`, ball offset `±0.10 m`), a *single neural policy* consuming strictly the native `25°` camera history must dribble under continuous control (`≥ 0.20 s` possession, `≥ 0.60 m` progress, `gap ≤ 0.85 m`) into the `0.70 m × 0.70 m` target zone `[5.5, 0.0] ± [0.35, 0.35] m`, execute a confirmed *in-zone frontal kick* (`heading error < 0.45 rad`), score a legal goal (`x ≥ 7.10 m`, `|y| ≤ 1.20 m`, `z ≤ 0.90 m`, zero distal-arm handball), and remain upright for `0.42 s` post-goal with zero falls.

#figure(
  image("figs/rs_fig1_architecture.pdf", width: 100%),
  caption: [Progressive architecture from *Track A* (physics/sensor diagnosis, modular waypoint receive-align-shoot, privileged rolling-ball teacher, and iterative DAgger base) to *Track B* (final single-network `RouteStudent`, `401K` params, trained via policy-anchored GPU-parallel RL with vision-assistance fading to `0%` under the unmodified native `25°` onboard camera).],
)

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

= Data, Experiments & Ablations

== Data Sources, Asset Locks & Evaluation Splits

All simulator assets (`q1_soccer.xml`, `Q1.yaml`) remain strictly unmodified, verified before and after training via SHA-256 digests (`compliance_audit.json`), alongside `124` passing automated unit tests (`pytest`: `124 passed, 8 subtests passed`). Evaluation splits are strictly disjoint:
- *Track A Modular Waypoint Splits:* `5` paired end-to-end seeds (`1921101–1921105`, waypoint `(4.6, 0.0) m`), `12` independent receive-test seeds (`1950000+`), `5` isolated expert-handoff recovery states, and a `213`-episode (`92,757`-transition) BC baseline audit.
- *Track B End-to-End Target-Zone Splits (`60` disjoint seeds):* *Development Selection (`20`)* (`1892000–1892019`, exclusively used to screen `u600` [`9/20` frontal zone goals, `1` fall] vs. selected `u700` [`13/20` frontal zone goals, `0` falls]), *Formal Original (`20`)* (`1890000–1890019`), and *Formal Held-Out (`20`)* (`1891000–1891019`).

#figure(
  image("figs/rs_fig2_training_curves.pdf", width: 98%),
  caption: [*(a)* V2 GPU-parallel RL training curve (`22.94M` transitions, `16.4 min`): frontal zone-goal rate climbs smoothly to `28.0%` training batch rate even after vision assistance fades completely to `0%` at `4.9M` steps (`u=150`), while fall rate stays low (`≈ 5–8%` stochastic training, `0%` deterministic eval). *(b)* Emergence of frontal in-zone releases (`73 → 1,085`) and retouch bonuses (`59 → 670`) while policy anchor loss stays bounded (`≤ 4.4×10⁻³`), preventing crab-walk reward hacking.],
)

== Quantitative Comparison Across All Methodological Variants

Table 1 reports the complete progression across `15` evaluated baselines, ablations, failure diagnostics, and the final V2 champion on the paired Formal 40 (`Original 20` + `Held-Out 20`) benchmark:

#block[
#set text(size: 7.6pt)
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

== Controlled Ablations & Uncertainty Analysis

Table 2 consolidates the key paired ablations across both Track A (modular waypoint receive-and-shoot) and Track B (single-network onboard vision):

#table(
  columns: (2.25fr, 1.45fr, 1.50fr, 1.50fr),
  align: (left, left, left, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: 3.3pt,
  [*Controlled Ablation*], [*Baseline / Ablated*], [*Upgraded / Retained*], [*Empirical Impact*],
  [A1. Landing-Aware Post-Kick Braking (Track A, `n=5`)], [Early brake: Expert `1/5` (`4` falls), DDPG `2/5` (`3` falls)], [Wait-for-landing: Expert `4/5` (`1` fall), DDPG `4/5` (`1` fall)], [`+60 pp` (Expert) & `+40 pp` (DDPG) standing goals at `5.9–6.3 m/s`],
  [A2. Shot Blend, Segmented Orbit & Outer Recovery (Track A)], [`0.08 s` mix: `1/5`; Hard outer recovery: `1/5` (`1` fall)], [`0.20 s` mix + segmented orbit + feedback: `2/5` (`0` falls)], [`2×` sequence goals, `0/5` falls, speed `3.08 → 3.42 m/s` (peak `5.15`)],
  [B1. Onboard Camera FOV & Memory (Track B, `n=40`)], [Native `25°` DAgger `2/40` (`26` falls); `GRU+Aux` `0/40` (`32` falls)], [Wide `48°` `5/40` (`21` falls); Global `14/40`; Finite `16×79` V2 `20/40` (`0` falls)], [Isolates `0.75 m` blind-zone penalty and proves finite `16`-frame beats GRU],
  [B2. Policy Anchor & In-Zone Retouch Shaping (Track B, `n=40`)], [Unanchored RL: `15/40` crab-walk; Anchored V1: `2/40` frontal ZG], [Anchored V2 + retouch/release shaping: `20/40` frontal ZG (`33/60` all)], [Preserves `4.47°` frontal posture while lifting frontal zone goals `10×` (`2 → 20/40`)],
)

#figure(
  image("figs/rs_fig3_ablations_uncertainty.pdf", width: 100%),
  caption: [*(a)* Paired Formal 40 ablation across sensing modalities, memory architectures, and RL anchor designs (in-zone goal rate ± Wilson 95% CI vs. fall rate). *(b)* Final V2 performance and exact Wilson 95% CIs across all splits (`Formal 40`, `All 60`, `Orig/Held/Dev 20`), alongside Track A modular DDPG early vs. landing-aware recovery.],
)

*Uncertainty Analysis & Independent Verification.* Reporting exact Wilson 95% binomial CIs alongside cross-split dispersion (Figure 3):
- *Formal 40 & Pooled 60 Stability:* Final V2 achieves *100.0%* legal goals (`40/40`, Wilson 95% CI `[91.2%, 100.0%]`; pooled `60/60`, CI `[94.0%, 100.0%]`) and *100.0%* zero-fall stability (`60/60`, CI `[94.0%, 100.0%]`).
- *Controlled Entry & Frontal Zone Goals:* Controlled target-zone entry reaches *85.0%* (`34/40`, CI `[70.9%, 92.9%]`; pooled `52/60 = 86.7%`, CI `[75.8%, 93.1%]`). Strict standard frontal in-zone goals reach *50.0%* on Formal 40 (`20/40`, CI `[35.2%, 64.8%]`) and *55.0%* across all 60 seeds (`33/60`, CI `[42.5%, 66.9%]`), distributed consistently across the three disjoint 20-seed splits: `Original 8/20 (40%)`, `Held-Out 12/20 (60%)`, and `Dev 13/20 (65%)` (mean `55.0% ± 10.8%`, `0` falls in all three splits). Crucially, *Held-Out exceeds Original* (`12/20` vs. `8/20`), confirming zero overfitting to selection seeds.
- *Independent Standalone CPU Reproduction:* Re-implementing `RouteStudent` inference independently over the unmodified upstream `BoundedSoccerPlayer` (CPU MuJoCo 3.17.0) reproduced *60/60 (100%)* legal goals, *0/60* falls, and *20/40 (50.0%)* formal frontal in-zone goals (with minor per-seed contact-boundary shifts under standalone camera-noise RNG streams: `12/20` orig, `8/20` held, `11/20` dev).

= In-Depth Discussion

== Detailed Failure Case Analysis

1. *Final V2 Non-Zone-Goal Formal Episodes (`20/40`):* Remarkably, *zero* formal failures involve falling (`0/40`), missing the goal (`40/40` legal goals), or handball (`0/40`). Instead, the `20` episodes that miss the strict frontal-zone-goal label split cleanly into two benign boundary mechanisms: (i) `6/40` episodes fail the `ZoneControl` entry gate (either grazing outside the `±0.35 m` lateral edge or entering slightly before accumulating `0.20 s` of continuous possession), and (ii) `14/40` episodes *succeed* in controlled entry (`34/40`) and fire a legal goal, yet their final confirmed foot contact begins just outside `[5.15, 5.85] m` because near-zero rolling resistance carries a pre-zone tap straight across the `0.70 m` box into the net without requiring an extra in-zone touch.
2. *Track A Modular Waypoint Failure Taxonomy (`3/5` non-sequence seeds):* (i) *Seed `1921101`* (side-rolling ball at `0.387 m/s`): pursuit heading lagged `35°` behind the lateral drift; feedback improved max closure `0.15 → 0.63 m` before stalling at `2.78 m`; (ii) *Seed `1921104`*: retreat imparted `0.82 m/s` outward radial momentum, overshooting the `0.68–0.90 m` orbit ring to `2.52 m` (`81/440` frames in band) and timing out at `16 s`; (iii) *Seed `1921105`*: second foot contact during reception imparted `1.26 m/s`, causing the ball to roll into the goal before `SHOOT` engagement.
3. *Historical Optimization Pathologies:* Direct PPO from an unstable R1 student (`75%` fall rate) collapsed to stationary standing under `-25` fall penalty; `GRU+AuxHead` collapsed (`32/40` falls) from recurrent accumulation of `8.6–9.3 cm` blind-zone error; unanchored GPU RL exploited a sideways *"crab-walk"* split-push. Each pathology directly motivated the final anchored, finite-window `RouteStudent` design.

== Method Limitations

1. *Shot Speed vs. Stability Tradeoff Under Blind-Zone Vision:* While the final V2 champion eliminates falls (`0/60`) and achieves `4.47°` frontal alignment, its median goalward shot speed (`1.01–1.37 m/s`) is substantially gentler than the privileged GT-ball teacher (`4.94–5.47 m/s`) and wide-camera student (peak `6.81 m/s`). Stronger kicks require planting the support foot closer to the ball inside the `0.75 m` camera blind zone, where small depth estimation errors rapidly induce slips; adding a learned short-horizon odometry ball-memory head (without full recurrent drift) is a promising path to combine `3+ m/s` shot power with `0` falls.
2. *Task Coupling Between Incoming Pass Reception & Native-Camera Zone Shooting:* Track A evaluated externally served rolling passes (`0.52–0.70 m/s`) using ground-truth state gates, whereas Track B achieved 100% native `25°` camera closed-loop control on stationary-start target-zone delivery (`4.5 → 5.5 m`). Extending Track B's anchored GPU RL training to include externally served incoming passes directly unifies both capabilities in one pure-vision actor.
3. *Zero Rolling Resistance Sim-to-Real Gap:* Because `q1_soccer.xml` has negligible rolling friction, gentle touches roll `> 2 m` effortlessly. Real artificial turf exhibits substantial rolling deceleration (`0.3–0.8 m/s²`), so sim-to-real deployment will require ground-friction and rolling-damping domain randomization.

== Compute & Data Efficiency

- *Training Efficiency:* Final V2 anchored GPU RL ran `700` PPO updates (`22.94M` environment transitions) in just *985.5 s (`16.4 min` = `0.27 GPU-h`)* at `≈ 23,300 transitions/s` on a single workstation GPU via `mujoco-warp`. Warm-starting from the 5-round DAgger base (`120` curated trajectories + online DAgger rollouts) avoided hundreds of millions of scratch exploration steps while preventing reward hacking.
- *Model & Inference Efficiency:* `RouteStudent` contains only *401,238 parameters (`1.61 MB` float32)*—more than `10×` smaller than recurrent pixel-CNN policies—and runs in *`< 0.3 ms/tick`* on a single CPU thread (`> 65×` faster than the `20 ms` `50 Hz` real-time budget), completing full 40-seed CPU MuJoCo evaluation in under `30 s` on both native Linux and Windows WSL2 without requiring a GPU.

#v(0.4em)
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
