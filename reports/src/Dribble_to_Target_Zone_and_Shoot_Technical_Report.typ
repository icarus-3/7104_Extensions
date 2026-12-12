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
  margin: (x: 1.40cm, y: 1.16cm),
  numbering: "1",
  header: align(right)[#text(size: 7.4pt, fill: luma(110))[Dribble to Target Zone and Shoot — Technical Report]],
)
#set text(font: "Noto Sans CJK SC", lang: "en", size: 8.0pt, fill: rgb("#0f172a"))
#set smartquote(enabled: false)
#set par(justify: true, leading: 0.42em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(0.45em)
  text(size: 10.1pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  v(0.13em)
  line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))
  v(0.16em)
}
#show heading.where(level: 2): it => {
  v(0.30em)
  text(size: 8.9pt, weight: "bold", fill: rgb("#1e3a8a"))[#it]
  v(0.09em)
}

// ======================== TITLE BANNER ========================
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.75pt + rgb("#cbd5e1"),
  radius: 4pt,
  inset: 7pt,
)[
  #align(center)[
    #text(size: 12.8pt, weight: "bold", fill: rgb("#0f172a"))[
      Dribble to Target Zone and Shoot: Power-Shot Control and Closed-Loop Post-Goal Braking Under Native 25° Onboard Vision on Humanoid Q1
    ]
    #v(0.30em)
    #text(size: 8.5pt, fill: rgb("#334155"))[
      *Author:* Zhu Ruijie (`MC65809`) #h(1.0em) | #h(1.0em)
      *Task:* Dribble to Target Zone and Shoot
    ]
  ]
]

#v(0.32em)
#block(width: 100%, fill: rgb("#ecfdf5"), stroke: 0.5pt + rgb("#6ee7b7"), radius: 3pt, inset: 6.5pt)[
  #text(size: 8.1pt)[
    *Abstract —* We present a physics-grounded control and learning framework for *Dribble to Target Zone and Shoot* on the 22-DoF humanoid Q1 in strictly unmodified MuJoCo physics (`q1_soccer.xml`, `Q1.yaml`). Controlled diagnostics first isolate two structural constraints of the unmodified plant: (1) near-zero rolling resistance (`-4×10⁻⁶` to `-9×10⁻⁶ m/s²`), making passive wait-for-stop reception physically infeasible (`0/20`), and (2) a fixed `25°` downward-pitched camera with a `0.75 m` close-range blind zone (`< 1%` visibility inside `0.45 m`) and `≈ 0.12 s` latency. Progressing from a Track A modular waypoint pipeline (`RUN → RECEIVE → ALIGN → SHOOT → RECOVER`, where landing-aware braking lifts isolated standing goals from `1/5–2/5` to `4/5`) and 5-round iterative DAgger, Track B trains a single compact finite-window student (`RouteStudent`, `401K` params, `1.61 MB`, `< 0.3 ms/tick` CPU, zero state machine) via two-stage policy-anchored GPU RL in `mujoco-warp`. Building on the locked V2 anchor (`20/40 = 50.0%` standard zone goals, `0%` post-goal full stop, `0.212 m/s` end speed), our final *V3 Power-Stop* stage trains with *0% vision assistance throughout* using phase-conditional policy anchoring (`1.0 → 0.10 → 0.0`), an aim-weighted power-shot and zone-rollout penalty, a 5-feature asymmetric critic, and a smoothstep post-release braking ramp. On the 40-seed formal benchmark (`20` original + `20` held-out) under *100% native `25°` camera feedback*, V3 Power-Stop achieves *29/40 (72.5%)* strict standard frontal in-zone goals (`46/60 = 76.7%` across all 60 seeds), *40/40 (100%)* legal goals, *0/40* falls in both Mode A (`0.42 s`) and Mode B (`1.50 s` closed-loop braking), *2.29°* median frontal heading error, *1.52 m/s* median (`2.24 m/s` peak) scoring shot speed, and *18/29 (62.1%)* 5-criteria full stationary stops (`0.009 m/s` median end speed—`24.4×` calmer than V2).
  ]
]

= Framework Design

== Control & Learning Problem Formulation

All simulation and sensing experiments preserve the unmodified Q1 soccer plant (`q1_soccer.xml`, `Q1.yaml`, plus `88` protected upstream files SHA-256 verified before and after training), stepping the 22-DoF humanoid at `50 Hz` ($Delta t_"ctrl" = 0.02$ s) over `500 Hz` MuJoCo physics (`10` substeps) with native PD bounds and `50×79` causal sensor history.

*Physical & Sensing Constraints.* Controlled roll-out measurements reveal two plant constraints that dictate the policy architecture:
1. *Near-Zero Ball Rolling Resistance:* Free-rolling trials at `0.3, 0.5, 0.7 m/s` over `11.98 s` exhibit deceleration of only `-4×10⁻⁶` to `-9×10⁻⁶ m/s²` (`condim = 3`, `ball_free damping = 0`). Waiting for a nudged ball to come to rest inside a target box yields `0/20` settles—formulating target-zone dribbling as *velocity-controlled delivery followed by a confirmed rolling-ball strike*.
2. *Native `25°` Camera Blind Zone & Latency:* Because `head_link` is rigidly welded to `torso_link`, the fixed `25°` camera observes the ball `< 1%` of the time inside `0.45 m`, requires `≥ 0.75 m` while walking for `≈ 90%` visibility, and incurs `≈ 6` frames (`0.12 s`) delay plus Gaussian noise and `10%` frame dropout.

*Coupled Two-Track Formulation & Dual Evaluation Modes.*
- *Track A — Modular Waypoint Baseline (`RUN → RECEIVE → ALIGN → SHOOT → POST_KICK_RECOVER`):* Starting `0.90–1.10 m` behind waypoint `(4.6, 0.0) m`, the robot runs into the `0.25 m` gate, cushions a served rolling pass (`0.52–0.70 m/s`), orbits into the empirical kick envelope (`dx ∈ [0.21, 0.47] m`, `dy ∈ [-0.15, 0.00] m`), strikes, and triggers landing-aware post-kick braking.
- *Track B — End-to-End Dribble to Target Zone and Shoot (Deployed Benchmark):* Starting with `x_ball = 4.5 m` (robot `0.70 m` behind, lateral `±0.24 m`, yaw `±0.055 rad`, ball offset `±0.10 m`), a *single onboard policy* consuming strictly the native `25°` camera history must dribble under control (prior foot contact, `≥ 0.60 m` progress, `gap ≤ 0.85 m`, first zone-crossing ball speed `≤ 1.00 m/s`, frontal heading `< 0.45 rad`) into the target zone `[5.5, 0.0] ± [0.35, 0.35] m`, execute a confirmed *in-zone frontal kick* (foot impulse `≥ 0.01 N·s`, `Δv_goal ≥ 0.05 m/s`, `v_goal > 0.20 m/s`, heading error `< 0.45 rad`), and score a legal goal (`x ≥ 7.10 m`, `|y| ≤ 1.20 m`, `z ≤ 0.90 m`, zero handball). We evaluate every episode under two strict closed-loop post-goal protocols: *Mode A (`0.42 s`)* upright check (consistent with V2), and *Mode B (`1.50 s`)* extended closed-loop braking under the same native `StudentControl` network (zero frozen frames), awarding a *full stationary stop* only when the final `20` consecutive frames (`0.40 s`) simultaneously satisfy uprightness `> 0.88`, base height `> 0.34 m`, planar speed `< 0.12 m/s`, yaw rate `< 0.25 rad/s`, and mean joint angular velocity `< 0.45 rad/s`.

#figure(
  image("figs/tzs_fig1_architecture.pdf", width: 88%),
  caption: [System progression for *Dribble to Target Zone and Shoot*: physics/sensor diagnostics, Track A modular waypoint pipeline & landing-aware recovery, 5-round frontal DAgger, V2 vision-fade GPU RL anchor, and final *V3 Power-Stop* pure native-`25°` GPU RL with phase-conditional anchoring and smoothstep braking.],
)

== Network Architecture, Observation & Action Spaces

*Track A Modular Components.* `ReceivePolicy` (PPO `93→64→64→12` leg residual, `0.18 tanh(·)`, `5`-tick hold), `ShotAlignment` (`0.68–0.90 m` segmented radial orbit with velocity-direction feedback), `ShotDDPG` (`79→64→2` heading/gain residual over a frozen rolling-shot PPO base, `8`-tick macro-steps), and `LandingGate` (delays braking until swing-leg touchdown).

*Track B Single-Network Student (`RouteStudent`, `401,238` params, `1.54 MB`).* To eliminate state-transition fragility and respect the native `50×79` (`1.00 s` at `50 Hz`) sensor interface, both V2 and V3 deploy an identical compact finite-window MLP applying deterministic multi-scale temporal pooling—`8` raw frames `H[0:8]` (`0–0.16 s`), `6` × `3`-frame means over `H[8:26]` (`0.16–0.52 s`), and `2` × `12`-frame means over `H[26:50]` (`0.52–1.00 s`)—to compress `50×79` into `16×79 = 1,264`:
$ x_t = "Pool"_(8,6 times 3,2 times 12)(H_t) in RR^(1264) arrow.r "Linear"(1264, 256) arrow.r "LayerNorm" arrow.r "SiLU" arrow.r 192 arrow.r "SiLU" arrow.r 128 arrow.r "SiLU" arrow.r a_t in RR^(22). $
*Design Rationale:* Recurrent models (`GRU + AuxHead`) suffered severe closed-loop drift (`32/40` falls) because `8.6–9.3 cm` blind-zone estimation error accumulated inside recurrent hidden states. Multi-scale pooling across the full `1.00 s` buffer preserves pre-blind-zone ball velocity (via the coarse `0.52–1.00 s` slots) while keeping high-rate balance feedback (`0–0.16 s`), bounding estimation drift, and executing in `< 0.3 ms/tick` on 1 CPU thread. During V3 GPU RL training only, an *asymmetric critic* (`96→256→192→1`, LayerNorm-ELU) appends `5` training-only post-shot features `[had_zone_release, min(t_post/75, 1), v_xy, |ω_z|, min(stopped_frames/20, 1)]` to the `91D` base critic state so value estimation accurately tracks the `1.50 s` braking horizon.

== V2 Vision-Fade Anchor & V3 Power-Stop Anchored GPU RL

*From Filtered BC & 5-Round DAgger to Locked V2 Anchor.* Starting from random initialization, `120` curated trajectories from a privileged `22D` PPO rolling-shot teacher bootstrap a base student, followed by `5` iterative DAgger rounds (dropping post-fall frames and upweighting mild-tilt recoveries) to create a clean frontal-gait prior. V2 anchored GPU RL (`700` updates, `22.94M` steps, `16.4 min`) linearly faded near-ball vision assistance `0.50 → 0.00` over updates `1–150` followed by `550` pure native-`25°` updates, raising standard frontal zone goals to `20/40` with `0/40` falls—but leaving `14/40` pre-zone rollouts and `0/20` Mode-B full stops (`0.212 m/s` drift).

*V3 Power-Stop Pure Native-Camera GPU RL (`vision_assistance = 0.0` Throughout).* Warm-starting from locked V2 u700 (`8e01735f...`) and keeping V2 u700 as a frozen reference policy $mu_"V2"$, V3 trains `1,024` parallel GPU envs (`32`-step horizon = `32,768` transitions/update, correlated exploration `ρ = 0.65`, PPO clip `0.18`, cosine LR `4×10⁻⁵ → 8×10⁻⁶`, `std = 0.07`, `λ_anc = 0.028`) with *zero vision assistance from update 1*, introducing three targeted mechanisms:
1. *Phase-Conditional Policy Anchor (`w_anc(s_t)`):* Minimizes $cal(L)_"PPO" + lambda_"anc" EE_t space [w_"anc"(s_t) norm(mu_theta(x_t) - mu_"V2"(x_t))^2]$ with $w_"anc" = 1.0$ before zone entry (preserving V2's clean frontal dribble), $w_"anc" = 0.10$ inside the target zone prior to kick release (freeing forceful swing generation), and $w_"anc" = 0.0$ after kick release (completely releasing the policy from V2's post-shot forward drift so it can learn full closed-loop braking).
2. *Aim-Weighted Power Shot & Zone-Rollout Penalty:* On the first confirmed in-zone frontal retouch (`Δv_goal ≥ 0.25 m/s`, `heading < 0.45 rad`), V3 grants $r_"shot" = bb(1)_"stable" (4.0 + "aim" (3.5 v + p_"pow" max(v - 1.6, 0)^(1.5)))$ with $"aim" = exp(-0.5 (y_"proj" / 0.70)^2)$ (`p_pow = 2.5` in Round 1), while imposing a `-2.0` *rollout penalty* whenever the ball exits `x > 5.85 m` after controlled entry without a confirmed in-zone kick (directly targeting V2's `14/40` pass-through failure mode).
3. *Smoothstep Landing-to-Braking Ramp & 5-Criteria Dwell:* Following release, V3 waits `delay = 12` frames (`0.24 s`) prioritizing landing uprightness before ramping via cubic smoothstep $sigma(tau) = 3 tau^2 - 2 tau^3$ over `16` frames (`0.32 s`) into stationary braking:
$ r_"brake" = 0.115 bb(1)_"stable" e^(-8 v_(x y)^2 - 2 omega_z^2) + 0.06 bb(1)_("stop">0) - 0.105 v_(x y) - 0.022 |omega_z| - 0.004 overline(dot(q)^2) - 0.015 norm(Delta a)^2 - 0.12 overline((q - q_0)^2), $
paired with a terminal success bonus `22 + 3 v_shot + 8 · 1[stopped_frames ≥ 20]` over the `75`-frame (`1.50 s`) post-release window.

= Data, Experiments & Ablations

== Splits, Compliance Locks & Disjoint Dev-Only Selection

All `88` protected upstream assets (`q1_soccer.xml`, `Q1.yaml`, robot meshes/configs) pass SHA-256 integrity checks before and after training (`compliance.json`), alongside `107` passing automated tests in this repository (`100` modular tests + `7` release parity tests, `8` subtests; `124` in the archived upstream development log `pytest-final.txt`). Evaluation uses strictly disjoint seeds (`Track A`: `5` paired waypoint seeds `1921101–1921105`, `12` receive seeds `1950000+`, `5` isolated transition states; `Track B`: `60` disjoint seeds split into *Dev Selection* `1892000–1892019`, *Formal Original* `1890000–1890019`, and *Formal Held-Out* `1891000–1891019`).

*Two-Round Training & Strict Dev-Only Screening.* Round 1 (`u = 1..600`, `19.66M` steps, `17.6 min`, seed `61730001`) steadily raised Dev zone goals from `11/20` (`u100`, `0%` stop) to `17/20` (`u600`, `64.7%` stop, `0.007 m/s`, `1.51°` heading, `0` falls in Mode A & B). Round 2 (`u = 601..900`, `+9.83M` steps, `7.9 min`, seed `61730002`, `p_pow = 4.5`, shot weight `7.5 v`, fall `-10`) pushed Dev median shot speed higher (`1.75 m/s` at `u700`, `4` shots `≥ 2 m/s`), but lost `1–2` Dev zone goals (`15–16/20`) and dropped stop rates to `31–53%`. Under the pre-registered lexicographic Dev ranker (`selection.json`), *`round1/ppo-00600.pt`* (`bed32aaf...`) won cleanly and was locked before evaluating Formal 40 (Figure 2).

#figure(
  image("figs/tzs_fig2_training_curves.pdf", width: 99%),
  caption: [*(a)* Pure native-`25°` V3 Power-Stop GPU RL (`0%` vision assistance throughout) across Round 1 (`19.66M` steps, `17.6 min`) and Round 2 (`+9.83M` steps, `7.9 min`), with phase-conditional anchor loss bounded below `4.7×10⁻³`. *(b)* Disjoint Dev selection (`n = 20`, seeds `1892000–1892019`) across V2 and V3 checkpoints `u100–u900`: `round1/ppo-00600` achieves peak zone goals (`17/20`), peak full-stop rate (`64.7%`), `0.007 m/s` final speed, and `0` falls, locking cleanly prior to Formal 40 evaluation.],
)

== Quantitative Progression Across All 16 Method Variants

Table 1 tracks all `16` evaluated baselines, diagnostics, ablations, V2 anchor, and final V3 Power-Stop on the paired Formal 40 benchmark (`Original 20` + `Held-Out 20`):

#block[
#set text(size: 7.45pt)
#table(
  columns: (2.38fr, 0.86fr, 0.96fr, 0.96fr, 0.84fr, 1.46fr),
  align: (left, left, right, right, right, left),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 16 { rgb("#ecfdf5") } else if row == 15 { rgb("#eff6ff") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.3pt, y: 2.05pt),
  [*Variant / Method*], [*Sensor Mode*], [*Orig. 20* \ (Ent/ZG/Fall)], [*Held 20* \ (Ent/ZG/Fall)], [*Med. Spd* \ (m/s)], [*Primary Finding*],
  [0. Carry & Wait-for-Stop], [GT State], [13 / 0 / 0], [—], [—], [Zero friction (`0.76 m/s`): `0/20` stop],
  [1. Uniform-Vel. Extrapolation], [Native 25°], [14 / 2 / 10], [12 / 5 / 6], [1.24–1.27], [`8.5 cm` blind-zone contact error],
  [2. Pull-Back Re-View Corridor], [Native 25°], [14 / 0 / 0–2], [15 / 0 / 1–2], [—], [Lateral blind-band drift (`7/8` wide)],
  [3. Privileged 2D DDPG Teacher], [GT Ball], [14 / 6 / 0], [14 / 8 / 3], [3.31 / 3.98], [Proves rolling-ball shots (`14/40`)],
  [4. Privileged 22D PPO Teacher], [GT Ball], [14 / 7 / 2], [14 / 7 / 2], [4.94 / 5.47], [Teacher for 120 demos & DAgger],
  [5. Random-Init Filtered BC], [Global Ball], [6 / 0 / 15 (dev)], [—], [—], [Severe offline covariate shift],
  [6. Direct PPO from R1 Student], [Global Ball], [0 / 0 / 1], [0 / 0 / 0], [—], [Collapse to stationary standing],
  [7. DAgger R1 → R4 Student], [Global Ball], [12 / 4 / 8], [16 / 6 / 4], [1.72 / 5.03], [Tilt weighting cuts held falls 2/3],
  [8. DAgger R5 (Global Upper)], [Global Ball], [15 / 9 / 7], [15 / 5 / 7], [2.22 / 3.21], [No blind zone (`14/40`, peak `7.15`)],
  [9. Native 25° `VisionPolicy`], [Native 25°], [16 / 1 / 11], [15 / 1 / 15], [1.21 / 1.26], [`31/40` entries, blind-zone kick limit],
  [10. Native 25° `GRU+AuxHead`], [Native 25°], [0 / 0 / 14], [0 / 0 / 18], [—], [Hidden-state drift (`8.6–9.3 cm` err)],
  [11. Wide-Cam `48°/120°` DAgger], [Wide Cam], [13 / 2 / 9], [13 / 3 / 12], [peak 6.81], [Isolates blind zone (`2.5×` vs. `25°`)],
  [12. Unanchored GPU RL], [Native 25°], [17 / 9 / 1], [18 / 6 / 0], [1.10 / 1.91], [Sideways crab-walk reward hacking],
  [13. Anchored GPU RL V1], [Native 25°], [19 / 1 / 0], [19 / 1 / 1], [0.79 / 0.79], [Frontal `4.56°`, fast entry (`3/40` kick)],
  [14. V2 Anchor (`RouteStudent`, live)], [Native 25°], [#zcell(r2o)], [#zcell(r2h)], [#(f2(r2f.median_scoring_speed_m_s) + " (" + f2(r2f.peak_x5_speed_m_s) + " pk)")], [#raw(str(r2f.frontal_zone_goal) + "/40") ZG, #raw(str(r2f.fell)) falls, #raw(str(r2f.stopped_rate_pct) + "%") stop (#raw(f3(r2f.median_mode_b_final_speed_m_s) + " m/s"))],
  [*15. Final V3 Power-Stop (live)*], [*Native 25°*], [*#zcell(r3o)*], [*#zcell(r3h)*], [*#(f2(r3f.median_scoring_speed_m_s) + " (" + f2(r3f.peak_x5_speed_m_s) + " pk)")*], [*#(str(r3f.frontal_zone_goal) + "/40") ZG, #(str(r3f.fell) + "/" + str(r3f.extended_fell)) falls A&B, #(str(r3f.stopped_rate_pct) + "%") stop, #(f3(r3f.median_mode_b_final_speed_m_s) + " m/s")*],
)
]

== V2 vs. V3 Head-to-Head Ablations & Uncertainty Analysis

Table 2 details the direct Mode A & Mode B comparison between V2 and V3 alongside Track A's modular recovery ablations:

#block[
#set text(size: 7.7pt)
#table(
  columns: (2.05fr, 0.72fr, 0.90fr, 0.70fr, 0.78fr, 0.95fr, 0.85fr, 0.95fr),
  align: (left, right, right, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 { rgb("#e2e8f0") } else if row == 6 { rgb("#ecfdf5") } else if row == 3 { rgb("#eff6ff") } else if calc.odd(row) { rgb("#f8fafc") } else { white },
  inset: (x: 3.1pt, y: 2.3pt),
  [*Policy & Split*], [*Legal*], [*Frontal ZG*], [*Fall A/B*], [*Head °*], [*Score / Pk m/s*], [*End v m/s*], [*Mode-B Stop*],
  [V2 Original (`n=20`)], [#(str(r2o.legal_goal) + "/20")], [#zrate(r2o)], [#(str(r2o.fell) + " / " + str(r2o.extended_fell))], [#(f2(r2o.median_first_zone_heading_deg) + "°")], [#(f2(r2o.median_scoring_speed_m_s) + " / " + f2(r2o.peak_x5_speed_m_s))], [#f3(r2o.median_mode_b_final_speed_m_s)], [#srate(r2o)],
  [V2 Held-Out (`n=20`)], [#(str(r2h.legal_goal) + "/20")], [#zrate(r2h)], [#(str(r2h.fell) + " / " + str(r2h.extended_fell))], [#(f2(r2h.median_first_zone_heading_deg) + "°")], [#(f2(r2h.median_scoring_speed_m_s) + " / " + f2(r2h.peak_x5_speed_m_s))], [#f3(r2h.median_mode_b_final_speed_m_s)], [#srate(r2h)],
  [V2 Formal 40 Total], [#(str(r2f.legal_goal) + "/40")], [#zrate(r2f)], [#(str(r2f.fell) + " / " + str(r2f.extended_fell))], [#(f2(r2f.median_first_zone_heading_deg) + "°")], [#(f2(r2f.median_scoring_speed_m_s) + " / " + f2(r2f.peak_x5_speed_m_s))], [#f3(r2f.median_mode_b_final_speed_m_s)], [#srate(r2f)],
  [V3 Original (`n=20`)], [#(str(r3o.legal_goal) + "/20")], [#zrate(r3o)], [#(str(r3o.fell) + " / " + str(r3o.extended_fell))], [#(f2(r3o.median_first_zone_heading_deg) + "°")], [#(f2(r3o.median_scoring_speed_m_s) + " / " + f2(r3o.peak_x5_speed_m_s))], [#f3(r3o.median_mode_b_final_speed_m_s)], [#srate(r3o)],
  [V3 Held-Out (`n=20`)], [#(str(r3h.legal_goal) + "/20")], [#zrate(r3h)], [#(str(r3h.fell) + " / " + str(r3h.extended_fell))], [*#(f2(r3h.median_first_zone_heading_deg) + "°")*], [#(f2(r3h.median_scoring_speed_m_s) + " / ") *#f2(r3h.peak_x5_speed_m_s)*], [*#f3(r3h.median_mode_b_final_speed_m_s)*], [#srate(r3h)],
  [*V3 Formal 40 Total*], [*#(str(r3f.legal_goal) + "/40")*], [*#zrate(r3f)*], [*#(str(r3f.fell) + " / " + str(r3f.extended_fell))*], [*#(f2(r3f.median_first_zone_heading_deg) + "°")*], [*#(f2(r3f.median_scoring_speed_m_s) + " / " + f2(r3f.peak_x5_speed_m_s))*], [*#f3(r3f.median_mode_b_final_speed_m_s)*], [*#srate(r3f)*],
)
]

#text(size: 7.7pt, fill: rgb("#475569"))[_Track A Modular Ablations:_ Landing-aware post-kick braking lifts isolated standing goals `1/5 → 4/5` for Expert and `2/5 → 4/5` for DDPG at `5.9–6.3 m/s`; `0.20 s` shot blend + segmented radial orbit doubles sequence goals `1/5 → 2/5` with `0/5` falls and `5.15 m/s` peak.]

#figure(
  image("figs/tzs_fig3_ablations_uncertainty.pdf", width: 89%),
  caption: [*(a)* Paired Formal 40 progression across sensing, memory, anchoring, V2, and V3 Power-Stop (frontal zone goals ± Wilson 95% CI vs. fall rate). *(b)* Direct V2 vs. V3 Power-Stop comparison across Original (`20`), Held-Out (`20`), Formal (`40`), Pooled (`60`), and Mode-B 5-criteria full stationary stops (`0% → 62.1%`).],
)

*Uncertainty Quantification & Cross-Split Consistency.* Using exact Wilson 95% binomial CIs (Figure 3):
- *Standard Frontal In-Zone Goals:* V3 lifts Formal 40 performance by *`+22.5 pp`* from `50.0%` (`20/40`, CI `[35.2%, 64.8%]`) to *`72.5%`* (`29/40`, CI *`[57.2%, 83.9%]`*), and Pooled 60 performance by *`+21.7 pp`* from `55.0%` (`33/60`) to *`76.7%`* (`46/60`, CI *`[64.6%, 85.6%]`*). Remarkably, *Held-Out exceeds Original* (`15/20 = 75%` vs. `14/20 = 70%`, with `17/20 = 85%` on Dev), confirming zero selection overfitting.
- *Stability, Heading & Power-Stop Gains:* Across all 60 seeds, legal goals remain *`60/60 (100.0%)`* (CI `[94.0%, 100.0%]`) and falls remain *`0/60 (0.0%)`* under both Mode A and Mode B (`0` post-shot falls). Unanchoring post-release control cuts Mode-B median planar end speed *`24.4×`* (`0.212 → 0.009 m/s`, `0.003 m/s` held-out!) and mean joint velocity *`22×`* (`0.991 → 0.045 rad/s`), achieving *`18/29 (62.1%)`* full 5-criteria stops (CI `[44.0%, 77.3%]`, median stop time `1.671 s`), while simultaneously halving frontal heading error (`4.47° → 2.29°`) and raising scoring shot speed (`1.24 → 1.52 m/s`, `5` fast goals `≥ 2.0 m/s` vs. `0` in V2).

= In-Depth Discussion

== Detailed Failure Case Analysis

1. *V3 Non-Zone-Goal Formal Episodes (`11/40`, down from `20/40` in V2):* Zero formal episodes fall (`0/40`), miss the goal (`40/40` legal goals), or commit handball. Most importantly, V3's `-2.0` rollout penalty and aim-weighted retouch shaping slashed V2's dominant failure mode—entering the zone under control yet rolling straight through without an in-zone kick—from *`14/40` down to just `2/40`* (`1890003`, `1891019`), yielding a *`93.5%` (`29/31`)* in-zone conversion rate once controlled entry is established. The remaining `9/40` episodes miss the strict `ZoneControl` entry gate (briefly exceeding lateral/possession thresholds on approach), though all `9/9` still score clean legal goals (`4/9` even strike confirmed kicks inside `[5.15, 5.85] m`).
2. *V3 Unstopped Mode-B Zone Goals (`11/29`):* Among the `11` standard zone goals that did not satisfy all 5 stationary-stop criteria for `20` consecutive frames within `1.50 s`, *zero fell (`0/29`)*; `7/11` already decelerated below `0.11 m/s` (`0.020–0.105 m/s`), missing the consecutive-frame gate only by mild residual yaw rate (`0.11–0.38 rad/s`) or upper-body settling velocity (`0.23–0.54 rad/s`). Only `4/29` retained gentle follow-through drift (`0.14–0.31 m/s`).
3. *Track A Modular Failure Modes (`3/5` non-sequence seeds):* Seed `1921101` (`0.387 m/s` lateral roll) lagged `35°` behind cross-field drift; seed `1921104` overshot the `0.68–0.90 m` orbit ring (`2.52 m` peak) on retreat; seed `1921105` inadvertently rolled into the goal during reception (`1.26 m/s`).

== Method Limitations

1. *Shot Power vs. Blind-Zone Precision Ceiling:* Although V3 raises median scoring speed to `1.52 m/s` (`2.24 m/s` peak, `5` shots `≥ 2.0 m/s`) and Round 2 demonstrated `1.75 m/s` on Dev, stronger kicks still trade off against zone-entry consistency (`u700` lost `2` Dev zone goals) because planting the support foot closer inside the `0.75 m` camera blind zone amplifies `8–9 cm` contact uncertainty. Adding a short-horizon proprioceptive odometry ball-memory head is the cleanest path to `3+ m/s` strikes without losing entry accuracy.
2. *Entry-Gate Bottleneck (`9/40` misses):* Now that `29/31` controlled entries convert cleanly, improving pre-entry lateral alignment (`±0.24 m` starts) is the primary lever to lift V3 from `72.5%` toward `90%+`.
3. *Zero Rolling Resistance Sim-to-Real Gap:* Because `q1_soccer.xml` exhibits negligible rolling friction, gentle taps glide `> 2 m`. Real artificial turf introduces `0.3–0.8 m/s²` deceleration, requiring rolling-damping domain randomization before hardware deployment.

== Compute & Data Efficiency

- *GPU RL Training Efficiency:* V2 (`22.94M` steps in `16.4 min`) plus V3 Round 1 (`19.66M` steps in `17.6 min` = `1,055.8 s` at `≈ 18,600 transitions/s`) require just *`34.0 min` (`0.57 GPU-h`)* total on a single workstation GPU via `mujoco-warp`, while Round 2 (`9.83M` steps) took only `7.9 min`. Reusing V2 as both warm-start and phase-conditional anchor eliminated exploration collapse and kept training purely on native `25°` camera inputs.
- *Compact Deployment Overhead:* `RouteStudent` keeps an unchanged *401,238-parameter (`1.61 MB` float32)* footprint executing in *`< 0.3 ms/tick`* on 1 CPU thread (`> 65×` faster than the `20 ms` `50 Hz` real-time budget), enabling full 40-seed CPU verification in under `30 s` on both Linux and WSL2 with zero GPU or OpenGL requirement.

#v(0.15em)
= References

#set par(hanging-indent: 1.5em, leading: 0.38em, spacing: 0.35em)
#text(size: 7.5pt)[
  [1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," _arXiv:1707.06347_, 2017.

  [2] T. P. Lillicrap et al., "Continuous Control with Deep Reinforcement Learning (DDPG)," in _ICLR_, 2016.

  [3] S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," in _AISTATS_, 2011.

  [4] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," in _Robotics: Science and Systems (RSS)_, 2018.

  [5] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," in _IEEE/RSJ IROS_, 2012; and Google DeepMind, _MuJoCo Warp (v3.17.0)_, 2025.

  [6] MohismLab, _Master Project Q1 Robot Soccer_ (`q1_soccer.xml`, `BoundedSoccerPlayer`, and `q1-course-evaluation-v3`), GitHub, 2026.
]
