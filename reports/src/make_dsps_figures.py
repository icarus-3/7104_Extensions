"""Generate publication-grade figures for the DSPS Technical Report & Showcase Page.
Author: Long Yongtu (MC64648)
"""
import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports/src/figs"
DOCS: Path | None = REPO / "docs/assets/dsps"
RESULTS: dict | None = None


def _save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", dpi=240, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{stem}.png", dpi=240, bbox_inches="tight", metadata={"Software": ""})
    if DOCS is not None:
        DOCS.mkdir(parents=True, exist_ok=True)
        fig.savefig(DOCS / f"{stem}.png", dpi=240, bbox_inches="tight", metadata={"Software": ""})

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return 100 * p, 100 * max(0.0, p - (center - half)), 100 * max(0.0, (center + half) - p)


# ======================== FIGURE 1: DSPS ARCHITECTURE ========================
def make_fig1():
    fig, ax = plt.subplots(figsize=(10.5, 4.35))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, title_c="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                           facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.36, "\n".join(lines), ha="center", va="top",
                fontsize=6.4, color="#334155", linespacing=1.32)

    def arrow(x1, y1, x2, y2, col="#475569", ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                              color=col, linewidth=1.15, linestyle=ls)
        ax.add_patch(arr)

    # Stage 1 band
    ax.add_patch(FancyBboxPatch((0.12, 2.42), 10.26, 1.82, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.0))
    ax.text(0.28, 4.12, "Stage 1 (Training Only): Phase-Free GPU-Parallel Privileged RL + AMP Teacher (8,192 Envs, CUDA Graph)",
            fontsize=8.0, fontweight="bold", color="#1e3a8a", va="top")

    box(0.28, 2.56, 2.05, 1.32, "MuJoCo-Warp 5-Stage Env", [
        "N = 8,192 envs (~160k stp/s)",
        "Cohorts: 35% 360° rand,",
        "25% official, 40% shoot RSI",
        "Pelvis/ball impulses + DR",
        "Exact 500 Hz Q1 PD plant",
    ], "#ffffff", "#60a5fa", "#1d4ed8")

    box(2.60, 3.16, 2.15, 0.72, "Privileged Actor Obs (310D)", [
        "5x50 proprio + 22D prev act",
        "+ 38D local poles/ball/goal",
    ], "#ffffff", "#60a5fa", "#1d4ed8")

    box(2.60, 2.56, 2.15, 0.50, "Asymmetric Critic (334D)", [
        "Actor + 24D priv. (vel, feet, push)",
    ], "#fefce8", "#eab308", "#854d0e")

    box(5.05, 2.56, 2.35, 1.32, "TeacherActorCritic + AMP", [
        "Actor: 512->256->256->22 (ELU)",
        "Dual Critics: V_task & V_AMP",
        "Adv = A_task + 0.20 A_AMP",
        "LSGAN Disc (106->512->256->1)",
        "Warm-start from Slalom Gold",
    ], "#ffffff", "#3b82f6", "#1e40af")

    box(7.72, 2.56, 2.50, 1.32, "Frozen DSPS Teacher", [
        "Official 103/103 (100% pass)",
        "Unseen 360°: 124/128 (96.9%)",
        "Goals & 2.5s stand: 128/128",
        "Queries exact a*_t & 38D aux",
        "Discarded after DAgger!",
    ], "#dbeafe", "#2563eb", "#1e3a8a")

    arrow(2.33, 3.48, 2.60, 3.48, "#2563eb")
    arrow(2.33, 2.81, 2.60, 2.81, "#ca8a04")
    arrow(4.75, 3.48, 5.05, 3.48, "#2563eb")
    arrow(4.75, 2.81, 5.05, 2.81, "#ca8a04")
    arrow(7.40, 3.22, 7.72, 3.22, "#1e40af")

    # Stage 2 band
    ax.add_patch(FancyBboxPatch((0.12, 0.10), 10.26, 1.92, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=1.0))
    ax.text(0.28, 1.92, "Stage 2 (Deployable Onboard Student): Interactive Vision DAgger — Zero Privileged State, Zero Fixed Clock",
            fontsize=8.0, fontweight="bold", color="#065f46", va="top")

    box(0.28, 0.96, 2.05, 0.78, "Onboard 25 Hz Camera", [
        "32x32x3 RGB + optical flow",
        "df = I_t - I_{t-1} + CoordConv",
        "Cached on odd ticks (50% CNN)",
    ], "#ffffff", "#34d399", "#047857")

    box(0.28, 0.23, 2.05, 0.64, "Onboard Proprio (275D)", [
        "5x50 body/IMU + 22D prev act",
        "+ gyro-z (cos, sin) + cam flag",
    ], "#ffffff", "#34d399", "#047857")

    box(2.60, 0.96, 2.25, 0.78, "CoordFlow Vision Enc.", [
        "Conv 8->32->64 (16x16) + KP16",
        "Conv 64->96 (8x8) + KP8 + Pool",
        "Spatial Soft-Argmax -> 192D",
    ], "#ffffff", "#10b981", "#065f46")

    box(2.60, 0.23, 2.25, 0.64, "Proprio Encoder (256D)", [
        "275 -> 256 -> 256 (LN + SiLU)",
        "No global XY, no nominal clock",
    ], "#ffffff", "#10b981", "#065f46")

    box(5.12, 0.23, 2.38, 1.51, "Recurrent Belief & Heads", [
        "2-Layer GRU (448 -> 512, LN)",
        "Aux Head: 512->256->38D geom",
        "  (ball/poles/stage/goal/scored)",
        "Act Head: (512+256+38)->512",
        "  ->256->22D joint targets",
        "4.17M params | Smooth-L1+CE",
    ], "#ffffff", "#059669", "#064e3b")

    box(7.78, 0.23, 2.44, 1.51, "Real-Time CPU Deployment", [
        "1-thread CPU: 1.47 ms / tick",
        "  (even 2.00 ms, odd 0.94 ms)",
        "13.6x faster than 20 ms budget",
        "Official 320: 98.1% (314/320)",
        "Goals & 2.5s stand: 319/320",
        "Unseen 360°: 86.7% (111/128)",
    ], "#d1fae5", "#047857", "#064e3b")

    arrow(2.33, 1.35, 2.60, 1.35, "#059669")
    arrow(2.33, 0.55, 2.60, 0.55, "#059669")
    arrow(4.85, 1.35, 5.12, 1.23, "#059669")
    arrow(4.85, 0.55, 5.12, 0.70, "#059669")
    arrow(7.50, 0.98, 7.78, 0.98, "#047857")

    # Clean orthogonal corridor arrow for DAgger supervision (zero overlap with Stage 2 title!)
    ax.plot([8.97, 8.97, 6.31, 6.31], [2.42, 2.22, 2.22, 2.04], color="#7c3aed", lw=1.35, ls="--")
    arrow(6.31, 2.10, 6.31, 2.01, "#7c3aed", ls="-")
    ax.text(7.64, 2.22, "Interactive DAgger (1,600 EGL eps): a*_t & 38D aux supervision",
            ha="center", va="center", fontsize=6.3, color="#5b21b6", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f3ff", edgecolor="#a78bfa", linewidth=0.8))

    plt.tight_layout(pad=0.15)
    _save(fig, "dsps_fig1_architecture")
    plt.close(fig)


# ======================== FIGURE 2: TRAINING & DAGGER ABLATIONS ========================
def make_fig2():
    tlog = [json.loads(l) for l in (REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/results/teacher_train_log.jsonl").read_text().splitlines() if l.strip()]
    iters = np.array([r["iter"] for r in tlog])
    steps_m = iters * 8192 * 24 / 1e6
    fc_goal = np.array([100 * r["fc_goal"] for r in tlog])
    fc_stand = np.array([100 * r["fc_stand"] for r in tlog])
    fall = np.array([100 * r["fall"] for r in tlog])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.25))

    ax1.plot(steps_m, fc_goal, color="#1d4ed8", lw=1.9, label="Full-Course Goal Rate (%)")
    ax1.plot(steps_m, fc_stand, color="#059669", lw=2.0, label="Full-Course Goal + 2.5s Stand (%)")
    ax1.plot(steps_m, fall, color="#dc2626", lw=1.4, ls="--", label="Episode Fall Rate (%)")
    ax1.axvspan(0, 260 * 8192 * 24 / 1e6, color="#eff6ff", alpha=0.7, label="Difficulty Ramp (0.5→1.0)")
    ax1.set_xlim(0, 180)
    ax1.set_ylim(-2, 105)
    ax1.set_xlabel("GPU Environment Steps (Millions)")
    ax1.set_ylabel("Episode Rate (%)")
    ax1.set_title("(a) Stage 1 DSPS RL+AMP Teacher Convergence (8,192 Envs)")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="center right", frameon=True, framealpha=0.94, fontsize=6.4)
    ax1.annotate("Stand-Hold\nPhase Transition\n(~60M steps)", xy=(62, 62), xytext=(22, 42),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
                 fontsize=6.3, color="#065f46", fontweight="bold")

    # Panel B: DAgger Round Progression (Slalom-only vs Full DSPS)
    rounds = np.array([0, 1, 2])
    # Slalom-only: R0/R1/R2 generalized (/48) and holdout sample (/64)
    sl_gen = [100 * 40 / 48, 100 * 39 / 48, 100 * 47 / 48]
    sl_hold = [0.0, 0.0, 100.0]
    # Full DSPS: R0/R1/R2 generalized (/48) and P1/P2 chain compliance
    ds_gen = [100 * 37 / 48, 100 * 39 / 48, 100 * 42 / 48]
    ds_p12 = [0.0, 0.0, 100.0]

    ax2.plot(rounds, sl_gen, color="#0284c7", marker="o", lw=1.8, label="Slalom-Only: Unseen 360° (n=48)")
    ax2.plot(rounds, sl_hold, color="#0284c7", marker="s", lw=1.5, ls="--", label="Slalom-Only: Holdout Sample (n=64)")
    ax2.plot(rounds, ds_gen, color="#059669", marker="^", lw=1.9, label="Full DSPS: Unseen 360° (n=48)")
    ax2.plot(rounds, ds_p12, color="#7c3aed", marker="D", lw=1.6, ls=":", label="Full DSPS: P1/P2 Retouch Chains")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Round 0\n(BC / β=0.25–1.0)", "Round 1\n(Interactive DAgger)", "Round 2\n(+2.2× Arc Weighting)"])
    ax2.set_ylim(-5, 110)
    ax2.set_ylabel("Pass / Compliance Rate (%)")
    ax2.set_title("(b) Stage 2 Vision DAgger Ablation Across Rounds")
    ax2.grid(alpha=0.25, ls="--")
    ax2.legend(loc="center left", frameon=True, framealpha=0.94, fontsize=6.2)
    ax2.annotate("Strict P1/P2 retouch\nresolved at Round 2!", xy=(2.0, 100.0), xytext=(1.15, 58),
                 arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0),
                 fontsize=6.4, color="#5b21b6", fontweight="bold")

    plt.tight_layout(pad=0.9)
    _save(fig, "dsps_fig2_training_ablations")
    plt.close(fig)


# ======================== FIGURE 3: PROGRESSION & UNCERTAINTY ========================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.35))

    # Panel A: 5-stage methodological progression on frozen 320 holdout with Wilson 95% CIs
    labels = [
        "Open-Loop /\nSingle-Win.",
        "TV-LQR\nProprio",
        "TV-LQR\nVision",
        "Opt.-Flow\nProprio",
        "Opt.-Flow\nVis. Ens.",
        "GPU RL+AMP\nSlalom Vis.",
        "Final DSPS\nFull Chain",
    ]
    passed = [0, 41, 97, 71, 159, 318, 314]
    n_tot = 320
    vals, lo, hi = [], [], []
    for k in passed:
        p, e_lo, e_hi = wilson_ci(k, n_tot)
        vals.append(p); lo.append(e_lo); hi.append(e_hi)
    colors = ["#94a3b8", "#60a5fa", "#3b82f6", "#f59e0b", "#d97706", "#0284c7", "#059669"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.62, color=colors, edgecolor="#1e293b", linewidth=0.55)
    ax1.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.8)
    for b, k, p, e_hi in zip(bars, passed, vals, hi):
        ax1.text(b.get_x() + b.get_width() / 2, min(105, p + e_hi + 2.2), f"{p:.1f}%\n({k})",
                 ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.2)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("320-Case Holdout Pass Rate (%) ± 95% CI")
    ax1.set_title("(a) Methodological Evolution on Frozen 320 Holdout")
    ax1.grid(axis="y", alpha=0.25, ls="--")

    # Panel B: Generalization & Cross-Renderer Robustness (Final DSPS Vision Student)
    s_labels = [
        "Reg.\n(7)",
        "Hold.\n(96)",
        "Hist.\n(96)",
        "Multi-Ax\n(96)",
        "Hi-Imp\n(32)",
        "Unseen\n360° (128)",
        "Extreme\nStr. (64)",
        "WSL2\n320",
        "WSL2\n360° (128)",
        "WSL2\nStr. (64)",
    ]
    # Live software-renderer measurements from summary.json when provided; archived EGL from acceptance_egl_hw.json
    egl_path = REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_egl_hw.json"
    egl = json.loads(egl_path.read_text(encoding="utf-8"))
    if RESULTS is not None and "student" in RESULTS:
        st = RESULTS["student"]
        wsl_320 = int(st["registered"]["full_pass"])
        wsl_128 = int(st["unseen_generalized_128"]["full_pass"])
        wsl_64 = int(st["extreme_stress_64"]["full_pass"])
    else:
        wsl_path = REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_llvmpipe_wsl.json"
        wsl = json.loads(wsl_path.read_text(encoding="utf-8"))
        wsl_320 = int(wsl["official_320_total"]["full_pass"])
        wsl_128 = int(wsl["unseen_generalized_128"]["full_pass"])
        wsl_64 = int(wsl["extreme_stress_64"]["full_pass"])
    s_k = [
        int(egl["regression"]["full_pass"]),
        int(egl["holdout_96"]["full_pass"]),
        int(egl["historical_holdout_96"]["full_pass"]),
        int(egl["multi_axis_holdout_96"]["full_pass"]),
        int(egl["high_impulse_holdout_32"]["full_pass"]),
        int(egl["unseen_generalized_128"]["full_pass"]),
        int(egl["extreme_stress_64"]["full_pass"]),
        wsl_320,
        wsl_128,
        wsl_64,
    ]
    s_n = [7, 96, 96, 96, 32, 128, 64, 320, 128, 64]
    s_cols = ["#059669"] * 5 + ["#0284c7", "#7c3aed", "#ea580c", "#f59e0b", "#d97706"]
    sv, slo, shi = [], [], []
    for k, n in zip(s_k, s_n):
        p, e_lo, e_hi = wilson_ci(k, n)
        sv.append(p); slo.append(e_lo); shi.append(e_hi)
    xs = np.arange(len(s_labels))
    bars2 = ax2.bar(xs, sv, width=0.64, color=s_cols, edgecolor="#1e293b", linewidth=0.55)
    ax2.errorbar(xs, sv, yerr=[slo, shi], fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.2)
    for b, p, e_hi in zip(bars2, sv, shi):
        ax2.text(b.get_x() + b.get_width() / 2, min(106.5, p + e_hi + 1.8), f"{p:.1f}%",
                 ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#0f172a")
    ax2.axvline(4.5, color="#94a3b8", ls=":", lw=0.9)
    ax2.axvline(6.5, color="#94a3b8", ls=":", lw=0.9)
    ax2.text(2.0, 112, "Official 320 (NVIDIA EGL)", ha="center", fontsize=5.9, color="#065f46", fontweight="bold")
    ax2.text(5.5, 112, "EGL Unseen", ha="center", fontsize=5.9, color="#1d4ed8", fontweight="bold")
    ax2.text(8.0, 112, "WSL2 Mesa llvmpipe", ha="center", fontsize=5.9, color="#c2410c", fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(s_labels, fontsize=5.6)
    ax2.set_ylim(0, 121)
    ax2.set_ylabel("Full DSPS Pass Rate (%) ± Wilson 95% CI")
    ax2.set_title("(b) Final DSPS Generalization & Cross-Renderer Transfer")
    ax2.grid(axis="y", alpha=0.25, ls="--")

    plt.tight_layout(pad=0.9)
    _save(fig, "dsps_fig3_benchmark_uncertainty")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--docs-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.fig_dir is not None:
        OUT = args.fig_dir
        DOCS = args.docs_dir  # None when building into isolated output dir
    elif args.docs_dir is not None:
        DOCS = args.docs_dir
    if args.results is not None and args.results.is_file():
        RESULTS = json.loads(args.results.read_text(encoding="utf-8"))
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 DSPS figures cleanly!")
