"""Generate publication-grade figures for the DSPS Technical Report & Showcase Page.
Author: Long Yongtu (MC64648)
"""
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
DOCS = REPO / "docs/assets/dsps"
DATA = json.loads((REPO / "reports/src/results.json").read_text())
OUT.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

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
    t, student = DATA['teacher'], DATA['student']
    total = student['registered']
    general = student['unseen_generalized_128']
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
        f"Regression + primary: {t['official_shoot']['full_pass']}/103",
        f"Random starts: {t['gen_shoot']['full_pass']}/128",
        f"Goals + hold: {t['gen_shoot']['stand_ok']}/128",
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
        "Headless Mesa llvmpipe",
        "1 CPU thread per rollout",
        "32 x 32 RGB and IMU",
        f"Registered: {total['full_pass']}/320",
        f"Goals + hold: {total['stand_ok']}/320",
        f"Random starts: {general['full_pass']}/128",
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
    for dest in (OUT / "dsps_fig1_architecture.pdf", OUT / "dsps_fig1_architecture.png", DOCS / "dsps_fig1_architecture.png"):
        fig.savefig(dest, dpi=240, bbox_inches="tight")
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

    records = [json.loads(x) for x in (REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/results/student_dagger_log.jsonl").read_text().splitlines()]
    rounds = [e["round"] for e in records]
    for group, metric, label, color in (
        ("gen_shoot", "full_pass", "Random starts (48)", "#1d4ed8"),
        ("official_shoot", "full_pass", "Validation (31 / 31 / 103)", "#047857"),
        ("official_shoot", "chains_p12_ok", "P1/P2 diagnostic", "#7c3aed")):
        values = [e["eval"][group] for e in records]
        ax2.plot(rounds, [100*r[metric]/r["n"] for r in values],marker="o",color=color,label=label)
    ax2.set(xticks=rounds,xlabel="DAgger refinement round",ylim=(-5,110),ylabel="Rate (%)")
    ax2.set_title("(b) Logged refinement on the original training machine")
    ax2.grid(alpha=0.25,ls="--")
    ax2.legend(loc="center left",fontsize=7.2)
    plt.tight_layout(pad=0.9)
    for dest in (OUT / "dsps_fig2_training_ablations.pdf", OUT / "dsps_fig2_training_ablations.png", DOCS / "dsps_fig2_training_ablations.png"):
        fig.savefig(dest, dpi=240, bbox_inches="tight")
    plt.close(fig)


# Frozen-policy scores recounted from the run
def make_fig3():
    d = DATA["student"]
    groups = [("Primary*", "holdout_96"), ("Historical","historical_holdout_96"),
              ("Multi-axis","multi_axis_holdout_96"), ("High impulse","high_impulse_holdout_32"),
              ("Remaining 224","other224"), ("All 320","registered"),
              ("Random starts","unseen_generalized_128"), ("Strong push","extreme_stress_64")]
    fields = [("goal_scored","Goal"),("stand_ok","Goal + hold"),("full_pass","Full pass")]
    key = "full_pass"
    chart = "DSPS    /    Full pass by suite"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4,3.38), gridspec_kw={"width_ratios":[1.23,1]})
    y = np.arange(len(groups))
    labels = [label for label,k in groups]
    values = [d[k] for label,k in groups]
    pts = [wilson_ci(r[key], r["n"]) for r in values]
    for j,(r,(v,lo,hi)) in enumerate(zip(values,pts)):
        color = "#047857" if groups[j][1] in ("formal","registered") else "#1d4ed8"
        left.errorbar(v,j,xerr=[[lo],[hi]],fmt='o',color=color,capsize=3,lw=1.55,markersize=5)
        left.text(103,j,f"{r[key]}/{r['n']}",va="center",ha="left",weight="bold",color=color,fontsize=7.4)
    left.set(xlim=(-1,123),xticks=np.arange(0,101,20),yticks=y,yticklabels=labels,ylim=(len(y)-0.5,-0.5))
    left.set_xlabel("Rate (%) with 95% Wilson interval")
    left.set_title(chart,loc="left",fontweight="bold",pad=12)
    left.grid(axis="x",color="#dce6ed",lw=0.7)
    left.set_axisbelow(True)
    a = np.array([[100*r[f]/r["n"] for f,_ in fields] for r in values])
    right.imshow(a,cmap="Blues",vmin=0,vmax=115,aspect="auto")
    right.set(xticks=np.arange(len(fields)),xticklabels=[l for _,l in fields],yticks=y,yticklabels=labels)
    right.tick_params(length=0,pad=5)
    right.set_title("Observed frequency (%)", loc="left",fontweight="bold",pad=12)
    for j,row in enumerate(a):
        for i,val in enumerate(row):
            right.text(i,j,f"{val:.1f}",ha="center",va="center",fontsize=7.6,
                       color="white" if val>=66 else "#142b49",fontweight="bold")
    for ax in (left,right):
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(w_pad=2)
    for dest in (OUT / "dsps_fig3_benchmark_uncertainty.pdf", OUT / "dsps_fig3_benchmark_uncertainty.png", DOCS / "dsps_fig3_benchmark_uncertainty.png"):
        fig.savefig(dest, dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 DSPS figures cleanly!")
