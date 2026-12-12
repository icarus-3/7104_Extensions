"""Generate publication-grade figures for the Receive & Shoot Technical Report & Showcase Page.
Author: Zhu Ruijie (MC65809)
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
DOCS = REPO / "docs/assets/receive_and_shoot"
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
    "legend.fontsize": 6.5,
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


# ======================== FIGURE 1: ARCHITECTURE & EVOLUTION ========================
def make_fig1():
    f = DATA['receive']['formal']
    a = DATA['receive']['all']
    fig, ax = plt.subplots(figsize=(10.5, 4.30))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.30)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, title_c="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                           facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="top",
                fontsize=7.5, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.35, "\n".join(lines), ha="center", va="top",
                fontsize=6.35, color="#334155", linespacing=1.32)

    def arrow(x1, y1, x2, y2, col="#475569", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                                     color=col, linewidth=1.15, linestyle=ls))

    # Top band: Modular Waypoint Receive-and-Shoot + Privileged Teacher Data
    ax.add_patch(FancyBboxPatch((0.12, 2.48), 10.26, 1.72, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#fefce8", edgecolor="#fde047", linewidth=1.0))
    ax.text(0.28, 4.10, "Track A (Modular Foundation & Teacher Data): Waypoint Receive-Align-Shoot + Privileged Rolling-Ball Teacher",
            fontsize=7.9, fontweight="bold", color="#854d0e", va="top")

    box(0.28, 2.60, 2.22, 1.28, "Physics & Sensor Diagnosis", [
        "Official q1_soccer.xml (unmod.):",
        "Zero rolling friction (~-6e-6 m/s^2)",
        "-> Wait-to-stop impossible (0/20)",
        "25° camera: 0.75 m blind zone,",
        "0.12 s delay, 10% frame dropout",
    ], "#ffffff", "#facc15", "#854d0e")

    box(2.78, 2.60, 2.35, 1.28, "Modular Waypoint Pipeline", [
        "RUN -> RECEIVE -> ALIGN -> SHOOT",
        "ReceivePPO (93->64->64->12D, 0.18)",
        "Segmented radial orbit (0.68-0.90m)",
        "ShotDDPG (79->64->2D, 0.20s mix)",
        "LandingGate recovery (4/5 stand)",
    ], "#ffffff", "#eab308", "#854d0e")

    box(5.40, 2.60, 2.25, 1.28, "Privileged Zone Teacher", [
        "22D PPO rolling shooter (iter 120)",
        "Median shot speed: 4.94-5.47 m/s",
        "Privileged training data",
        "Curates 120 demos + online labels",
        "Used ONLY in training!",
    ], "#ffffff", "#d97706", "#92400e")

    box(7.92, 2.60, 2.30, 1.28, "Iterative DAgger Base", [
        "Random-init RouteStudent",
        "Filtered BC -> 5-round DAgger",
        "Drop fallen frames, weight tilt",
        "Privileged historical baseline",
        "Provides frontal gait anchor",
    ], "#fef3c7", "#d97706", "#92400e")

    arrow(2.50, 3.24, 2.78, 3.24, "#ca8a04")
    arrow(5.13, 3.24, 5.40, 3.24, "#ca8a04")
    arrow(7.65, 3.24, 7.92, 3.24, "#b45309")

    # Bottom band: Final Single-Network Native 25-deg Camera Champion (V2)
    ax.add_patch(FancyBboxPatch((0.12, 0.08), 10.26, 1.88, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.0))
    ax.text(0.28, 1.88, "Track B (Final Deployed Single-Network V2): Anchored GPU RL with 100% Native 25° Onboard Camera",
            fontsize=7.9, fontweight="bold", color="#1e3a8a", va="top")

    box(0.28, 0.20, 2.18, 1.46, "Native 25° Camera Input", [
        "Official 50x79 sensor buffer",
        "Newest 16 frames (0.32 s)",
        "  -> 16 x 79 = 1,264D input",
        "Retains 0.75 m blind zone,",
        "0.12 s lag, noise & 10% drop",
        "ZERO ground truth at inference",
    ], "#ffffff", "#60a5fa", "#1d4ed8")

    box(2.74, 0.20, 2.38, 1.46, "RouteStudent (401K Params)", [
        "Linear(1264 -> 256) + LN + SiLU",
        "Linear(256 -> 192) + SiLU",
        "Linear(192 -> 128) + SiLU",
        "Linear(128 -> 22D joint targets)",
        "1.61 MB float32 (<0.3 ms CPU)",
        "Single network, zero state machine",
    ], "#ffffff", "#3b82f6", "#1e40af")

    box(5.40, 0.20, 2.28, 1.46, "Anchored GPU RL (V2)", [
        "mujoco-warp (700 upd, 22.9M stp)",
        "Vision assist fade: 0.5->0.0 (u150)",
        "550 pure native-camera updates",
        "Anchor regularizes the gait",
        "Zone entry + retouch + frontal",
        "Wall-clock: 16.4 min (0.27 GPU-h)",
    ], "#ffffff", "#2563eb", "#1e3a8a")

    box(7.96, 0.20, 2.26, 1.46, "Formal 40 & 60-Seed Eval", [
        "Formal = original + held",
        f"  Controlled entries: {f['controlled_entry']}/40",
        f"  Legal goals: {f['legal_goal']}/40",
        f"  Frontal zone goals: {f['frontal_zone_goal']}/40",
        f"  Falls: {f['fell']}/40 ({a['fell']}/60 incl. dev)",
        f"  Strict median: {f['median_heading_err_deg']} deg",
    ], "#dbeafe", "#1d4ed8", "#1e3a8a")

    arrow(2.46, 0.93, 2.74, 0.93, "#2563eb")
    arrow(5.12, 0.93, 5.40, 0.93, "#2563eb")
    arrow(7.68, 0.93, 7.96, 0.93, "#1e40af")

    # Clean corridor arrow from DAgger anchor to Anchored GPU RL
    ax.plot([9.07, 9.07, 6.54, 6.54], [2.48, 2.22, 2.22, 2.02], color="#059669", lw=1.35, ls="--")
    arrow(6.54, 2.08, 6.54, 1.98, "#059669", ls="-")
    ax.text(7.80, 2.22, "Frontal-Gait Anchor & Warm-Start (SHA db724065...)",
            ha="center", va="center", fontsize=6.3, color="#065f46", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ecfdf5", edgecolor="#34d399", linewidth=0.8))

    plt.tight_layout(pad=0.15)
    for dest in (OUT / "rs_fig1_architecture.pdf", OUT / "rs_fig1_architecture.png", DOCS / "rs_fig1_architecture.png"):
        fig.savefig(dest, dpi=240, bbox_inches="tight")
    plt.close(fig)


# ======================== FIGURE 2: GPU RL V2 LEARNING CURVE & ANCHOR ========================
def make_fig2():
    rows = [json.loads(l) for l in (REPO / "experiments/receive_shoot_onboard_dagger_gpu_rl/results/gpu_rl_v2_training.jsonl").read_text().splitlines() if l.strip()]
    steps_m = np.array([r["transitions"] / 1e6 for r in rows])
    zgoal_rate = np.array([100.0 * r["zone_goal_rate"] for r in rows])
    vis_assist = np.array([100.0 * r["vision_assistance"] for r in rows])
    fall_rate = np.array([100.0 * r["falls"] / max(1, r["completed"]) for r in rows])
    retouches = np.array([r["retouch_bonuses"] for r in rows])
    releases = np.array([r["frontal_releases"] for r in rows])
    anchor = np.array([r["anchor_loss"] * 1e3 for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.25))

    ax1.plot(steps_m, zgoal_rate, color="#1d4ed8", lw=2.0, label="Train Frontal Zone-Goal Rate (%)")
    ax1.plot(steps_m, fall_rate, color="#dc2626", lw=1.4, ls="--", label="Train Episode Fall Rate (%)")
    ax1.plot(steps_m, vis_assist, color="#f59e0b", lw=1.5, ls=":", label="Vision-Assist Schedule (%)")
    ax1.axvspan(0, 4.915, color="#fef3c7", alpha=0.45, label="Vision Fade (u1→150)")
    ax1.set_xlim(0, 23.5)
    ax1.set_ylim(-2, 60)
    ax1.set_xlabel("GPU Environment Transitions (Millions)")
    ax1.set_ylabel("Rate / Schedule (%)")
    ax1.set_title("(a) V2 GPU RL Convergence Under Native 25° Camera")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.2)
    ax1.text(6.0, 50.5, "100% Native 25° Camera\n(550 Updates, 0% Assist)", fontsize=6.4, color="#92400e", fontweight="bold")

    ax2.plot(steps_m, releases, color="#059669", lw=1.9, label="Frontal In-Zone Releases / Log")
    ax2.plot(steps_m, retouches, color="#7c3aed", lw=1.7, ls="-.", label="In-Zone Retouch Bonuses / Log")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(steps_m, anchor, color="#ea580c", lw=1.4, ls="--", label="Anchor Loss (×10⁻³, right)")
    ax2.set_xlim(0, 23.5)
    ax2.set_ylim(0, 1220)
    ax2_r.set_ylim(0, 6.0)
    ax2.set_xlabel("GPU Environment Transitions (Millions)")
    ax2.set_ylabel("Event Count per 20-Update Window")
    ax2_r.set_ylabel("Frontal Gait Anchor Loss (×10⁻³)", color="#c2410c")
    ax2.set_title("(b) In-Zone Shooting Emergence vs. Gait Anchor Regularization")
    ax2.grid(alpha=0.25, ls="--")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=6.2)

    plt.tight_layout(pad=0.9)
    for dest in (OUT / "rs_fig2_training_curves.pdf", OUT / "rs_fig2_training_curves.png", DOCS / "rs_fig2_training_curves.png"):
        fig.savefig(dest, dpi=240, bbox_inches="tight")
    plt.close(fig)


# Frozen-policy scores recounted from the run
def make_fig3():
    d = DATA["receive"]
    groups = [("Original","original"), ("Held","held"), ("Formal 40","formal"),
              ("Dev","dev"), ("All 60","all")]
    fields = [("legal_goal","Goal"),("controlled_entry","Entry"),("in_zone_kick","Zone kick"),
              ("frontal_zone_goal","Strict"), ("fell","Fall")]
    key = "frontal_zone_goal"
    chart = "Receive & Shoot    /    Strict success"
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
    for dest in (OUT / "rs_fig3_ablations_uncertainty.pdf", OUT / "rs_fig3_ablations_uncertainty.png", DOCS / "rs_fig3_ablations_uncertainty.png"):
        fig.savefig(dest, dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 Receive & Shoot figures cleanly!")
