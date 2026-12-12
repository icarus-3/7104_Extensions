"""Generate publication-grade figures for Dribble to Target Zone and Shoot (V3 Power-Stop).
Author: Zhu Ruijie (MC65809)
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
DOCS: Path | None = REPO / "docs/assets/dribble_target_zone_shoot"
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
    "legend.fontsize": 6.4,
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


# ======================== FIGURE 1: ARCHITECTURE & V3 POWER-STOP ========================
def make_fig1():
    fig, ax = plt.subplots(figsize=(10.5, 4.35))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, title_c="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                           facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=7.4, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.34, "\n".join(lines), ha="center", va="top",
                fontsize=6.3, color="#334155", linespacing=1.31)

    def arrow(x1, y1, x2, y2, col="#475569", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                                     color=col, linewidth=1.15, linestyle=ls))

    # Top band: Foundation (Physics Diagnosis -> Modular Waypoint -> DAgger -> V2 Anchor)
    ax.add_patch(FancyBboxPatch((0.12, 2.48), 10.26, 1.76, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#fefce8", edgecolor="#fde047", linewidth=1.0))
    ax.text(0.28, 4.14, "Foundation Stages: Physics Diagnosis -> Track A Modular Waypoint -> 5-Round DAgger -> V2 Native-Camera Anchor",
            fontsize=7.8, fontweight="bold", color="#854d0e", va="top")

    box(0.28, 2.60, 2.22, 1.30, "Physics & Sensor Diagnosis", [
        "Unmodified q1_soccer.xml:",
        "Zero rolling friction (~-6e-6 m/s^2)",
        "-> Wait-to-stop infeasible (0/20)",
        "Fixed 25° cam: 0.75 m blind zone,",
        "0.12 s latency, 10% dropout",
    ], "#ffffff", "#facc15", "#854d0e")

    box(2.78, 2.60, 2.34, 1.30, "Track A Modular & Teacher", [
        "RUN -> RECEIVE -> ALIGN -> SHOOT",
        "LandingGate braking (4/5 stand)",
        "22D PPO rolling teacher (4.9-5.5 m/s)",
        "120 demos -> 5-round frontal DAgger",
        "107 repo tests + 88 SHA locks",
    ], "#ffffff", "#eab308", "#854d0e")

    box(5.40, 2.60, 2.25, 1.30, "V2 Vision-Fade GPU RL", [
        "1,024 envs, 700 upd (22.9M steps)",
        "Vision assist fade: 0.5 -> 0.0 (u150)",
        "550 pure native-25° updates",
        "Frontal anchor cures crab-walk",
        "Wall-clock: 16.4 min (1 GPU)",
    ], "#ffffff", "#d97706", "#92400e")

    box(7.92, 2.60, 2.30, 1.30, "Locked V2 Anchor (u700)", [
        "Formal 40: 20/40 (50.0%) ZG",
        "Legal goals: 40/40 | Falls: 0/40",
        "Heading: 4.47° | Spd: 1.24 m/s",
        "Post-goal speed: 0.212 m/s (0% stop)",
        "Frozen warm-start & gait anchor",
    ], "#fef3c7", "#d97706", "#92400e")

    arrow(2.50, 3.25, 2.78, 3.25, "#ca8a04")
    arrow(5.12, 3.25, 5.40, 3.25, "#ca8a04")
    arrow(7.65, 3.25, 7.92, 3.25, "#b45309")

    # Bottom band: V3 Power-Stop Pure Native 25° Camera Policy
    ax.add_patch(FancyBboxPatch((0.12, 0.08), 10.26, 1.90, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=1.0))
    ax.text(0.28, 1.90, "Final V3 Power-Stop (Deployed Single-Network Student): 100% Native 25° Camera Throughout (vision_assistance = 0.0)",
            fontsize=7.8, fontweight="bold", color="#065f46", va="top")

    box(0.28, 0.20, 2.18, 1.48, "Native 25° Camera Input", [
        "Official 50x79 buffer (1.00 s)",
        "Multi-scale pool: 8x1 + 6x3 + 2x12",
        "  -> 16 x 79 = 1,264D input",
        "0.75 m blind zone, 0.12 s lag,",
        "10% frame dropout preserved",
        "ZERO privileged input at eval",
    ], "#ffffff", "#34d399", "#047857")

    box(2.74, 0.20, 2.38, 1.48, "RouteStudent (401K Params)", [
        "Linear(1264 -> 256) + LN + SiLU",
        "Linear(256 -> 192 -> 128 -> 22D)",
        "1.61 MB float32 (<0.3 ms CPU)",
        "Asymmetric Critic: 91 + 5D",
        "  (release, t_post, v_xy, |wz|, stop)",
        "Single network, zero state machine",
    ], "#ffffff", "#10b981", "#065f46")

    box(5.40, 0.20, 2.28, 1.48, "V3 Power-Stop GPU RL", [
        "1,024 envs, 600 upd (19.7M, 17.6m)",
        "Phase anchor: 1.0 -> 0.10 -> 0.0",
        "Aim-weighted shot + rollout pen.",
        "Smoothstep landing -> brake ramp",
        "5-criteria stop dwell (20 frames)",
        "Strict dev-only winner: R1 u600",
    ], "#ffffff", "#059669", "#064e3b")

    v2_f = RESULTS["receive_v2"]["formal"] if (RESULTS and "receive_v2" in RESULTS) else None
    v3_f = RESULTS["receive_v3"]["formal"] if (RESULTS and "receive_v3" in RESULTS) else None
    v3_o = RESULTS["receive_v3"]["original"] if (RESULTS and "receive_v3" in RESULTS) else None
    v3_h = RESULTS["receive_v3"]["held"] if (RESULTS and "receive_v3" in RESULTS) else None
    v3_a = RESULTS["receive_v3"]["all"] if (RESULTS and "receive_v3" in RESULTS) else None
    v3_zg = v3_f["frontal_zone_goal"] if v3_f else 29
    v3_pct = v3_f["pct"] if v3_f else 72.5
    v3_og = v3_o["frontal_zone_goal"] if v3_o else 14
    v3_hg = v3_h["frontal_zone_goal"] if v3_h else 15
    v3_ag = v3_a["frontal_zone_goal"] if v3_a else 46
    v3_lg = v3_f["legal_goal"] if v3_f else 40
    v3_fl = (v3_f["fell"] + v3_f["extended_fell"]) if v3_f else 0
    v3_hd = v3_f["median_first_zone_heading_deg"] if v3_f else 2.29
    v3_sc = v3_f["median_scoring_speed_m_s"] if v3_f else 1.52
    v3_pk = v3_f["peak_x5_speed_m_s"] if v3_f else 2.24
    v3_st = v3_f["stopped_goals"] if v3_f else 18
    v3_sr = v3_f["stopped_rate_pct"] if v3_f else 62.1
    v3_tm = v3_f["median_stop_time_s"] if v3_f else 1.67
    v3_ev = v3_f["median_mode_b_final_speed_m_s"] if v3_f else 0.009
    v2_ev = v2_f["median_mode_b_final_speed_m_s"] if v2_f else 0.212
    ratio = (v2_ev / v3_ev) if (v3_ev and v3_ev > 0) else 23.5

    box(7.96, 0.20, 2.26, 1.48, "Formal 40 (Mode A & B)", [
        f"Frontal Zone Goals: {v3_zg}/40 ({v3_pct:.1f}%)",
        f"  ({v3_og}/20 Orig + {v3_hg}/20 Held; {v3_ag}/60 All)",
        f"Legal Goals: {v3_lg}/40 | Falls: {v3_fl}/40 A&B",
        f"Heading: {v3_hd:.2f}° | Shot: {v3_sc:.2f} ({v3_pk:.2f} pk)",
        f"Mode B Stop: {v3_st}/{v3_zg} ({v3_sr:.1f}%) in {v3_tm:.2f}s",
        f"End Speed: {v3_ev:.3f} m/s ({ratio:.1f}x calmer)",
    ], "#d1fae5", "#047857", "#064e3b")

    arrow(2.46, 0.94, 2.74, 0.94, "#059669")
    arrow(5.12, 0.94, 5.40, 0.94, "#059669")
    arrow(7.68, 0.94, 7.96, 0.94, "#047857")

    # Corridor arrow from Locked V2 Anchor to V3 Power-Stop RL
    ax.plot([9.07, 9.07, 6.54, 6.54], [2.48, 2.23, 2.23, 2.02], color="#1d4ed8", lw=1.35, ls="--")
    arrow(6.54, 2.08, 6.54, 1.98, "#1d4ed8", ls="-")
    ax.text(7.80, 2.23, "Warm-Start & Phase-Conditional Anchor (V2 SHA 8e01735f...)",
            ha="center", va="center", fontsize=6.2, color="#1e3a8a", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#eff6ff", edgecolor="#60a5fa", linewidth=0.8))

    plt.tight_layout(pad=0.15)
    _save(fig, "tzs_fig1_architecture")
    plt.close(fig)


# ======================== FIGURE 2: V3 TRAINING & DEV SELECTION ========================
def make_fig2():
    v3_dir = REPO / "experiments/dribble_target_zone_shoot_gpu_rl/results/v3_power_stop"
    r1 = [json.loads(l) for l in (v3_dir / "round1_training.jsonl").read_text().splitlines() if l.strip()]
    r2 = [json.loads(l) for l in (v3_dir / "round2_training.jsonl").read_text().splitlines() if l.strip()]
    sel = json.loads((v3_dir / "selection.json").read_text())

    # Skip update 1/601 (0 completed episodes at first logging tick)
    r1_plot = [r for r in r1 if r["completed"] > 0]
    r2_plot = [r for r in r2 if r["completed"] > 0]
    s1 = np.array([r["transitions"] / 1e6 for r in r1_plot])
    s2 = np.array([r["transitions"] / 1e6 for r in r2_plot])
    zg1 = np.array([100.0 * r["zone_goal_rate"] for r in r1_plot])
    zg2 = np.array([100.0 * r["zone_goal_rate"] for r in r2_plot])
    fl1 = np.array([100.0 * r["falls"] / max(1, r["completed"]) for r in r1_plot])
    fl2 = np.array([100.0 * r["falls"] / max(1, r["completed"]) for r in r2_plot])
    an1 = np.array([r["anchor_loss"] * 1e3 for r in r1_plot])
    an2 = np.array([r["anchor_loss"] * 1e3 for r in r2_plot])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.30))

    ax1.plot(s1, zg1, color="#059669", lw=2.0, label="R1 Train Zone-Goal Rate (%)")
    ax1.plot(s2, zg2, color="#0284c7", lw=1.8, ls="-.", label="R2 High-Power Cont. (%)")
    ax1.plot(np.concatenate([s1, s2]), np.concatenate([fl1, fl2]), color="#dc2626", lw=1.3, ls="--", label="Train Fall Rate (%)")
    ax1.axvline(19.66, color="#475569", ls=":", lw=1.1)
    ax1.axvspan(19.66, 30.2, color="#f1f5f9", alpha=0.65)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(np.concatenate([s1, s2]), np.concatenate([an1, an2]), color="#ea580c", lw=1.35, ls=":", label="Anchor Loss (×10⁻³, right)")
    ax1.set_xlim(0, 30.2)
    ax1.set_ylim(-2, 64)
    ax1_r.set_ylim(0, 6.5)
    ax1.set_xlabel("Pure Native-25° GPU Transitions (Millions)")
    ax1.set_ylabel("Training Batch Rate (%)")
    ax1_r.set_ylabel("Phase-Conditional Anchor (×10⁻³)", color="#c2410c")
    ax1.set_title("(a) V3 Power-Stop GPU RL (0% Vision Assist Throughout)")
    ax1.grid(alpha=0.25, ls="--")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=5.7)
    ax1.text(14.0, 46.0, "Round 1 (u1–600)\n17.6 min", ha="center", fontsize=6.0, color="#065f46", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#a7f3d0", lw=0.7, alpha=0.9))
    ax1.text(25.0, 21.0, "Round 2 (u601–900)\n7.9 min", ha="center", fontsize=6.0, color="#0369a1", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#bae6fd", lw=0.7, alpha=0.9))

    # Panel B: Disjoint Dev-Only Selection (n=20, seeds 1892000-1892019)
    steps = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    ms = [sel["v2"]] + [c["metrics"] for c in sel["choices"]]
    dev_zg = [100.0 * m["zone_goals"] / 20.0 for m in ms]
    dev_stop = [100.0 * (m["stopped_rate"] or 0.0) for m in ms]
    dev_end_v = [m["final_planar_speed_m_s"] for m in ms]

    ax2.plot(steps, dev_zg, color="#1d4ed8", marker="o", lw=1.9, markersize=4.5, label="Dev Frontal Zone Goals (%, /20)")
    ax2.plot(steps, dev_stop, color="#059669", marker="s", lw=1.9, markersize=4.5, label="Dev Mode-B Full Stop Rate (%)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(steps, dev_end_v, color="#dc2626", marker="^", lw=1.4, ls="--", markersize=4.0, label="Post-Goal Speed (m/s, right)")
    ax2.axvline(600, color="#059669", ls="--", lw=1.2, alpha=0.85)
    ax2.scatter([600], [dev_zg[6]], color="#059669", s=68, zorder=6, edgecolor="#0f172a", lw=0.9)
    ax2.annotate("Winner: R1 u600\n17/20 ZG · 64.7% Stop\n0.007 m/s · 0 Falls",
                 xy=(600, 85), xytext=(235, 76),
                 arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.0),
                 fontsize=5.8, color="#065f46", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ecfdf5", edgecolor="#34d399", lw=0.8))
    ax2.set_xticks(steps)
    ax2.set_xticklabels(["V2", "100", "200", "300", "400", "500", "600*", "700", "800", "900"], fontsize=6.4)
    ax2.set_ylim(-5, 118)
    ax2_r.set_ylim(-0.02, 0.48)
    ax2.set_xlabel("V3 Update Checkpoint (*Locked Before Formal 40)")
    ax2.set_ylabel("Dev Rate (%)")
    ax2_r.set_ylabel("Mode B Final Speed (m/s)", color="#b91c1c")
    ax2.set_title("(b) Disjoint Dev Selection (n=20, Seeds 1892000–1892019)")
    ax2.grid(alpha=0.25, ls="--")
    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_r.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.4)

    plt.tight_layout(pad=0.9)
    _save(fig, "tzs_fig2_training_curves")
    plt.close(fig)


# ======================== FIGURE 3: ABLATIONS & V2 -> V3 UPGRADE ========================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.40))

    # Panel A: Paired 40-seed ablations across sensor / memory / anchor / V3 Power-Stop
    methods = [
        "25° Cam\nDAgger",
        "25° Cam\nGRU+Aux",
        "Wide 48°\nDAgger",
        "Global GT\nDAgger R5",
        "Unanch.\nGPU RL*",
        "Anchored\nRL V1",
        "V2\nAnchor",
        "V3 Power-\nStop",
    ]
    # Historical ablations (0-13) + live measured V2 & V3 from summary.json when provided
    r2 = RESULTS["receive_v2"] if (RESULTS and "receive_v2" in RESULTS) else None
    r3 = RESULTS["receive_v3"] if (RESULTS and "receive_v3" in RESULTS) else None
    v2_zg_f = r2["formal"]["frontal_zone_goal"] if r2 else 20
    v3_zg_f = r3["formal"]["frontal_zone_goal"] if r3 else 29
    v2_fl_f = r2["formal"]["fell"] if r2 else 0
    v3_fl_f = r3["formal"]["fell"] if r3 else 0
    zg = [2, 0, 5, 14, 15, 2, v2_zg_f, v3_zg_f]
    fl = [26, 32, 21, 14, 1, 1, v2_fl_f, v3_fl_f]
    n = 40
    x = np.arange(len(methods))
    w = 0.37

    zg_p, zg_lo, zg_hi = zip(*(wilson_ci(k, n) for k in zg))
    fl_p = [100 * k / n for k in fl]
    bar_cols = ["#64748b", "#64748b", "#0284c7", "#0284c7", "#f59e0b", "#60a5fa", "#2563eb", "#059669"]

    b1 = ax1.bar(x - w / 2, zg_p, width=w, color=bar_cols, edgecolor="#0f172a", lw=0.5, label="Frontal Zone Goals (%) ± 95% CI")
    ax1.errorbar(x - w / 2, zg_p, yerr=[zg_lo, zg_hi], fmt="none", ecolor="#0f172a", elinewidth=0.9, capsize=2.0)
    b2 = ax1.bar(x + w / 2, fl_p, width=w, color="#ef4444", alpha=0.82, edgecolor="#7f1d1d", lw=0.5, label="Fall Rate (%)")

    for b, k, p, e_hi in zip(b1, zg, zg_p, zg_hi):
        ax1.text(b.get_x() + b.get_width() / 2, min(97, p + e_hi + 1.8),
                 f"{k}/40", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#0f172a")
    for b, k in zip(b2, fl):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4,
                 f"{k}", ha="center", va="bottom", fontsize=5.4, color="#991b1b")

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=5.7)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Formal 40-Seed Rate (%)")
    ax1.set_title("(a) Sensor, Memory & RL Progression (Formal n=40)")
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.8)
    ax1.text(0.02, 0.80, "*Unanchored RL uses sideways crab-walk",
             transform=ax1.transAxes, fontsize=5.4, color="#64748b", style="italic")

    # Panel B: V2 Anchor vs. V3 Power-Stop Head-to-Head Across Key Rates (Wilson 95% CI)
    cats = [
        "Legal Goal\n(Form. 40)",
        "Zero Fall\nA&B (60)",
        "Zone Goal\nOrig (20)",
        "Zone Goal\nHeld (20)",
        "Zone Goal\nForm. (40)",
        "Zone Goal\nAll (60)",
        "Mode-B Stop\nForm. ZG",
    ]
    if r2 and r3:
        v2_k = [
            r2["formal"]["legal_goal"],
            60 - (r2["all"]["fell"] + r2["all"]["extended_fell"]),
            r2["original"]["frontal_zone_goal"],
            r2["held"]["frontal_zone_goal"],
            r2["formal"]["frontal_zone_goal"],
            r2["all"]["frontal_zone_goal"],
            r2["formal"]["stopped_goals"],
        ]
        v2_n = [40, 60, 20, 20, 40, 60, max(1, r2["formal"]["frontal_zone_goal"])]
        v3_k = [
            r3["formal"]["legal_goal"],
            60 - (r3["all"]["fell"] + r3["all"]["extended_fell"]),
            r3["original"]["frontal_zone_goal"],
            r3["held"]["frontal_zone_goal"],
            r3["formal"]["frontal_zone_goal"],
            r3["all"]["frontal_zone_goal"],
            r3["formal"]["stopped_goals"],
        ]
        v3_n = [40, 60, 20, 20, 40, 60, max(1, r3["formal"]["frontal_zone_goal"])]
        banner = (
            f"Heading {r2['formal']['median_first_zone_heading_deg']:.2f}° → {r3['formal']['median_first_zone_heading_deg']:.2f}°  |  "
            f"Shot {r2['formal']['median_scoring_speed_m_s']:.2f} → {r3['formal']['median_scoring_speed_m_s']:.2f} m/s  |  "
            f"End Spd {r2['formal']['median_mode_b_final_speed_m_s']:.3f} → {r3['formal']['median_mode_b_final_speed_m_s']:.3f} m/s"
        )
    else:
        v2_k = [40, 60, 8, 12, 20, 33, 0]
        v2_n = [40, 60, 20, 20, 40, 60, 20]
        v3_k = [40, 60, 14, 15, 29, 46, 18]
        v3_n = [40, 60, 20, 20, 40, 60, 29]
        banner = "Heading 4.47° → 2.29°  |  Shot 1.24 → 1.52 m/s  |  End Spd 0.212 → 0.009 m/s"

    v2_p, v2_lo, v2_hi = zip(*(wilson_ci(k, nn) for k, nn in zip(v2_k, v2_n)))
    v3_p, v3_lo, v3_hi = zip(*(wilson_ci(k, nn) for k, nn in zip(v3_k, v3_n)))

    xs = np.arange(len(cats))
    w2 = 0.36
    r_v2 = ax2.bar(xs - w2 / 2, v2_p, width=w2, color="#93c5fd", edgecolor="#1e3a8a", lw=0.55, label="V2 Anchor (25° Cam)")
    ax2.errorbar(xs - w2 / 2, v2_p, yerr=[v2_lo, v2_hi], fmt="none", ecolor="#1e3a8a", elinewidth=0.85, capsize=2.0)
    r_v3 = ax2.bar(xs + w2 / 2, v3_p, width=w2, color="#059669", edgecolor="#064e3b", lw=0.55, label="V3 Power-Stop (25° Cam)")
    ax2.errorbar(xs + w2 / 2, v3_p, yerr=[v3_lo, v3_hi], fmt="none", ecolor="#064e3b", elinewidth=0.9, capsize=2.0)

    for b, p, e_hi in zip(r_v3, v3_p, v3_hi):
        lbl = f"{p:.0f}%" if abs(p - round(p)) < 0.05 else f"{p:.1f}%"
        ax2.text(b.get_x() + b.get_width() / 2, min(109, p + e_hi + 1.8), lbl,
                 ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#065f46")
    for b, p in zip(r_v2, v2_p):
        if p < 99:
            ax2.text(b.get_x() + b.get_width() / 2, max(2.5, p - 8.0), f"{p:.0f}%",
                     ha="center", va="bottom", fontsize=5.1, color="#1e3a8a", fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(cats, fontsize=5.7)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Rate (%) ± Wilson 95% CI")
    ax2.set_title("(b) V2 vs. V3 Power-Stop Across Disjoint Splits & Mode B Stop")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.8)
    ax2.text(0.50, 0.84, banner,
             transform=ax2.transAxes, ha="center", fontsize=5.4, color="#065f46", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#ecfdf5", edgecolor="#a7f3d0", lw=0.7))

    plt.tight_layout(pad=0.9)
    _save(fig, "tzs_fig3_ablations_uncertainty")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--docs-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.fig_dir is not None:
        OUT = args.fig_dir
        DOCS = args.docs_dir
    elif args.docs_dir is not None:
        DOCS = args.docs_dir
    if args.results is not None and args.results.is_file():
        RESULTS = json.loads(args.results.read_text(encoding="utf-8"))
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 Dribble-to-Target-Zone-and-Shoot figures cleanly!")
