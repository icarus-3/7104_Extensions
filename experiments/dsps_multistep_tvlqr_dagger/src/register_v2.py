"""Register experiments/dsps_multistep_tvlqr_dagger dev bank and strictly disjoint robustness holdouts."""

import math
from pathlib import Path
import sys
import numpy as np

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
sys.path[:0] = [str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")]

from neon_io import DEV_TICKS as P1_DEV_TICKS, HOLDOUT_TICKS as P1_HOLDOUT_TICKS, TEST_LEVELS, classify_phase, quat_to_rpy_deg
from recovery_io import NOMINAL, pulse, read, sha256, support_context, write_json
from referee_v2 import POST_POLE3_LANE_REFEREE, POST_POLE3_REFEREE

# Brand-new unseen ticks for omnidirectional diagonal multi-axis holdout (4E + 4M, phase-stratified)
MULTI_AXIS_HOLDOUT_TICKS = {
    "early": (95, 114, 132, 145),   # L_single, R_to_L, double_support, L_to_R
    "mid":   (251, 270, 290, 306),  # R_to_L, double_support, L_single, mid_transition
}

# Expanded phase-stratified dev ticks (100% disjoint from all exclusions & all holdouts)
DEV_EXTRA_TICKS = {
    "early":      (96, 104, 122, 129, 140, 148),
    "transition": (175, 191, 206, 224),
    "mid":        (248, 263, 277, 287, 301, 315),
    "post_p2":    (340, 385, 418),
}
DEV_LATERAL_TICKS = {
    "early": (100, 108, 116, 122, 129, 140),
    "mid":   (256, 268, 276, 282, 296, 315),
}
DEV_HIGH_IMPULSE_TICKS = {
    "early": (100, 116, 125, 134),
    "mid":   (256, 268, 280, 296),
}


def rot2d(v_xy, deg):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    x, y = float(v_xy[0]), float(v_xy[1])
    return np.array([c * x - s * y, s * x + c * y], dtype=np.float64)


def make_rotated_case(cfg, tick_meta, stage, tick, sign_label, angle_deg, scale, subset):
    """Build a pelvis disturbance case matching exact recovery_io.pulse() schema with rotated direction."""
    ref_v = np.asarray(cfg["direction_reference_xy_m_s"], dtype=np.float64)
    v_delta = float(scale) * rot2d(ref_v, angle_deg)
    dur = float(cfg["pulse_duration_s"])
    mass = float(cfg["pelvis_subtree_mass_kg"])
    imp_xy = mass * v_delta
    imp_mNs = float(np.linalg.norm(imp_xy) * 1e3)
    force_xy = imp_xy / dur
    tm = tick_meta[str(tick)]
    cid = f"{stage}-{tick:03d}-pelvis-{sign_label}-{scale:g}x"
    return dict(
        case=cid,
        stage=stage,
        tick=int(tick),
        scale=float(scale),
        sign=sign_label,
        azimuth_deg=float(angle_deg),
        target="pelvis",
        velocity_delta=v_delta.tolist(),
        duration_s=dur,
        force_body="pelvis",
        target_mass_kg=round(mass, 6),
        impulse_xy_Ns=imp_xy.tolist(),
        impulse_mNs=round(imp_mNs, 2),
        force_xy_N=force_xy.tolist(),
        support_stratum=tm["phase"],
        nominal_rpy_deg=tm["root_rpy_deg"],
        subset=subset,
    )


def main():
    old_reg = read(OLD / "registration.json")
    p1_reg = read(P1 / "registration.json")

    prior_excl = set(old_reg["prior_onset_exclusion"])
    old_hold_set = {k for v in old_reg["holdout_ticks"].values() for k in v}
    p1_hold_set = {k for v in P1_HOLDOUT_TICKS.values() for k in v}
    ma_hold_set = {k for v in MULTI_AXIS_HOLDOUT_TICKS.values() for k in v}

    all_dev_set = (
        {k for v in P1_DEV_TICKS.values() for k in v}
        | {k for v in DEV_EXTRA_TICKS.values() for k in v}
        | {k for v in DEV_LATERAL_TICKS.values() for k in v}
        | {k for v in DEV_HIGH_IMPULSE_TICKS.values() for k in v}
    )

    # STRICT DISJOINTNESS ASSERTIONS
    assert ma_hold_set.isdisjoint(prior_excl), f"MA holdout overlaps prior_excl: {ma_hold_set & prior_excl}"
    assert ma_hold_set.isdisjoint(old_hold_set), f"MA holdout overlaps old_hold: {ma_hold_set & old_hold_set}"
    assert ma_hold_set.isdisjoint(p1_hold_set), f"MA holdout overlaps p1_hold: {ma_hold_set & p1_hold_set}"
    assert ma_hold_set.isdisjoint(all_dev_set), f"MA holdout overlaps dev: {ma_hold_set & all_dev_set}"
    assert p1_hold_set.isdisjoint(all_dev_set), f"P1 holdout overlaps dev: {p1_hold_set & all_dev_set}"
    assert old_hold_set.isdisjoint(all_dev_set), f"Old holdout overlaps dev: {old_hold_set & all_dev_set}"
    hist_dev_set = {k for v in old_reg["dev_ticks"].values() for k in v}
    non_hist_dev = all_dev_set - hist_dev_set
    assert non_hist_dev.isdisjoint(prior_excl), f"New dev overlaps prior_excl: {non_hist_dev & prior_excl}"

    with np.load(NOMINAL, allow_pickle=False) as z:
        nom_phys = z["physical"]
        nom_qpos = z["qpos"]

    all_ticks = sorted(all_dev_set | p1_hold_set | ma_hold_set | old_hold_set)
    tick_meta = {}
    for k in all_ticks:
        ctx = support_context(nom_phys, k)
        tick_meta[str(k)] = dict(
            tick=k,
            seconds=round(k * 0.02, 4),
            phase=classify_phase(ctx),
            support_context=ctx,
            root_xy_m=[round(float(nom_qpos[k, 0]), 4), round(float(nom_qpos[k, 1]), 4)],
            root_rpy_deg=quat_to_rpy_deg(nom_qpos[k, 3:7]),
            ball_xy_m=[round(float(nom_qpos[k, 29]), 4), round(float(nom_qpos[k, 30]), 4)],
        )

    dev_core = []
    for c in p1_reg["development"]:
        cc = dict(c)
        cc["azimuth_deg"] = 0.0 if c["sign"] == "A" else 180.0
        cc["subset"] = "core_128"
        dev_core.append(cc)

    dev_expand = []
    for stage, ticks in DEV_EXTRA_TICKS.items():
        for k in ticks:
            for sign, deg in (("A", 0.0), ("B", 180.0)):
                for sc in TEST_LEVELS:
                    dev_expand.append(make_rotated_case(p1_reg, tick_meta, stage, k, sign, deg, sc, f"extra_{stage}"))

    for stage, ticks in DEV_LATERAL_TICKS.items():
        for k in ticks:
            for sign, deg in (("L", 90.0), ("R", -90.0)):
                for sc in TEST_LEVELS:
                    dev_expand.append(make_rotated_case(p1_reg, tick_meta, stage, k, sign, deg, sc, f"lateral_{stage}"))

    for stage, ticks in DEV_HIGH_IMPULSE_TICKS.items():
        for k in ticks:
            for sign, deg in (("A", 0.0), ("B", 180.0)):
                for sc in (0.65, 0.75):
                    dev_expand.append(make_rotated_case(p1_reg, tick_meta, stage, k, sign, deg, sc, f"high_impulse_{stage}"))

    holdout_96 = [dict(c, azimuth_deg=0.0 if c["sign"] == "A" else 180.0) for c in p1_reg["holdout"]]
    hist_holdout_96 = [dict(c, azimuth_deg=0.0 if c["sign"] == "A" else 180.0) for c in p1_reg["historical_holdout"]]

    multi_axis_holdout_96 = []
    for stage, ticks in MULTI_AXIS_HOLDOUT_TICKS.items():
        for k in ticks:
            for sign, deg in (("D45", 45.0), ("D135", 135.0), ("D225", -135.0), ("D315", -45.0)):
                for sc in TEST_LEVELS:
                    multi_axis_holdout_96.append(
                        make_rotated_case(p1_reg, tick_meta, stage, k, sign, deg, sc, "multi_axis_holdout_96")
                    )

    high_impulse_holdout_32 = []
    for stage, ticks in P1_HOLDOUT_TICKS.items():
        for k in ticks:
            for sign, deg in (("A", 0.0), ("B", 180.0)):
                high_impulse_holdout_32.append(
                    make_rotated_case(p1_reg, tick_meta, stage, k, sign, deg, 0.75, "high_impulse_holdout_32")
                )

    # Verify pulse() works on every single case & impulse magnitude matches scale
    all_cases = dev_core + dev_expand + holdout_96 + hist_holdout_96 + multi_axis_holdout_96 + high_impulse_holdout_32
    ref_norm = float(np.linalg.norm(p1_reg["direction_reference_xy_m_s"]))
    for c in all_cases:
        p = pulse(c)
        assert abs(np.linalg.norm(p.velocity_delta) - c["scale"] * ref_norm) < 1e-10, f"Mismatch on {c['case']}"

    reg = dict(
        experiment="neon-multistep-02",
        referee=POST_POLE3_REFEREE,
        auxiliary_referees=[POST_POLE3_LANE_REFEREE, "joint-finish-v1"],
        pulse_duration_s=p1_reg["pulse_duration_s"],
        offset_forward_left_m=p1_reg["offset_forward_left_m"],
        pelvis_subtree_mass_kg=p1_reg["pelvis_subtree_mass_kg"],
        ball_mass_kg=p1_reg["ball_mass_kg"],
        direction_reference_xy_m_s=p1_reg["direction_reference_xy_m_s"],
        direction_unit_xy=p1_reg["direction_unit_xy"],
        pelvis_impulse_1x_mNs=p1_reg["pelvis_impulse_1x_mNs"],
        prior_onset_exclusion=p1_reg["prior_onset_exclusion"],
        dev_core_ticks=P1_DEV_TICKS,
        dev_extra_ticks=DEV_EXTRA_TICKS,
        dev_lateral_ticks=DEV_LATERAL_TICKS,
        dev_high_impulse_ticks=DEV_HIGH_IMPULSE_TICKS,
        holdout_ticks=P1_HOLDOUT_TICKS,
        multi_axis_holdout_ticks=MULTI_AXIS_HOLDOUT_TICKS,
        historical_holdout_ticks=old_reg["holdout_ticks"],
        tick_metadata=tick_meta,
        development_core=dev_core,
        development_expand=dev_expand,
        development_all=dev_core + dev_expand,
        holdout_96=holdout_96,
        historical_holdout_96=hist_holdout_96,
        multi_axis_holdout_96=multi_axis_holdout_96,
        high_impulse_holdout_32=high_impulse_holdout_32,
        late=p1_reg["late"],
        referee_v2_sha256=sha256(EXP / "src" / "referee_v2.py"),
    )

    out = EXP / "registration.json"
    write_json(out, reg)
    print(f"Verified pulse() & wrote {out} (sha256={sha256(out)})")
    print(f"  development_all: {len(reg['development_all'])} (core={len(dev_core)}, expand={len(dev_expand)})")
    print(f"  holdouts: same_axis={len(holdout_96)}, hist={len(hist_holdout_96)}, multi_axis_diag={len(multi_axis_holdout_96)}, hi_0.75x={len(high_impulse_holdout_32)}")


if __name__ == "__main__":
    main()
