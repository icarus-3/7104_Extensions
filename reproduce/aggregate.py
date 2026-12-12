"""Recount every endpoint from complete episode records. Never copy reference scores into a run."""
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

REFERENCE = Path(__file__).resolve().parent / "reference"
REGISTERED = ("holdout_96", "historical_holdout_96", "multi_axis_holdout_96", "high_impulse_holdout_32")
STUDENT = {"regression": 7, **dict(zip(REGISTERED, (96, 96, 96, 32))),
           "unseen_generalized_128": 128, "extreme_stress_64": 64}
TEACHER = {"gen_shoot": 128, "official_shoot": 103}
ZONE = {"original": 1890000, "held": 1891000, "dev": 1892000}
DECISIONS = ("full_pass", "slalom_ok", "goal_scored", "stand_ok", "no_fall",
             "no_pole", "robot_outside_net", "chains_p12_ok")
ROUTE_FLAGS = ("controlled_entry", "in_zone_kick", "legal_goal", "geom_zone_goal",
               "frontal_zone_goal", "fell", "post_goal_stand_ok",
               "extended_fell", "post_release_fell", "stopped")
ZONE_MODELS = (
    ("receive_v3", "receive_v3.json", "bed32aafe4c04a5a7b91e436371a251a6fcd34a39a813ed75dbe97534780d7a8"),
    ("receive_v2", "receive_v2.json", "8e01735f0286e6602e6ddfdb4c2c9750d31818d48406c982516b9ed0e3294af1"),
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(truth, label):
    if not truth:
        raise ValueError(f"Inconsistent or missing data for {label}")


def wilson(k, n):
    if n == 0:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * max(0, mid - half), 1), round(100 * min(1, mid + half), 1)]


def counts(rows, flags):
    require(all(type(row[f]) is bool for row in rows for f in flags), "boolean labels")
    return {"n": len(rows), **{f: sum(row[f] for row in rows) for f in flags}}


def dsps(rows):
    data = counts(rows, DECISIONS)
    for r in rows:
        require(r["full_pass"] == (r["slalom_ok"] and r["goal_scored"] and r["stand_ok"] and r["robot_outside_net"]), "full_pass")
        require(not r["stand_ok"] or (r["no_fall"] and r["goal_scored"]), "post-goal hold")
    data["ci"] = wilson(data["full_pass"], data["n"])
    data["pct"] = round(100 * data["full_pass"] / data["n"], 1)
    for f in ("goal_time_s", "shot_speed_mps", "goal_y_m"):
        values = [r[f] for r in rows if r["goal_scored"] and r[f] is not None]
        data["mean_" + f] = round(mean(abs(v) for v in values), 3) if values else None
    return data


def route(rows):
    data = counts(rows, ROUTE_FLAGS)
    for r in rows:
        require(r["legal_goal"] == (r["first_event"] == "goal"), "goal event")
        kick = r["last_kick"]
        strict = (r["geom_zone_goal"] and r["post_goal_stand_ok"] and not r["fell"]
                  and kick is not None and kick["heading_err_rad"] < 0.45)
        require(strict == r["frontal_zone_goal"], "strict zone goal")
    goals = [r for r in rows if r["frontal_zone_goal"]]
    data["pct"] = round(100 * data["frontal_zone_goal"] / data["n"], 1)
    data["ci"] = wilson(data["frontal_zone_goal"], data["n"])
    data["stopped_goals"] = sum(r["stopped"] for r in goals)
    data["stopped_rate_pct"] = round(100 * data["stopped_goals"] / len(goals), 1) if goals else 0.0
    data["stopped_ci"] = wilson(data["stopped_goals"], len(goals)) if goals else [0.0, 0.0]
    for f in ("first_zone_heading_deg", "heading_err_deg", "first_x5_speed_m_s", "last_x5_speed_m_s"):
        vals = [r[f] for r in rows if r[f] is not None]
        data["median_" + f] = round(median(vals), 3) if vals else None
    score_vals = [r["scoring_kick_speed_m_s"] for r in goals if r.get("scoring_kick_speed_m_s") is not None]
    data["median_scoring_speed_m_s"] = round(median(score_vals), 4) if score_vals else None
    x5_vals = [r["last_x5_speed_m_s"] for r in rows if r.get("last_x5_speed_m_s") is not None]
    data["peak_x5_speed_m_s"] = round(max(x5_vals), 3) if x5_vals else None
    end_vals = [r["final_planar_speed_m_s"] for r in goals if r.get("final_planar_speed_m_s") is not None]
    data["median_mode_b_final_speed_m_s"] = round(median(end_vals), 4) if end_vals else None
    stop_vals = [r["stop_time_s"] for r in goals if r["stopped"] and r.get("stop_time_s") is not None]
    data["median_stop_time_s"] = round(median(stop_vals), 3) if stop_vals else None
    data["fall_seeds"] = [r["seed"] for r in rows if r["fell"] or r["extended_fell"]]
    return data


def read_run(folder):
    result, cases = {}, {}
    for model, suites in (("student", STUDENT), ("teacher", TEACHER)):
        rows = {k: [] for k in suites}
        for line in (folder / f"{model}.jsonl").read_text().splitlines():
            obj = json.loads(line)
            k, i, r = obj["suite"], obj["index"], obj["result"]
            require(k in rows and i == len(rows[k]), f"{model}/{k}/{i}")
            rows[k].append(r)
            cases[f"{model}/{k}/{i}"] = (obj["condition"], {f: r[f] for f in DECISIONS}, r)
        for k, n in suites.items():
            require(len(rows[k]) == n, k)
        if model == "student":
            rows["registered"] = sum((rows[k] for k in REGISTERED), [])
            rows["other224"] = rows["registered"][96:]
            rows["sample24"] = rows["holdout_96"][::4]
            rows["random24"] = rows["unseen_generalized_128"][:24]
        result[model] = {k: dsps(v) for k, v in rows.items()}
        emitted = load(folder / f"{model}.json")
        for k in suites:
            for f in ("n", "full_pass", "goal_scored", "stand_ok", "no_fall"):
                require(emitted[k][f] == result[model][k][f], f"{k}/{f}")
        if model == "student":
            result["renderer"] = emitted["renderer"]
            result["gl_version"] = emitted["gl_version"]
            require("llvmpipe" in emitted["renderer"].lower(), "software renderer")

    result["zone_protocols"] = {}
    result["zone_checkpoints"] = {}
    for tag, filename, expected_sha in ZONE_MODELS:
        obj = load(folder / filename)
        require(obj["protocol"] == "native-frontal-dual-mode-v3", f"{tag} reset protocol")
        require(obj["checkpoint_meta"]["sha256"] == expected_sha, f"{tag} checkpoint sha256")
        result["zone_protocols"][tag] = obj["protocol"]
        result["zone_checkpoints"][tag] = {
            "checkpoint": obj["checkpoint_meta"]["checkpoint"],
            "sha256": obj["checkpoint_meta"]["sha256"],
            "format": obj["checkpoint_meta"]["format"],
        }
        samples = {}
        for k, first in ZONE.items():
            batch = obj["splits"][k]
            samples[k] = batch["episodes"]
            require([r["seed"] for r in samples[k]] == list(range(first, first + 20)), f"{tag}/{k}")
            for r in samples[k]:
                cases[f"{tag}/{k}/{r['seed']}"] = (
                    (r["layout"], r["delay_frames"]),
                    {f: r[f] for f in ROUTE_FLAGS},
                    r,
                )
            recounted = route(samples[k])
            require(recounted["controlled_entry"] == batch["controlled_entries"], f"{tag}/{k}/entry")
            require(recounted["legal_goal"] == batch["legal_goals"], f"{tag}/{k}/legal_goal")
            require(recounted["frontal_zone_goal"] == batch["frontal_zone_goals"], f"{tag}/{k}/frontal_zone_goal")
            require(recounted["fell"] == batch["falls"], f"{tag}/{k}/falls")
            require(recounted["extended_fell"] == batch["extended_falls"], f"{tag}/{k}/extended_falls")
            require(recounted["stopped_goals"] == batch["stopped_goals"], f"{tag}/{k}/stopped_goals")
        samples["formal"] = samples["original"] + samples["held"]
        samples["all"] = samples["formal"] + samples["dev"]
        result[tag] = {k: route(v) for k, v in samples.items()}

    # Backward-compatible alias pointing to primary V3 Power-Stop results
    result["receive"] = result["receive_v3"]
    require(len(cases) == 870, f"total episodes ({len(cases)} != 870)")
    return result, cases


def compare(reference, current):
    require(reference.keys() == current.keys(), "case identifiers")
    changes, values = [], []
    for k, (condition, flags, record) in reference.items():
        c, f, r = current[k]
        require(condition == c, k + " input")
        if f != flags:
            changes.append({"case": k, "changed": {i: [flags[i], f[i]] for i in f if flags[i] != f[i]}})
        if record != r:
            values.append(k)
    return {
        "match": not changes,
        "cases": len(reference),
        "changed_decisions": changes,
        "different_records_including_continuous_values": values,
    }


def main(src, out):
    result, cases = read_run(src)
    baseline, ref = read_run(REFERENCE)
    comparison = compare(ref, cases)
    comparison["same_reported_metrics"] = all(
        result[k] == baseline[k] for k in ("student", "teacher", "receive_v3", "receive_v2")
    )
    comparison["match"] &= comparison["same_reported_metrics"]
    d, t = result["student"], result["teacher"]
    lines = [
        "Q1 Soccer | Ubuntu / WSL 2 | " + result["renderer"],
        result["gl_version"],
        "",
        "DSPS                         Full pass     Goal     Hold",
    ]
    for k, v in d.items():
        lines.append(f"  {k:26} {v['full_pass']:3}/{v['n']:<3}     {v['goal_scored']:3}      {v['stand_ok']:3}")
    for k, v in t.items():
        lines.append(f"  Teacher {k:18} {v['full_pass']:3}/{v['n']:<3}     {v['goal_scored']:3}      {v['stand_ok']:3}")
    for title, tag in (
        ("Target-Zone V3 Power-Stop (bed32aaf)", "receive_v3"),
        ("Target-Zone V2 Anchor     (8e01735f)", "receive_v2"),
    ):
        lines.extend([
            "",
            f"{title}  [protocol: {result['zone_protocols'][tag]}]",
            "  Split                  Entry   Legal  Strict  Falls(A/B)  Stop(B)  EndSpd",
        ])
        for k, v in result[tag].items():
            es = f"{v['median_mode_b_final_speed_m_s']:.4f}" if v["median_mode_b_final_speed_m_s"] is not None else "   —"
            lines.append(
                f"  {k:22} {v['controlled_entry']:2}/{v['n']:<2}   {v['legal_goal']:2}/{v['n']:<2}   "
                f"{v['frontal_zone_goal']:2}/{v['n']:<2}     {v['fell']}/{v['extended_fell']}       "
                f"{v['stopped_goals']:2}/{v['frontal_zone_goal']:<2}   {es}"
            )
    lines += [
        "",
        "Formal = original + held. All = formal + dev.",
        f"Changed episode decisions    {len(comparison['changed_decisions'])} / {len(ref)}",
        f"Records with any change      {len(comparison['different_records_including_continuous_values'])} / {len(ref)}",
    ]
    for name, data in (("summary", result), ("comparison", comparison)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
