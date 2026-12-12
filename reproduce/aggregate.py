"""Recount each endpoint from complete episode records. Never copy reference scores into a run."""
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
ROUTE = ("controlled_entry", "in_zone_kick", "legal_goal", "geom_zone_goal",
         "frontal_zone_goal", "fell", "post_goal_stand_ok")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(truth, label):
    if not truth:
        raise ValueError(f"Inconsistent or missing data for {label}")


def wilson(k, n):
    z, p = 1.96, k / n
    mid = (p + z*z/(2*n)) / (1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)) / (1+z*z/n)
    return [round(100 * max(0, mid-half), 1), round(100 * min(1, mid+half), 1)]


def counts(rows, flags):
    require(all(type(row[f]) is bool for row in rows for f in flags), "boolean labels")
    return {"n": len(rows), **{f:sum(row[f] for row in rows) for f in flags}}


def dsps(rows):
    data = counts(rows, DECISIONS)
    for r in rows:
        require(r["full_pass"] == (r["slalom_ok"] and r["goal_scored"] and r["stand_ok"] and r["robot_outside_net"]), "full_pass")
        require(not r["stand_ok"] or (r["no_fall"] and r["goal_scored"]), "post-goal hold")
    data["ci"] = wilson(data["full_pass"], data["n"])
    data["pct"] = round(100*data["full_pass"]/data["n"], 2)
    for f in ("goal_time_s", "shot_speed_mps", "goal_y_m"):
        values = [r[f] for r in rows if r["goal_scored"] and r[f] is not None]
        data["mean_" + f] = round(mean(abs(v) for v in values), 3) if values else None
    return data


def route(rows):
    data = counts(rows, ROUTE)
    for r in rows:
        require(r["legal_goal"] == (r["first_event"] == "goal"), "goal event")
        kick = r["last_kick"]
        strict = (r["geom_zone_goal"] and r["post_goal_stand_ok"] and not r["fell"]
                  and kick is not None and kick["heading_err_rad"] < 0.45)
        require(strict == r["frontal_zone_goal"], "strict zone goal")
    data["ci"] = wilson(data["frontal_zone_goal"], data["n"])
    for f in ("heading_err_deg", "first_zone_heading_deg", "first_x5_speed_m_s", "last_x5_speed_m_s"):
        vals = [r[f] for r in rows if r[f] is not None]
        data["median_" + f] = round(median(vals), 3) if vals else None
    data["fall_seeds"] = [r["seed"] for r in rows if r["fell"]]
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
            cases[f"{model}/{k}/{i}"] = (obj["condition"], {f:r[f] for f in DECISIONS}, r)
        for k, n in suites.items():
            require(len(rows[k]) == n, k)
        if model == "student":
            rows["registered"] = sum((rows[k] for k in REGISTERED), [])
            rows["other224"] = rows["registered"][96:]
            rows["sample24"] = rows["holdout_96"][::4]
            rows["random24"] = rows["unseen_generalized_128"][:24]
        result[model] = {k:dsps(v) for k,v in rows.items()}
        emitted = load(folder / f"{model}.json")
        for k in suites:
            for f in ("n", "full_pass", "goal_scored", "stand_ok", "no_fall"):
                require(emitted[k][f] == result[model][k][f], f"{k}/{f}")
        if model == "student":
            result["renderer"] = emitted["renderer"]
            result["gl_version"] = emitted["gl_version"]
            require("llvmpipe" in emitted["renderer"].lower(), "software renderer")
    obj = load(folder / "receive.json")
    require(obj["protocol"] == "standalone-fixed-delay-v1", "reset protocol")
    samples = {}
    for k, first in ZONE.items():
        batch = obj["splits"][k]
        samples[k] = batch["episodes"]
        require([r["seed"] for r in samples[k]] == list(range(first, first+20)), k)
        for r in samples[k]:
            cases[f"receive/{k}/{r['seed']}"] = ((r["layout"], r["delay_frames"]), {f:r[f] for f in ROUTE}, r)
        recounted = route(samples[k])
        for f in ROUTE[:5]:
            key = "controlled_entries" if f == "controlled_entry" else f + "s"
            require(recounted[f] == batch[key], f)
        require(recounted["fell"] == batch["falls"], "falls")
    samples["formal"] = samples["original"] + samples["held"]
    samples["all"] = samples["formal"] + samples["dev"]
    result["receive"] = {k:route(v) for k,v in samples.items()}
    result["delay"] = sorted({r["delay_frames"] for r in samples["all"]})
    require(len(cases) == 810, "total")
    return result, cases


def compare(reference, current):
    require(reference.keys() == current.keys(), "case identifiers")
    changes, values = [], []
    for k, (condition, flags, record) in reference.items():
        c, f, r = current[k]
        require(condition == c, k + " input")
        if f != flags:
            changes.append({"case": k, "changed": {i:[flags[i], f[i]] for i in f if flags[i] != f[i]}})
        if record != r:
            values.append(k)
    return {"match": not changes, "cases": len(reference), "changed_decisions": changes,
            "different_records_including_continuous_values": values}


def main(src, out):
    result, cases = read_run(src)
    baseline, ref = read_run(REFERENCE)
    comparison = compare(ref, cases)
    comparison["same_reported_metrics"] = all(result[k] == baseline[k] for k in ("student", "teacher", "receive"))
    comparison["match"] &= comparison["same_reported_metrics"]
    d, t, r = (result[k] for k in ("student", "teacher", "receive"))
    lines = ["Q1 Soccer | Ubuntu / WSL 2 | " + result["renderer"], result["gl_version"], "",
             "DSPS                         Full pass     Goal     Hold"]
    for k,v in d.items():
        lines.append(f"  {k:26} {v['full_pass']:3}/{v['n']:<3}     {v['goal_scored']:3}      {v['stand_ok']:3}")
    for k,v in t.items():
        lines.append(f"  Teacher {k:18} {v['full_pass']:3}/{v['n']:<3}     {v['goal_scored']:3}      {v['stand_ok']:3}")
    lines.extend(["", "Target-Zone Shoot         Strict     Entry     Goal    Falls"])
    for k,v in r.items():
        lines.append(f"  {k:24}{v['frontal_zone_goal']:2}/{v['n']}        {v['controlled_entry']:2}       {v['legal_goal']:2}       {v['fell']:2}")
    lines += ["", "Formal = original + held. All = formal + dev.",
              f"Changed episode decisions    {len(comparison['changed_decisions'])} / {len(ref)}",
              f"Records with any change      {len(comparison['different_records_including_continuous_values'])} / {len(ref)}"]
    for name, data in (("summary", result), ("comparison", comparison)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
