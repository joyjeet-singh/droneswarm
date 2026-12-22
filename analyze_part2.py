"""Tables for part 2: bigger swarms are in analyze.py; this covers smaller policies and new tasks.

Writes results/part2.md and results/part2.json.
"""
import glob, json, os
import numpy as np

COND = ["no_downwash", "capped_downwash", "library_downwash"]
rng = np.random.default_rng(0)


def boot(per_seed_eps, B=2000):
    """95% interval of the mean: resample seeds, then episodes within each seed."""
    seeds = [np.asarray(x, float) for x in per_seed_eps if len(x)]
    if not seeds:
        return [float("nan")] * 2
    # bootstrap means of each seed's episodes, then resample which seeds are drawn
    per = np.stack([s[rng.integers(0, len(s), (B, len(s)))].mean(1) for s in seeds], 1)   # (B, S)
    pick = rng.integers(0, len(seeds), (B, len(seeds)))
    ms = np.take_along_axis(per, pick, 1).mean(1)
    return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def summarise(groups, metric):
    """groups: {seed: [episode dicts with 'simple' and 'pybullet']}. Returns a row dict."""
    row = {"simple": [], **{c: [] for c in COND}, **{"gap_" + c: [] for c in COND}}
    for seed, eps in sorted(groups.items()):
        s = np.array([e["simple"][metric] for e in eps], float)
        row["simple"].append(s.tolist())
        for c in COND:
            if c not in eps[0]["pybullet"]:
                continue
            b = np.array([e["pybullet"][c][metric] for e in eps], float)
            row[c].append(b.tolist()); row["gap_" + c].append((b - s).tolist())
    out = {}
    for k, v in row.items():
        if not v:
            continue
        out[k] = dict(mean=float(np.mean([np.mean(x) for x in v])),
                      per_seed=[float(np.mean(x)) for x in v], ci95=boot(v))
    return out


def fmt(d, k, pct=True):
    if k not in d:
        return "–"
    m = d[k]["mean"] * (100 if pct else 1)
    return f"{m:.1f}" if pct else f"{m:.3f}"


lines = ["# Part 2: smaller policies and new tasks", "",
         "Success in %. Gap = PyBullet minus training simulator, same layout. Means over 3 seeds; "
         "'per seed' lists each seed; 95% interval resamples seeds, then layouts.", ""]
J = {"quant": {}, "tasks": {}}

# ---- smaller policies (circle swap) ----
lines += ["## Smaller policies on the circle swap (each trained policy scored at its own size)", ""]
levels = [("full", "eval.json", "runs"), ("int8", "eval_int8.json", "runs"), ("int4", "eval_int4.json", "runs"),
          ("ternary", "eval_ternary.json", "runs"), ("ternary-aware", "eval.json", "runs_q")]
for mode in ["plain"]:   # shrunk versions were scored for the plain-trained policies only
    lines += [f"### {'plain' if mode == 'plain' else 'randomised'} training", "",
              "| actor weights | drones | training sim | PyBullet, no downwash | gap | PyBullet, library downwash | gap | gap per seed (library) |",
              "|---|---|---|---|---|---|---|---|"]
    for lvl, fname, root in levels:
        if root == "runs_q" and mode == "dr":
            continue
        pat = f"{root}/n*_{'ternary' if root == 'runs_q' else mode}_s*/{fname}"
        by_n = {}
        for f in glob.glob(pat):
            d = json.load(open(f)); run = os.path.basename(os.path.dirname(f))
            n = int(run.split("_")[0][1:]); seed = int(run.split("_s")[-1])
            eps = [r for r in d["results"] if r["n"] == n]
            if eps:
                by_n.setdefault(n, {})[seed] = eps
        for n in sorted(by_n):
            r = summarise(by_n[n], "success")
            J["quant"][f"{lvl}/{mode}/{n}"] = r
            ps = ", ".join(f"{100*x:.1f}" for x in r.get("gap_library_downwash", {}).get("per_seed", []))
            lines.append(f"| {lvl} | {n} | {fmt(r,'simple')} | {fmt(r,'no_downwash')} | {fmt(r,'gap_no_downwash')} | "
                         f"{fmt(r,'library_downwash')} | {fmt(r,'gap_library_downwash')} | {ps} |")
    lines.append("")

# ---- new tasks ----
TASK_METRICS = {"formation": [("success", True), ("hold_err", False), ("crashed", True)],
                "obstacles": [("success", True), ("hit", True), ("crashed", True)],
                "chase": [("success", True), ("caught", True), ("evader_crashed", True), ("pursuer_crashed", True)]}
lines += ["## New tasks", ""]
for task, mets in TASK_METRICS.items():
    by_n = {}
    for f in glob.glob(f"runs_tasks/{task}_n*_s*/eval.json"):
        d = json.load(open(f)); seed = int(f.split("_s")[-1].split("/")[0])
        by_n.setdefault(d["n"], {})[seed] = d["results"]
    if not by_n:
        continue
    for metric, pct in mets:
        lines += [f"### {task}: {metric}{' (%)' if pct else ' (m)'}", "",
                  "| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for n in sorted(by_n):
            r = summarise(by_n[n], metric)
            J["tasks"][f"{task}/{n}/{metric}"] = r
            sc = 100 if pct else 1
            gl = r.get("gap_library_downwash", {})
            ps = ", ".join(f"{sc*x:.{1 if pct else 3}f}" for x in gl.get("per_seed", []))
            ci = " to ".join(f"{sc*x:.{1 if pct else 3}f}" for x in gl.get("ci95", []))
            lines.append(f"| {n} | {fmt(r,'simple',pct)} | {fmt(r,'no_downwash',pct)} | {fmt(r,'capped_downwash',pct)} | "
                         f"{fmt(r,'library_downwash',pct)} | {fmt(r,'gap_no_downwash',pct)} | {fmt(r,'gap_library_downwash',pct)} | {ps} | {ci} |")
        lines.append("")
    if task == "chase":
        for f in sorted(glob.glob("runs_tasks/chase_n2_s*/eval.json")):
            d = json.load(open(f))
            for where in ["simple", "no_downwash", "library_downwash"]:
                ts = [(e["simple"] if where == "simple" else e["pybullet"][where])["time_to_catch"] for e in d["results"]]
                ts = [t for t in ts if t is not None]
                J["tasks"].setdefault("chase/time_to_catch", {}).setdefault(where, []).extend(ts)
        tt = J["tasks"].get("chase/time_to_catch", {})
        lines += ["Median time to catch (s), catches only: " +
                  ", ".join(f"{k} {np.median(v):.2f} ({len(v)} catches)" for k, v in tt.items() if v), ""]

os.makedirs("results", exist_ok=True)
open("results/part2.md", "w").write("\n".join(lines) + "\n")
json.dump(J, open("results/part2.json", "w"), indent=1)
print("\n".join(lines))
