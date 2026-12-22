"""Collect every runs/*/eval.json into tables. Writes results/summary.md and results/summary.json.

Run:  python analyze.py
Gap = PyBullet score minus simple-simulator score on the same layout.
"""
import glob, json, os, re
import numpy as np

METRICS = ["success", "coll", "crashed", "final_dist"]
LABEL = {"success": "success (share of drones at goal, not crashed)",
         "coll": "collisions per drone per minute", "crashed": "share of drones crashed",
         "final_dist": "final distance to goal (m)"}
CONDS = ["no_downwash", "capped_downwash", "library_downwash"]
MODES = {"plain": "plain training", "dr": "domain randomisation"}


def load():
    rows = []
    for f in sorted(glob.glob("runs/*/eval.json")):
        m = re.search(r"n(\d+)_(plain|dr)_s(\d+)", f)
        n_train, mode, seed = int(m.group(1)), m.group(2), int(m.group(3))
        for r in json.load(open(f))["results"]:
            for c, pb in r["pybullet"].items():
                rows.append(dict(n_train=n_train, mode=mode, seed=seed, n_test=r["n"], ep=r["episode"], cond=c,
                                 **{f"s_{k}": r["simple"][k] for k in METRICS},
                                 **{f"p_{k}": pb[k] for k in METRICS}))
    return rows


def seed_means(rows, k):
    """Per-seed episode means of (simple, pybullet, gap)."""
    by = {}
    for r in rows:
        by.setdefault(r["seed"], []).append((r[f"s_{k}"], r[f"p_{k}"], r[f"p_{k}"] - r[f"s_{k}"]))
    return {s: np.mean(v, axis=0) for s, v in sorted(by.items())}


def boot_ci(rows, k, B=2000, rng=None):
    """95% interval for the mean gap: resample seeds, then episodes within each seed."""
    rng = rng or np.random.default_rng(0)
    by = {}
    for r in rows:
        by.setdefault(r["seed"], []).append(r[f"p_{k}"] - r[f"s_{k}"])
    seeds = list(by)
    vals = [np.mean([np.mean(rng.choice(by[s], len(by[s]))) for s in rng.choice(seeds, len(seeds))])
            for _ in range(B)]
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def fmt(x, k):
    return f"{x:.2f}" if k == "coll" else f"{x:.3f}"


def main():
    rows = load()
    os.makedirs("results", exist_ok=True)
    sizes = sorted({r["n_train"] for r in rows})
    pols = {(r["n_train"], r["mode"], r["seed"]) for r in rows}
    eps = len({(r["n_train"], r["mode"], r["seed"], r["n_test"], r["ep"]) for r in rows})
    L = [f"# Gap versus swarm size\n\n{len(pols)} trained policies, {eps} scored layouts, each flown in the simple "
         f"simulator and in {len({r['cond'] for r in rows})} PyBullet conditions.\n",
         "Gap = PyBullet minus simple, same layout. Numbers are means over seeds; 'per seed' lists each seed's mean; "
         "the 95% interval resamples seeds and then layouts.\n"]
    S = {"matched": {}, "slopes": {}, "test_size": {}}
    for cond in CONDS:
        for mode in MODES:
            sub = [r for r in rows if r["cond"] == cond and r["mode"] == mode]
            if not sub:
                continue
            L.append(f"\n## {cond}, {MODES[mode]}: trained and tested at the same size\n")
            for k in METRICS:
                L.append(f"\n**{LABEL[k]}**\n\n| drones | simple | PyBullet | gap | gap per seed | 95% interval |\n|---|---|---|---|---|---|")
                per_seed_gap = {}
                for n in sizes:
                    rs = [r for r in sub if r["n_train"] == n and r["n_test"] == n]
                    if not rs:
                        continue
                    sm = seed_means(rs, k)
                    arr = np.array(list(sm.values()))
                    ci = boot_ci(rs, k)
                    for s, v in sm.items():
                        per_seed_gap.setdefault(s, []).append((n, v[2]))
                    S["matched"].setdefault(cond, {}).setdefault(mode, {}).setdefault(k, {})[n] = dict(
                        simple=float(arr[:, 0].mean()), pybullet=float(arr[:, 1].mean()), gap=float(arr[:, 2].mean()),
                        gap_per_seed=[float(x) for x in arr[:, 2]], ci95=ci)
                    L.append(f"| {n} | {fmt(arr[:,0].mean(),k)} | {fmt(arr[:,1].mean(),k)} | {fmt(arr[:,2].mean(),k)} | "
                             f"{', '.join(fmt(x,k) for x in arr[:,2])} | {fmt(ci[0],k)} to {fmt(ci[1],k)} |")
                slopes = [float(np.polyfit(*zip(*v), 1)[0]) for v in per_seed_gap.values() if len(v) >= 2]
                S["slopes"].setdefault(cond, {}).setdefault(mode, {})[k] = slopes
                L.append(f"\nGap change per extra drone, straight-line fit per seed: {', '.join(fmt(x,k) for x in slopes)}")
            L.append(f"\n## {cond}, {MODES[mode]}: every policy at every test size (mean over training sizes and seeds)\n")
            L.append("| test drones | success gap | collision gap | crashed (PyBullet) |\n|---|---|---|---|")
            for nt in sizes:
                rs = [r for r in sub if r["n_test"] == nt]
                if not rs:
                    continue
                g = {k: float(np.mean([r[f"p_{k}"] - r[f"s_{k}"] for r in rs])) for k in ("success", "coll")}
                cr = float(np.mean([r["p_crashed"] for r in rs]))
                S["test_size"].setdefault(cond, {}).setdefault(mode, {})[nt] = dict(success_gap=g["success"], coll_gap=g["coll"], crashed=cr)
                L.append(f"| {nt} | {g['success']:.3f} | {g['coll']:.2f} | {cr:.3f} |")
    open("results/summary.md", "w").write("\n".join(L) + "\n")
    json.dump(S, open("results/summary.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
