"""Tables for the second review's runs (run_review3.sh). Writes results/review3.json and results/review3.md.

  nc       success gap with the stricter contact-free score (reach the goal and never come within 0.15 m), and the
           share of drones that touched another drone in the training simulator
  enc      close encounters per drone (centres within 0.3 m) in the training simulator, per layout and size, and the
           success gap divided by them (loss per encounter)
  lowfit   low-thrust policies trained in a training simulator refitted to the low-thrust drone
  cross    16-drone policies flown at smaller sizes
  replay   crashes replayed on a lone drone with the same commands
  cutoffs  crash causes under other cut-offs
"""
import glob, json as _json, os, re


class json:   # tolerant reader: skips files still being written by a running job
    dump = staticmethod(_json.dump); dumps = staticmethod(_json.dumps)

    @staticmethod
    def load(fh):
        try:
            return _json.load(fh)
        except ValueError:
            return {"results": [], "features": [], "n": 0, "condition": "", "crashed": 0, "crashed_alone": 0,
                    "survived_checked": 0, "survived_alone_crashed": 0, "skip": True}
import numpy as np

rng = np.random.default_rng(0)
SIZES = [2, 4, 6, 8, 12, 16]


def boot(per_seed, B=4000):
    seeds = [np.asarray(x, float) for x in per_seed]
    per = np.stack([s[rng.integers(0, len(s), (B, len(s)))].mean(1) for s in seeds], 1)
    pick = rng.integers(0, len(seeds), (B, len(seeds)))
    ms = np.take_along_axis(per, pick, 1).mean(1)
    return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def load(pattern, fname):
    """{(n, seed): [episode records]} for one group of runs."""
    out = {}
    for d in glob.glob(pattern):
        f = os.path.join(d, fname)
        if not os.path.exists(f):
            continue
        m = re.match(r"n(\d+)_.*_s(\d+)$", os.path.basename(d))
        for r in json.load(open(f))["results"]:
            out.setdefault((int(r["n"]), int(m.group(2))), []).append(r)
    return out


def cell(D, n, cond, key, what="gap"):
    arrs = []
    for (nn, s), recs in sorted(D.items()):
        if nn != n or not recs or cond not in recs[0]["pybullet"]:
            continue
        b = np.array([r["pybullet"][cond][key] for r in recs]); a = np.array([r["simple"][key] for r in recs])
        arrs.append({"gap": b - a, "pybullet": b, "simple": a}[what])
    if not arrs:
        return None
    ps = [float(x.mean()) for x in arrs]
    return dict(mean=float(np.mean(ps)), ci95=boot(arrs), seeds=len(arrs), per_seed=ps)


def table(D, conds, sizes, key="success", what="gap"):
    return {c: {str(n): cell(D, n, c, key, what) for n in sizes if cell(D, n, c, key, what)} for c in conds}


R = {}
PLAIN = load("runs/n*_plain_s?", "eval_v3.json")
BLOCKS = load("runs_blocks/n*_blocks_s?", "eval_v3.json")
FIXED = load("runs_fixed/n*_fixed_s?", "eval_v3.json")
LOWFIT = load("runs_lowfit/n*_lowfit_s?", "eval_v3.json")
CROSS = load("runs/n16_plain_s?", "eval_x.json")
PC = ["no_downwash", "capped_downwash", "measured_downwash", "fitted_downwash", "library_downwash", "lowthrust_no",
      "lowthrust_measured"]
LC = ["no_downwash", "measured_downwash", "library_downwash", "lowthrust_no"]
R["nc"] = dict(plain=table(PLAIN, PC, SIZES, "success_nc"), plain_success=table(PLAIN, PC, SIZES, "success"),
               blocks=table(BLOCKS, LC, [4, 8, 16, 32], "success_nc"), fixed=table(FIXED, LC, [4, 12, 16], "success_nc"),
               train_touched={g: {str(n): cell(D, n, LC[0], "touched", "simple") for n in sz if cell(D, n, LC[0], "touched", "simple")}
                              for g, D, sz in [("plain", PLAIN, SIZES), ("blocks", BLOCKS, [4, 8, 16, 32]),
                                               ("fixed", FIXED, [4, 12, 16])]},
               train_nc={g: {str(n): cell(D, n, LC[0], "success_nc", "simple") for n in sz if cell(D, n, LC[0], "success_nc", "simple")}
                         for g, D, sz in [("plain", PLAIN, SIZES), ("blocks", BLOCKS, [4, 8, 16, 32]), ("fixed", FIXED, [4, 12, 16])]})

# crowding: encounters per drone in the training simulator against the gap, every layout and size
pts = []
for g, D, sz in [("circle", PLAIN, SIZES), ("blocks", BLOCKS, [4, 8, 16, 32]), ("fixed", FIXED, [4, 12, 16])]:
    for n in sz:
        e = cell(D, n, LC[0], "near", "simple")
        if not e:
            continue
        row = dict(layout=g, n=n, near=e["mean"])
        for c in LC:
            gc = cell(D, n, c, "success")
            gn = cell(D, n, c, "success_nc")
            if gc:
                row[c] = gc["mean"]; row[c + "_nc"] = gn["mean"] if gn else None
        pts.append(row)
fits = {}
for c in LC:
    x = np.array([p["near"] for p in pts if c in p]); y = np.array([p[c] for p in pts if c in p])
    nn = np.array([p["n"] for p in pts if c in p])
    if len(x) > 2:
        k = float((x @ y) / (x @ x))                       # line through zero: loss per encounter
        r2 = float(1 - ((y - k * x) ** 2).sum() / ((y - y.mean()) ** 2).sum()) if y.std() > 0 else float("nan")
        kn = float((nn @ y) / (nn @ nn))
        r2n = float(1 - ((y - kn * nn) ** 2).sum() / ((y - y.mean()) ** 2).sum()) if y.std() > 0 else float("nan")
        fits[c] = dict(per_encounter=k, r2_encounters=r2, per_drone=kn, r2_drones=r2n, points=int(len(x)))
# rank correlation over every policy (layout x size x seed): encounters vs gap and drone count vs gap
def _ranks(x):
    o = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    for v in np.unique(x):                       # average ranks for ties
        m = x == v; o[m] = o[m].mean()
    return o


def spearman(x, y):
    rx, ry = _ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


pol = []   # one row per policy
for g, D, sz in [("circle", PLAIN, SIZES), ("blocks", BLOCKS, [4, 8, 16, 32]), ("fixed", FIXED, [4, 12, 16])]:
    for (n, s), recs in sorted(D.items()):
        if n not in sz or not recs:
            continue
        row = dict(layout=g, n=n, seed=s, near=float(np.mean([r["simple"]["near"] for r in recs])))
        for c in LC:
            if c in recs[0]["pybullet"]:
                row[c] = float(np.mean([r["pybullet"][c]["success"] - r["simple"]["success"] for r in recs]))
        pol.append(row)
rank = {}
for c in LC:
    P = [p for p in pol if c in p]
    x, nn, y = np.array([p["near"] for p in P]), np.array([p["n"] for p in P]), np.array([p[c] for p in P])
    # bootstrap: resample policies within each (layout, size) cell, so every cell keeps its seed count
    cells = {}
    for i, p in enumerate(P):
        cells.setdefault((p["layout"], p["n"]), []).append(i)
    be, bn = [], []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(v, len(v)) for v in cells.values()])
        be.append(spearman(-x[idx], y[idx])); bn.append(spearman(-nn[idx], y[idx]))
    # sign: more encounters should mean a more negative gap, so we correlate -encounters with the gap
    rank[c] = dict(enc=spearman(-x, y), enc_ci=[float(np.nanpercentile(be, 2.5)), float(np.nanpercentile(be, 97.5))],
                   drones=spearman(-nn, y), drones_ci=[float(np.nanpercentile(bn, 2.5)), float(np.nanpercentile(bn, 97.5))],
                   policies=len(P))
R["enc"] = dict(points=pts, fits=fits, rank=rank)
R["lowfit"] = dict(lowfit=table(LOWFIT, ["lowthrust_no", "lowthrust_measured", "lowthrust_library"], SIZES, "success"),
                   lowfit_nc=table(LOWFIT, ["lowthrust_no", "lowthrust_measured", "lowthrust_library"], SIZES, "success_nc"),
                   lowfit_crashed=table(LOWFIT, ["lowthrust_no", "lowthrust_measured", "lowthrust_library"], SIZES, "crashed", "pybullet"),
                   lowfit_train=table(LOWFIT, ["lowthrust_no"], SIZES, "success", "simple"),
                   plain_crashed=table(PLAIN, ["lowthrust_no", "lowthrust_measured"], SIZES, "crashed", "pybullet"))
R["cross"] = dict(gap=table(CROSS, LC, [2, 4, 6, 8, 12], "success"), own=table(PLAIN, LC, [2, 4, 6, 8, 12], "success"),
                  cross_16=table(PLAIN, LC, [16], "success"))

# replays
rep = {}
for f in glob.glob("runs*/n*_s?/replay_*.json"):
    d = json.load(open(f))
    if d.get("skip"):
        continue
    grp = "fast" if "runs_fast" in f else "plain"
    k = f"{grp}|{d['n']}|{d['condition']}"
    a = rep.setdefault(k, dict(crashed=0, crashed_alone=0, survived_checked=0, survived_alone_crashed=0, runs=0))
    for x in ["crashed", "crashed_alone", "survived_checked", "survived_alone_crashed"]:
        a[x] += d[x]
    a["runs"] += 1
R["replay"] = rep

# crash causes under other cut-offs
cut = {}
for f in glob.glob("runs/n*_plain_s?/crashes2_*.json"):
    d = json.load(open(f))
    if d.get("skip"):
        continue
    F = np.array(d.get("features") or np.zeros((0, 4)), float).reshape(-1, 4)
    for cd in [0.10, 0.15, 0.20]:
        for pw in [0.10, 0.25, 0.50]:
            for nz in [0.03, 0.05, 0.10]:
                key = f"{d['n']}|{d['condition']}|{cd}|{pw}|{nz}"
                a = cut.setdefault(key, dict(contact=0, overhead=0, near_level=0, other=0, total=0))
                for dmin, tot, bdz, bxy in F:
                    a["total"] += 1
                    if dmin < cd:
                        a["contact"] += 1
                    elif tot >= pw:
                        a["near_level" if (bdz < nz and bxy > 0.15) else "overhead"] += 1
                    else:
                        a["other"] += 1
R["cutoffs"] = cut
# crash causes and replays for the same crashes (crash_joint.py)
JT = {}
for f in glob.glob("runs/n*_plain_s?/joint_*.json"):
    d = json.load(open(f))
    if d.get("skip") or "crashes" not in d:
        continue
    k = f"{d['n']}|{d['condition']}"
    a = JT.setdefault(k, dict(crashes=0, alone=0, contact=0, contact_alone=0, push=0, push_alone=0, other=0,
                              other_alone=0, survivors=0, survivors_crashed=0, runs=0))
    for c in d["crashes"]:
        cat = "contact" if c["min_dist"] < 0.15 else ("push" if c["push_weights"] >= 0.25 else "other")
        a["crashes"] += 1; a["alone"] += c["alone"]; a[cat] += 1; a[cat + "_alone"] += c["alone"]
        if cat == "push":
            sub = "near" if (c["pusher_dz"] < 0.05 and c["pusher_dxy"] > 0.15) else "over"
            a[sub] = a.get(sub, 0) + 1; a[sub + "_alone"] = a.get(sub + "_alone", 0) + c["alone"]
    a["survivors"] += d["survivors"]; a["survivors_crashed"] += d["survivors_crashed_alone"]; a["runs"] += 1
R["joint"] = JT
json.dump(R, open("results/review3.json", "w"), indent=1)

# short readable summary
L = ["# Second review runs", ""]
def row(name, t, sizes):
    return f"| {name} | " + " | ".join(f"{100*t[str(n)]['mean']:+.1f}" if str(n) in t else "" for n in sizes) + " |"
L += ["## Contact-free success gap, plain", "| cond | " + " | ".join(map(str, SIZES)) + " |", "|---" * 7 + "|"]
L += [row(c, R["nc"]["plain"][c], SIZES) for c in PC]
L += ["", "training-simulator share of drones touching another: " + ", ".join(
    f"{n}: {100*v['mean']:.1f}%" for n, v in R["nc"]["train_touched"]["plain"].items())]
L += ["", "## Blocks, contact-free", "| cond | 4 | 8 | 16 | 32 |", "|---|---|---|---|---|"]
L += [row(c, R["nc"]["blocks"][c], [4, 8, 16, 32]) for c in LC]
L += ["", "## Encounter fits", json.dumps(fits, indent=1)]
L += ["", "## Low-thrust refit (success gap)", "| cond | " + " | ".join(map(str, SIZES)) + " |", "|---" * 7 + "|"]
L += [row(c, R["lowfit"]["lowfit"][c], SIZES) for c in R["lowfit"]["lowfit"]]
L += [row("plain " + c, R["nc"]["plain_success"][c], SIZES) for c in ["lowthrust_no", "lowthrust_measured"]]
L += ["", "## 16-drone policy at smaller sizes (gap) vs own-size policy", "| cond | 2 | 4 | 6 | 8 | 12 |", "|---|---|---|---|---|---|"]
for c in LC:
    L += [row("x16 " + c, R["cross"]["gap"][c], [2, 4, 6, 8, 12]), row("own " + c, R["cross"]["own"][c], [2, 4, 6, 8, 12])]
L += ["", "## Replays", json.dumps(rep, indent=1)]
open("results/review3.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[:60]))
