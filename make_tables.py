"""LaTeX numbers and tables for the paper, straight from results/paper.json and results/part2.json.

Run after analyze_paper.py and analyze_part2.py:  python make_tables.py
Writes paper/numbers.tex (one macro per number quoted in the text) and paper/tables/*.tex.
No number in the paper's results is typed by hand.
"""
import json, os
import numpy as np

J = json.load(open("results/paper.json"))
P2 = json.load(open("results/part2.json")) if os.path.exists("results/part2.json") else None
os.makedirs("paper/tables", exist_ok=True)
ROM = {2: "II", 4: "IV", 6: "VI", 8: "VIII", 12: "XII", 16: "XVI"}
CN = {"no_downwash": "No", "capped_downwash": "Cap", "measured_downwash": "Mea", "library_downwash": "Lib"}
CONDS = list(CN)
macros = []


def M(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def p1(x):   # percentage points with sign, one decimal
    return f"{100*x:+.1f}".replace("-", "$-$").replace("+", "$+$") if abs(x) >= 0.0005 else "0.0"


def fx(v):   # plain number with sign handling and no "-0.00"
    t = f"{v:.2f}"
    return "0.00" if t in ("-0.00", "0.00") else t.replace("-", "$-$")


def pu(x):   # unsigned percentage, one decimal
    return f"{100*x:.1f}"


def ci(c):
    return f"[{p1(c['ci95'][0])}, {p1(c['ci95'][1])}]"


# size study cells
for mode in ["plain", "dr"]:
    for c in CONDS:
        for n, x in J["size_study"][mode][c].items():
            if not x:
                continue
            tag = f"{mode.capitalize()}{CN[c]}{ROM[int(n)]}"
            M(f"Gap{tag}", p1(x["mean"]))
            M(f"Gap{tag}Abs", f"{abs(100*x['mean']):.1f}")
            M(f"Seeds{tag}", len(x["seeds"]))
        for n, x in J["size_study"][mode + "_crashed"][c].items():
            if x:
                M(f"Crash{mode.capitalize()}{CN[c]}{ROM[int(n)]}", pu(x["mean"]))
        for rng, sl in J["size_study"][mode + "_slopes"][c].items():
            if sl:
                v = list(sl.values())
                r = "Low" if rng == "2-8" else "High"
                M(f"Slope{mode.capitalize()}{CN[c]}{r}", fx(100*np.mean(v)))
                M(f"Slope{mode.capitalize()}{CN[c]}{r}Abs", f"{abs(100*np.mean(v)):.2f}")
                M(f"Slope{mode.capitalize()}{CN[c]}{r}Range", f"{fx(100*min(v))} to {fx(100*max(v))}")

# summary numbers quoted in the abstract and text
for mode in ["plain", "dr"]:
    for c in CONDS:
        cells = [x for x in J["size_study"][mode][c].values() if x]
        M(f"MaxAbs{mode.capitalize()}{CN[c]}", f"{max(abs(100*x['mean']) for x in cells):.1f}")
        M(f"WorstLow{mode.capitalize()}{CN[c]}", f"{abs(100*min(x['ci95'][0] for x in cells)):.1f}")
lib = J["size_study"]["plain"]["library_downwash"]
M("LibRatioSlope", f"{np.mean(list(J['size_study']['plain_slopes']['library_downwash']['2-8'].values())) / min(-1e-9, np.mean(list(J['size_study']['plain_slopes']['measured_downwash']['2-16'].values()))):.0f}")
import glob
_t, _k = 0.0, 0
for f in glob.glob("runs*/*/log.jsonl"):
    L = open(f).read().strip().splitlines()
    if L:
        _t += json.loads(L[-1])["wall_s"]; _k += 1
M("NTrainings", _k); M("TrainCoreHours", f"{_t/3600:.0f}"); M("TrainMinutesEach", f"{_t/60/_k:.0f}")
n_pol = sum(len(v) for g in J["counts"].values() for v in g.values())
M("NPolicies", n_pol)

# downwash-trained ablation
for c in CONDS:
    for n, d in J["dwtrain"].get(c, {}).items():
        for k in ["plain", "dwtrain", "plain_gap", "dwtrain_gap"]:
            x = d.get(k)
            if x:
                nm = {"plain": "DwPlain", "dwtrain": "DwTrain", "plain_gap": "DwPlainGap", "dwtrain_gap": "DwTrainGap"}[k]
                M(f"{nm}{CN[c]}{ROM[int(n)]}", pu(x["mean"]) if "gap" not in k else p1(x["mean"]))
# fixed-spacing ablation
for c in CONDS:
    for n, d in J["fixed"].get(c, {}).items():
        for k in ["standard", "fixed"]:
            x = d.get(k)
            if x:
                M(f"{'Std' if k=='standard' else 'Fix'}{CN[c]}{ROM[int(n)]}", p1(x["mean"]))

# rise in the library gap from 4 to 16 drones, standard circle vs fixed spacing
_f = J["fixed"]["library_downwash"]
for lo, hi, nm in [(4, 16, "FourSixteen"), (4, 8, "FourEight")]:
    for key, t in [("standard", "Std"), ("fixed", "Fix")]:
        a, b = _f[str(lo)][key], _f[str(hi)][key]
        M(f"Rise{t}Lib{nm}", f"{100*(a['mean']-b['mean']):.0f}")

# Table 1: size study, plain
L = ["\\begin{table*}[t]\\centering\\small", "\\caption{Success gap (test minus training simulator, percentage points) at the training size, "
     "plain training. Brackets: 95\\% bootstrap interval over seeds, then layouts. Last row: mean slope of a per-seed straight-line fit, "
     "points per extra drone, 2 to 16 drones.}", "\\label{tab:size}", "\\begin{tabular}{rrllll}\\toprule",
     "drones & seeds & no downwash & capped & measured & library \\\\\\midrule"]
for n in [2, 4, 6, 8, 12, 16]:
    row = []
    ns = 0
    for c in CONDS:
        x = J["size_study"]["plain"][c].get(str(n))
        if x:
            row.append(f"{p1(x['mean'])} {ci(x)}"); ns = max(ns, len(x["seeds"]))
        else:
            row.append("n/a")
    L.append(f"{n} & {ns} & " + " & ".join(row) + " \\\\")
sl = []
for c in CONDS:
    v = J["size_study"]["plain_slopes"][c].get("2-16") or {}
    sl.append(f"{100*np.mean(list(v.values())):+.2f}".replace("-", "$-$").replace("+", "$+$") if v else "n/a")
L += ["\\midrule", "slope & & " + " & ".join(sl) + " \\\\", "\\bottomrule\\end{tabular}", "\\end{table*}"]
open("paper/tables/size.tex", "w").write("\n".join(L) + "\n")

# Table 2: ablations
L = ["\\begin{table}[t]\\centering\\small", "\\caption{Fixed start spacing, 5 seeds: success gap (points) with the circle fixed "
     "at 0.75\\,m (standard) and with the circle grown so neighbours start as far apart as at 8 drones (fixed spacing). Training "
     "with the measured downwash is compared in Table~\\ref{tab:train}.}", "\\label{tab:ablation}",
     "\\begin{tabular}{rlll}\\toprule", "drones & test & standard & fixed spacing \\\\\\midrule"]
for n in [4, 8, 12, 16]:
    for c in ["capped_downwash", "measured_downwash", "library_downwash"]:
        d = J["fixed"].get(c, {}).get(str(n), {})
        if d.get("standard") and d.get("fixed"):
            L.append(f"{n} & {c.split('_')[0]} & {p1(d['standard']['mean'])} & {p1(d['fixed']['mean'])} \\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open("paper/tables/ablation.tex", "w").write("\n".join(L) + "\n")

open("paper/numbers.tex", "w").write("% generated by make_tables.py\n" + "\n".join(macros) + "\n")
print(len(macros), "macros")


# ---------- appendix: smaller policies and other tasks (seeds 0 to 2) ----------
def _load(files, n=None):
    """Merge eval files of one policy -> {src: {metric: array over episodes}} at size n (all if None)."""
    rec = {}
    for f in files:
        if not os.path.exists(f):
            continue
        for r in json.load(open(f))["results"]:
            if n is not None and r["n"] != n:
                continue
            rec.setdefault(("simple", r["episode"]), r["simple"])
            for c, v in r["pybullet"].items():
                rec[(c, r["episode"])] = v
    eps = sorted({e for (_, e) in rec})
    out = {}
    for src in ["simple"] + CONDS:
        if eps and all((src, e) in rec for e in eps):
            out[src] = {k: np.array([rec[(src, e)][k] for e in eps], float) for k in rec[(src, eps[0])]}
    return out


def _mean(recs, src, k, gap=False):
    v = [r[src][k].mean() - (r["simple"][k].mean() if gap else 0) for r in recs if src in r]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


BYTES = {"full": 71436, "int8": 20120, "int4": 11352, "ternary": 6968, "ternary-aware": 6968}
L = ["\\begin{table}[H]\\centering\\small", "\\caption{Smaller actors on the swap task, seeds 0 to 2: success in the training simulator, and success gap (points) under the measured "
     "and the library downwash. int8, int4 and ternary round a trained full-precision actor; ternary-aware trains with ternary "
     "weights from the start. Stored actor size in kB.}", "\\label{tab:quant}", "\\begin{tabular}{lrrrrr}\\toprule",
     "actor & kB & drones & train (\\%) & measured & library \\\\\\midrule"]
qmac = {}
for q in ["full", "int8", "int4", "ternary", "ternary-aware"]:
    for n in [2, 8, 16]:
        if q == "ternary-aware":
            recs = [_load([f"runs_q/n{n}_ternary_s{s}/eval.json", f"runs_q/n{n}_ternary_s{s}/eval_measured.json"], n) for s in range(3)]
        elif q == "full":
            recs = [_load([f"runs/n{n}_plain_s{s}/eval.json", f"runs/n{n}_plain_s{s}/eval_measured.json"], n) for s in range(3)]
        else:
            recs = [_load([f"runs/n{n}_plain_s{s}/eval_{q}.json", f"runs/n{n}_plain_s{s}/eval_{q}_measured.json"], n) for s in range(3)]
        mm, km = _mean(recs, "measured_downwash", "success", True)
        ml, kl = _mean(recs, "library_downwash", "success", True)
        if km == 0 and kl == 0:
            continue
        s_tr0, _ = _mean(recs, "simple", "success")
        L.append(f"{q} & {BYTES[q]/1000:.1f} & {n} & {pu(s_tr0)} & {p1(mm) if km else 'n/a'} & {p1(ml) if kl else 'n/a'} \\\\")
        tag = {"full": "Full", "int8": "Ieight", "int4": "Ifour", "ternary": "Tern", "ternary-aware": "TernAware"}[q]
        if km:
            M(f"Q{tag}Mea{ROM[n]}", p1(mm))
        if kl:
            M(f"Q{tag}Lib{ROM[n]}", p1(ml))
        s_tr, _ = _mean(recs, "simple", "success")
        if s_tr is not None:
            M(f"Q{tag}Train{ROM[n]}", pu(s_tr))
L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open("paper/tables/quant.tex", "w").write("\n".join(L) + "\n")

L = ["\\begin{table}[H]\\centering\\small", "\\caption{Three more tasks, seeds 0 to 2, 20 layouts each: share (\\%) in the training simulator "
     "and in the test simulator under each downwash version. Formation and obstacles: success. Chase: share of flights in which the "
     "pursuer crashed (it caught the evader in nearly every flight).}", "\\label{tab:tasks}", "\\begin{tabular}{lrrrrrr}\\toprule",
     "task & drones & train & none & capped & meas. & library \\\\\\midrule"]
for task, ns, k in [("formation", [4, 8, 16], "success"), ("obstacles", [4, 8], "success"), ("chase", [2], "pursuer_crashed")]:
    for n in ns:
        recs = [_load([f"runs_tasks/{task}_n{n}_s{s}/eval.json", f"runs_tasks/{task}_n{n}_s{s}/eval_measured.json"]) for s in range(3)]
        vals = [_mean(recs, src, k)[0] for src in ["simple"] + CONDS]
        L.append(f"{task} & {n} & " + " & ".join(pu(v) if v is not None else "n/a" for v in vals) + " \\\\")
        for src, v in zip(["Train"] + [CN[c] for c in CONDS], vals):
            if v is not None:
                M(f"Task{task.capitalize()}{src}{ROM[n]}", pu(v))
        if task == "chase":
            c = [_mean(recs, src, "caught")[0] for src in ["simple"] + CONDS]
            for src, v in zip(["Train"] + [CN[cc] for cc in CONDS], c):
                if v is not None:
                    M(f"TaskChaseCaught{src}", pu(v))
L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open("paper/tables/tasks.tex", "w").write("\n".join(L) + "\n")

# ---------- review additions (20 Dec) ----------
HU = json.load(open("results/hover_under.json")) if os.path.exists("results/hover_under.json") else {}
if HU:
    M("HoverLibThirty", f"{HU['library_downwash']['30cm']['lower_z']:.2f}")
    M("HoverMeaThirty", f"{HU['measured_downwash']['30cm']['lower_z']:.2f}")
    M("HoverFitThirteen", f"{HU['fitted_downwash']['13cm']['lower_z']:.2f}")
CX = {"thrust_17_no": "TSeventeenNo", "thrust_20_no": "TTwentyNo", "thrust_26_no": "TTwentysixNo", "thrust_17_measured": "TSeventeenMea", "thrust_20_measured": "TTwentyMea", "thrust_26_measured": "TTwentysixMea", "no_downwash_af": "NoAf", "lowthrust_no_af": "LowNoAf", "lowthrust_measured_af": "LowMeaAf", "spreading_wake": "Spread", "fitted_downwash": "Fit", "dw_k020": "Ktwenty", "dw_k035": "Kthirtyfive", "dw_k060": "Ksixty", "dw_k100": "Khundred",
      "lowthrust_no": "LowNo", "lowthrust_measured": "LowMea", "lowthrust_library": "LowLib", **CN}
SW = J.get("sweep", {})
for c, byn in SW.items():
    for n, x in byn.items():
        if x:
            M(f"Sw{CX[c]}{ROM[int(n)]}", p1(x["mean"]))
    pw = J.get("piecewise", {}).get(c, {})
    for rng_, nm in [("2-8", "Low"), ("8-16", "High")]:
        if rng_ in pw:
            M(f"Pw{CX[c]}{nm}", fx(100 * pw[rng_]["mean"]))
            M(f"Pw{CX[c]}{nm}CI", f"{fx(100*pw[rng_]['ci95'][0])} to {fx(100*pw[rng_]['ci95'][1])}")
for c, byn in J.get("sweep_crashed", {}).items():
    for n, x in byn.items():
        if x:
            M(f"SwCrash{CX[c]}{ROM[int(n)]}", pu(x["mean"]))
G = J.get("groups", {})
for g in ["blocks", "fast", "dwrand", "dwtrain", "dr", "fixed"]:
    if g not in G:
        continue
    tg = g.capitalize()
    for c in G[g]:
        for n, x in G[g][c].items():
            if x:
                M(f"G{tg}{CX[c]}{ROM.get(int(n), 'XXXII')}", p1(x["mean"]))
                M(f"G{tg}{CX[c]}{ROM.get(int(n), 'XXXII')}Seeds", len(x["seeds"]))
        for n, x in G[g + "_abs"].get(c, {}).items():
            if x:
                M(f"G{tg}Abs{CX[c]}{ROM.get(int(n), 'XXXII')}", pu(x["mean"]))
    for n, x in G[g + "_train"].items():
        if x:
            M(f"G{tg}Train{ROM.get(int(n), 'XXXII')}", pu(x["mean"]))
ROM[32] = "XXXII"

# Table: every test condition (plain), gap at each size
NAMES = {"no_downwash": "none", "capped_downwash": "capped (1 weight)", "measured_downwash": "measured, $s=0.105$",
         "fitted_downwash": "fitted (measured, cap 0.35)", "dw_k020": "$s=0.2$", "dw_k035": "$s=0.35$", "dw_k060": "$s=0.6$",
         "dw_k100": "$s=1$ (library strength, $z_0=10$\\,cm)", "library_downwash": "library, as shipped",
         "lowthrust_no": "thrust 1.4, none", "lowthrust_measured": "thrust 1.4, measured", "lowthrust_library": "thrust 1.4, library",
         "thrust_17_no": "thrust 1.7, none", "thrust_20_no": "thrust 2.0, none", "thrust_26_no": "thrust 2.6, none",
         "thrust_17_measured": "thrust 1.7, measured", "thrust_20_measured": "thrust 2.0, measured",
         "thrust_26_measured": "thrust 2.6, measured", "no_downwash_af": "attitude first, none",
         "lowthrust_no_af": "attitude first, thrust 1.4, none", "lowthrust_measured_af": "attitude first, thrust 1.4, measured",
         "spreading_wake": "spreading wake"}
if SW:
    L = ["\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\caption{Success gap (points) at the training size for the other downwash and thrust versions (the four main versions are in Table~\\ref{tab:size}), plain training, 5 seeds. "
         "Last two columns: mean per-seed slope (points per extra drone) from 2 to 8 and from 8 to 16 drones, with 95\\% bootstrap intervals over seeds. "
         "Thrust: the drone's thrust-to-weight ratio (the model's own is 2.25). Attitude first: the motor rule that lowers "
         "all four motors together when one would exceed its maximum.}", "\\label{tab:all}",
         "\\begin{tabular}{lrrrrrrll}\\toprule", "test condition & 2 & 4 & 6 & 8 & 12 & 16 & slope 2--8 & slope 8--16 \\\\\\midrule"]
    # the four main versions are in Table 1, so they are left out here
    for c in ["fitted_downwash", "spreading_wake", "dw_k020", "dw_k035", "dw_k060", "dw_k100",
              "lowthrust_no", "thrust_17_no", "thrust_20_no", "thrust_26_no", "lowthrust_measured", "thrust_17_measured",
              "thrust_20_measured", "thrust_26_measured", "lowthrust_library",
              "no_downwash_af", "lowthrust_no_af", "lowthrust_measured_af"]:
        if c not in SW:
            continue
        cells = [p1(SW[c][str(n)]["mean"]) if SW[c].get(str(n)) else "n/a" for n in [2, 4, 6, 8, 12, 16]]
        pw = J.get("piecewise", {}).get(c, {})
        sl = [f"{fx(100*pw[r]['mean'])} [{fx(100*pw[r]['ci95'][0])}, {fx(100*pw[r]['ci95'][1])}]" if r in pw else "n/a" for r in ["2-8", "8-16"]]
        L.append(f"{NAMES[c]} & " + " & ".join(cells + sl) + " \\\\")
        if c in ("dw_k100", "lowthrust_library"):
            L.append("\\midrule")
    L += ["\\bottomrule\\end{tabular}", "\\end{table*}"]
    open("paper/tables/all.tex", "w").write("\n".join(L) + "\n")

# Table: other measures, plain, measured vs library
MS = J.get("measures", {})
if MS:
    L = ["\\begin{table}[t]\\centering\\small", "\\caption{Gaps in two more measures (test minus training simulator), plain training, 5 seeds: "
         "collisions per drone per minute and time to reach within 0.2\\,m of the goal (s; a crashed or late drone counts as the full episode).}",
         "\\label{tab:measures}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrr}\\toprule", "measure, test & 4 & 8 & 12 & 16 \\\\\\midrule"]
    for k, lab, sc in [("coll", "collisions", 1), ("t_goal", "time to goal", 1)]:
        for c in ["no_downwash", "measured_downwash", "library_downwash"]:
            row = []
            for n in [4, 8, 12, 16]:
                x = MS[k][c].get(str(n))
                row.append(f"{sc*x['mean']:+.2f}".replace("-", "$-$").replace("+", "$+$") if x else "n/a")
            L.append(f"{lab}, {NAMES[c].split(',')[0]} & " + " & ".join(row) + " \\\\")
        L.append("\\midrule" if k != "t_goal" else "")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open("paper/tables/measures.tex", "w").write("\n".join(l for l in L if l) + "\n")
    for k, nm in [("coll", "Coll"), ("final_dist", "Fdist"), ("t_goal", "Tgoal")]:
        for c in CONDS:
            for n, x in MS[k][c].items():
                if x:
                    M(f"Ms{nm}{CN[c]}{ROM[int(n)]}", f"{(100 if k=='final_dist' else 1)*x['mean']:.2f}")

# Table: crash causes
CC = J.get("crash_causes", {})
if CC:
    L = ["\\begin{table}[t]\\centering\\small", "\\caption{Crashes of the plain policies sorted by likely cause over the 2\\,s before each crash "
         "(5 seeds, 20 layouts each). Contact: another drone within 0.15\\,m. Downwash: no contact and a push of at least 0.25 drone weights; "
         "near-level when the strongest pusher was under 5\\,cm higher and over 15\\,cm away.}", "\\label{tab:crashes}",
         "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrr}\\toprule", "test, drones & crashes & contact & overhead & near-level & other \\\\\\midrule"]
    for c in CONDS + ["lowthrust_no", "lowthrust_measured"]:
        for n in ["8", "16"]:
            v = CC.get(c, {}).get(n)
            if v:
                tot = v["contact"] + v["overhead"] + v["near_level"] + v["other"]
                L.append(f"{NAMES[c].split(' (')[0].split(',')[0] if not c.startswith('low') else NAMES[c]}, {n} & {tot} & {v['contact']} & {v['overhead']} & {v['near_level']} & {v['other']} \\\\")
                for k in ["contact", "overhead", "near_level", "other"]:
                    M(f"Cc{CX[c]}{ROM[int(n)]}{k.replace('_','').capitalize()}", v[k])
                M(f"Cc{CX[c]}{ROM[int(n)]}Total", tot)
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open("paper/tables/crashes.tex", "w").write("\n".join(L) + "\n")

# Table: training variants (absolute test success)
if G:
    L = ["\\begin{table}[t]\\centering\\small", "\\caption{Test-simulator success (\\%) for four ways of training, 5 seeds each: plain, "
         "domain randomisation (DR), the measured downwash in training, and a random downwash strength in training (from the measured to the library's).}",
         "\\label{tab:train}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{rlrrrr}\\toprule", "drones & test & plain & DR & measured & random \\\\\\midrule"]
    for n in [2, 8, 12, 16]:
        for c in ["measured_downwash", "library_downwash"]:
            pl = J["size_study"]["plain"]  # gap only; absolute from sweep cells is not stored, so recompute below
            vals = []
            for g in ["plain", "dr", "dwtrain", "dwrand"]:
                if g == "plain":
                    x = J.get("plain_abs", {}).get(c, {}).get(str(n))
                else:
                    x = G.get(g + "_abs", {}).get(c, {}).get(str(n))
                vals.append(pu(x["mean"]) if x else "n/a")
            L.append(f"{n} & {c.split('_')[0]} & " + " & ".join(vals) + " \\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open("paper/tables/train.tex", "w").write("\n".join(L) + "\n")

open("paper/numbers.tex", "w").write("% generated by make_tables.py\n" + "\n".join(macros) + "\n")
print(len(macros), "macros (with appendix)")

# close the \resizebox opened in these three tables
for f in ["measures", "crashes", "train"]:
    p = f"paper/tables/{f}.tex"
    if os.path.exists(p):
        s = open(p).read()
        if "resizebox" in s and "\\end{tabular}}" not in s:
            open(p, "w").write(s.replace("\\end{tabular}", "\\end{tabular}}"))
