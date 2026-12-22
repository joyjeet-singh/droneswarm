"""Numbers and tables for the second review's runs: paper/numbers_r3.tex, paper/tables/nc.tex, paper/tables/cross.tex.
Reads results/review3.json (analyze_review3.py) and results/lone_limit.json (lone_limit.py)."""
import json
import numpy as np

R = json.load(open("results/review3.json")); LL = json.load(open("results/lone_limit.json"))
ROM = {2: "II", 4: "IV", 6: "VI", 8: "VIII", 12: "XII", 16: "XVI", 32: "XXXII"}
CX = {"no_downwash": "No", "capped_downwash": "Cap", "measured_downwash": "Mea", "fitted_downwash": "Fit",
      "library_downwash": "Lib", "lowthrust_no": "LowNo", "lowthrust_measured": "LowMea", "lowthrust_library": "LowLib"}
NAMES = {"no_downwash": "none", "capped_downwash": "capped (1 weight)", "measured_downwash": "measured",
         "fitted_downwash": "fitted", "library_downwash": "library, as shipped", "lowthrust_no": "low thrust, none",
         "lowthrust_measured": "low thrust, measured"}
mac = []
M = lambda k, v: mac.append(f"\\newcommand{{\\{k}}}{{{v}}}")
p1 = lambda x: (f"{100*x:+.1f}".replace("-", "$-$").replace("+", "$+$") if abs(x) >= 0.0005 else "0.0")
a1 = lambda x: f"{abs(100*x):.1f}"
pu = lambda x: f"{100*x:.1f}"

# contact-free scoring
for g, key in [("plain", "plain"), ("blocks", "blocks"), ("fixed", "fixed")]:
    for c, byn in R["nc"][key].items():
        for n, v in byn.items():
            M(f"RNc{g.capitalize()}{CX[c]}{ROM[int(n)]}", p1(v["mean"]))
for n, v in R["nc"]["train_touched"]["plain"].items():
    M(f"RTouch{ROM[int(n)]}", pu(v["mean"]))
for n, v in R["nc"]["train_nc"]["plain"].items():
    M(f"RTrainNc{ROM[int(n)]}", pu(v["mean"]))
mx = max(abs(v["mean"]) for v in R["nc"]["plain"]["measured_downwash"].values())
M("RNcMaxMea", a1(mx))

# encounters
P = R["enc"]["points"]
for p in P:
    M(f"REnc{p['layout'].capitalize()}{ROM[p['n']]}", f"{p['near']:.2f}")
bl = [p["near"] for p in P if p["layout"] == "blocks"]
M("REncBlocksMin", f"{min(bl):.2f}"); M("REncBlocksMax", f"{max(bl):.2f}")
M("RRankPolicies", next(iter(R["enc"].get("rank", {}).values()), {"policies": 0})["policies"])
for c, r in R["enc"].get("rank", {}).items():
    M(f"RRank{CX[c]}Enc", f"{r['enc']:.2f}"); M(f"RRank{CX[c]}EncCI", f"{r['enc_ci'][0]:.2f}, {r['enc_ci'][1]:.2f}")
    M(f"RRank{CX[c]}Drones", f"{r['drones']:.2f}"); M(f"RRank{CX[c]}DronesCI", f"{r['drones_ci'][0]:.2f}, {r['drones_ci'][1]:.2f}")
lib = [(p["near"], p["library_downwash"]) for p in P if "library_downwash" in p]
spread = max(abs(a[1] - b[1]) for a in lib for b in lib if abs(a[0] - b[0]) <= 0.02)
M("REncSpreadLib", f"{100*spread:.0f}")
for c, f in R["enc"]["fits"].items():
    M(f"RFitEnc{CX[c]}", f"{f['r2_encounters']:.2f}"); M(f"RFitDrones{CX[c]}", f"{max(f['r2_drones'], 0):.2f}")

# low-thrust refit
for c, byn in R["lowfit"]["lowfit"].items():
    for n, v in byn.items():
        M(f"RLf{CX[c]}{ROM[int(n)]}", p1(v["mean"]))
for c, byn in R["lowfit"]["lowfit_crashed"].items():
    for n, v in byn.items():
        M(f"RLfCrash{CX[c]}{ROM[int(n)]}", pu(v["mean"]))

# cross-size
for c, byn in R["cross"]["gap"].items():
    for n, v in byn.items():
        M(f"RX{CX[c]}{ROM[int(n)]}", p1(v["mean"]))

# replays
for k, a in R["replay"].items():
    grp, n, c = k.split("|")
    nm = f"RRp{grp.capitalize()}{CX[c]}{ROM[int(n)]}"
    M(nm + "Crashed", a["crashed"]); M(nm + "Alone", a["crashed_alone"])
    M(nm + "Share", f"{100*a['crashed_alone']/max(a['crashed'],1):.0f}")
    M(nm + "SurvChecked", a["survived_checked"]); M(nm + "SurvCrashed", a["survived_alone_crashed"])

# lone-drone limit: largest amplitude with no crash, smallest with a crash
for cond, nm in [("no_downwash", "Std"), ("lowthrust_no", "Low"), ("no_downwash_af", "StdAf"), ("lowthrust_no_af", "LowAf")]:
    amps = sorted(float(k.split("|")[1]) for k in LL if k.split("|")[0] == cond)
    if not amps:
        continue
    safe = max([a for a in amps if LL[f"{cond}|{a}"] == 0 and all(LL[f"{cond}|{b}"] == 0 for b in amps if b <= a)], default=None)
    first = min([a for a in amps if LL[f"{cond}|{a}"] > 0], default=None)
    allc = min([a for a in amps if LL[f"{cond}|{a}"] == 1], default=None)
    M(f"RLone{nm}Safe", f"{safe:g}"); M(f"RLone{nm}First", f"{first:g}"); M(f"RLone{nm}All", f"{allc:g}" if allc else "n/a")
    M(f"RLone{nm}Max", f"{max(amps):g}"); M(f"RLone{nm}AtMax", f"{round(3*LL[f'{cond}|{max(amps)}'])}")

# crash causes under other cut-offs: range over the 27 settings of each category's share, 16 drones
CC = R["cutoffs"]
for c in ["no_downwash", "measured_downwash", "library_downwash", "lowthrust_no", "lowthrust_measured", "capped_downwash"]:
    ks = [k for k in CC if k.startswith(f"16|{c}|")]
    if not ks:
        continue
    for cat in ["contact", "overhead", "near_level", "other"]:
        sh = [CC[k][cat] / max(CC[k]["total"], 1) for k in ks]
        M(f"RCut{CX[c]}{cat.replace('_','').capitalize()}Lo", f"{100*min(sh):.0f}")
        M(f"RCut{CX[c]}{cat.replace('_','').capitalize()}Hi", f"{100*max(sh):.0f}")
    M(f"RCut{CX[c]}Total", CC[ks[0]]["total"])
for k, j in R.get("joint", {}).items():
    n, c = k.split("|")
    nm = f"RJ{CX[c]}{ROM[int(n)]}"
    for key in ["crashes", "alone", "contact", "contact_alone", "push", "push_alone", "other", "other_alone",
                "survivors", "survivors_crashed", "near", "near_alone", "over", "over_alone"]:
        M(nm + key.replace("_", " ").title().replace(" ", ""), j.get(key, 0))
    M(nm + "AloneShare", f"{100*j['alone']/max(j['crashes'],1):.0f}")
open("paper/numbers_r3.tex", "w").write("% generated by make_review3_tables.py\n" + "\n".join(mac) + "\n")

# table: contact-free success gap, plain
S = [2, 4, 6, 8, 12, 16]
L = ["\\begin{table}[t]\\centering\\small",
     "\\caption{Success gap (points) when success also requires never coming within the collision distance (0.15\\,m) of "
     "another drone, in both simulators; plain training, 5 seeds. Last row: share of drones (\\%) that touched another in "
     "the training simulator, which lets them pass through each other.}", "\\label{tab:nc}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "r" * len(S) + "}\\toprule",
     "test & " + " & ".join(map(str, S)) + " \\\\\\midrule"]
for c in ["no_downwash", "capped_downwash", "measured_downwash", "fitted_downwash", "library_downwash", "lowthrust_no",
          "lowthrust_measured"]:
    t = R["nc"]["plain"][c]
    L.append(NAMES[c] + " & " + " & ".join(p1(t[str(n)]["mean"]) if str(n) in t else "" for n in S) + " \\\\")
t = R["nc"]["train_touched"]["plain"]
L += ["\\midrule", "touched in training (\\%) & " + " & ".join(pu(t[str(n)]["mean"]) for n in S) + " \\\\",
      "\\bottomrule\\end{tabular}}", "\\end{table}"]
open("paper/tables/nc.tex", "w").write("\n".join(L) + "\n")

# table: one 16-drone policy flown at every size, against the policy trained at that size
S2 = [2, 4, 6, 8, 12, 16]
L = ["\\begin{table}[t]\\centering\\small",
     "\\caption{Success gap (points) for the 16-drone policies flown at every size (16-drone policy) and for the policy "
     "trained at that size (own policy); 5 seeds.}", "\\label{tab:cross}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{ll" + "r" * len(S2) + "}\\toprule",
     "test & policy & " + " & ".join(map(str, S2)) + " \\\\\\midrule"]
J = json.load(open("results/paper.json"))
own = {c: (J["size_study"]["plain"].get(c) or J["sweep"].get(c)) for c in ["no_downwash", "measured_downwash", "library_downwash", "lowthrust_no"]}
for c in ["no_downwash", "measured_downwash", "library_downwash", "lowthrust_no"]:
    x = dict(R["cross"]["gap"][c]); x["16"] = own[c]["16"]   # same policies at their own size
    L.append(NAMES[c] + " & 16-drone & " + " & ".join(p1(x[str(n)]["mean"]) for n in S2) + " \\\\")
    L.append(" & own & " + " & ".join(p1(own[c][str(n)]["mean"]) for n in S2) + " \\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}"]
open("paper/tables/cross.tex", "w").write("\n".join(L) + "\n")


# table: crash causes and lone-drone replays for the same crashes, 16 drones
JN = {"no_downwash": "none", "measured_downwash": "measured", "library_downwash": "library, as shipped",
      "lowthrust_no": "thrust 1.4, none", "lowthrust_measured": "thrust 1.4, measured"}
L = ["\\begin{table}[t]\\centering\\small",
     "\\caption{Crashes at 16 drones (5 seeds, 20 layouts each) by cause, and how many happen again when the crashed "
     "drone's own commands are replayed on a lone drone (in brackets). Contact: another drone within 0.15\\,m in the "
     "2\\,s before; push: no contact and at least 0.25 drone weights from above, from overhead or from a near-level drone "
     "(under 5\\,cm higher and over 15\\,cm away); other: neither. Last column: drones that "
     "did not crash and crashed when replayed alone.}", "\\label{tab:joint}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrr}\\toprule",
     "test & crashes (alone) & contact & overhead & near-level & other & survivors \\\\\\midrule"]
for c, nm in JN.items():
    j = R.get("joint", {}).get(f"16|{c}")
    if not j:
        continue
    L.append(f"{nm} & {j['crashes']} ({j['alone']}) & {j['contact']} ({j['contact_alone']}) & "
             f"{j.get('over',0)} ({j.get('over_alone',0)}) & {j.get('near',0)} ({j.get('near_alone',0)}) & {j['other']} ({j['other_alone']}) & {j['survivors_crashed']} of {j['survivors']} \\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}"]
open("paper/tables/joint.tex", "w").write("\n".join(L) + "\n")
print(len(mac), "macros")
