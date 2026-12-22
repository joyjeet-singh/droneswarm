"""Still figures for the paper, from results/paper.json and replay/flights.json.

Run after analyze_paper.py:  python make_figures.py
Writes paper/figures/*.pdf (vector) and a .png copy of each.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
# Okabe-Ito colours, readable with colour-vision deficiency
COL = {"no_downwash": "#0072B2", "capped_downwash": "#009E73", "measured_downwash": "#E69F00",
       "library_downwash": "#D55E00"}
LAB = {"no_downwash": "no downwash", "capped_downwash": "capped (1 weight)",
       "measured_downwash": "measured (9 g at 30 cm)", "library_downwash": "library formula"}
MARK = {"no_downwash": "o", "capped_downwash": "s", "measured_downwash": "D", "library_downwash": "^"}
W1, W2 = 3.4, 7.0   # one-column and two-column widths, inches


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig)


def series(block, sizes):
    xs, m, lo, hi, dots = [], [], [], [], []
    for n in sizes:
        c = block.get(str(n))
        if not c:
            continue
        xs.append(n); m.append(100 * c["mean"]); lo.append(100 * c["ci95"][0]); hi.append(100 * c["ci95"][1])
        dots.append([100 * v for v in c["per_seed"]])
    return np.array(xs), np.array(m), np.array(lo), np.array(hi), dots


def fig_gap_vs_size(J):
    sizes = [2, 4, 6, 8, 12, 16]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
    for ax, mode, title in zip(axes, ["plain", "dr"], ["plain training", "domain randomisation"]):
        for k, c in enumerate(["no_downwash", "capped_downwash", "measured_downwash", "library_downwash"]):
            xs, m, lo, hi, dots = series(J["size_study"][mode][c], sizes)
            if not len(xs):
                continue
            off = (k - 1.5) * 0.12
            ax.fill_between(xs, lo, hi, color=COL[c], alpha=0.15, lw=0)
            ax.plot(xs, m, marker=MARK[c], ms=3.5, color=COL[c], label=LAB[c], lw=1.2)
            for x, d in zip(xs, dots):
                ax.scatter(np.full(len(d), x + off), d, s=4, color=COL[c], alpha=0.6, lw=0)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xticks(sizes); ax.set_xlabel("drones in the swarm (trained and tested at this size)")
        ax.set_title(title)
    axes[0].set_ylabel("success gap, PyBullet minus\ntraining simulator (points)")
    axes[1].legend(loc="lower left", frameon=False)
    save(fig, "gap_vs_size")


def fig_downwash_profile():
    C1, C2, C3, R, M, G = 2267.18, 0.16, -0.11, 2.31348e-2, 0.027, 9.81
    S = 0.009 * G / (C1 * (R / (4 * 0.30)) ** 2)
    dz = np.linspace(0.02, 0.6, 400)
    lib = C1 * (R / (4 * dz)) ** 2 / (M * G)
    cap = np.minimum(lib, 1.0)
    mea = S * C1 * (R / (4 * np.maximum(dz, 0.10))) ** 2 / (M * G)
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    ax.semilogy(100 * dz, lib, color=COL["library_downwash"], label=LAB["library_downwash"])
    ax.semilogy(100 * dz, cap, color=COL["capped_downwash"], ls="--", label=LAB["capped_downwash"])
    ax.semilogy(100 * dz, mea, color=COL["measured_downwash"], label=LAB["measured_downwash"])
    ax.semilogy(100 * dz, np.minimum(mea, 0.35), color=COL["no_downwash"], ls=":", label="fitted (capped at 0.35)")
    ax.scatter([13], [0.35], color="k", marker="s", zorder=5, s=12)
    ax.annotate("Crazyflie, 35% thrust lost\n(Kiran et al.)", (13, 0.35), (2, 0.045), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.scatter([30], [0.009 / 0.034], color="k", zorder=5, s=12)
    ax.annotate("Crazyflie, 9 g of 34 g\n(Shi et al.)", (30, 0.009 / 0.034), (34, 0.06), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.axhline(2.25 - 1, color="0.5", lw=0.6, ls=":")
    ax.text(58, 1.35, "spare thrust", fontsize=6.5, ha="right", color="0.4")
    ax.set_xlabel("height of the drone above (cm), directly overhead")
    ax.set_ylabel("downward push\n(drone weights)")
    ax.set_ylim(0.02, 300); ax.legend(frameon=False, loc="upper right")
    save(fig, "downwash_profile")


def fig_dwtrain(J):
    sizes = [2, 4, 8, 12, 16]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=True)
    for ax, c in zip(axes, ["capped_downwash", "measured_downwash", "library_downwash"]):
        for key, ls, lab in [("plain", "-", "trained without downwash"), ("dwtrain", "--", "trained with measured downwash")]:
            xs, m, lo, hi = [], [], [], []
            for n in sizes:
                x = J["dwtrain"].get(c, {}).get(str(n), {}).get(key)
                if x:
                    xs.append(n); m.append(100 * x["mean"]); lo.append(100 * x["ci95"][0]); hi.append(100 * x["ci95"][1])
            if xs:
                ax.fill_between(xs, lo, hi, color=COL[c], alpha=0.12 if key == "plain" else 0.25, lw=0)
                ax.plot(xs, m, ls=ls, marker="o" if key == "plain" else "D", ms=3, color=COL[c] if key == "dwtrain" else "0.35", label=lab)
        ax.set_title(f"tested with {LAB[c]}"); ax.set_xticks(sizes); ax.set_xlabel("drones")
        ax.set_ylim(40, 101)
    axes[0].set_ylabel("success in PyBullet (%)")
    axes[0].legend(frameon=False, loc="lower left")
    save(fig, "dwtrain")


def fig_fixed(J):
    sizes = [4, 8, 12, 16]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=False)
    for ax, c in zip(axes, ["capped_downwash", "measured_downwash", "library_downwash"]):
        for key, ls, lab in [("standard", "-", "circle 0.75 m at every size"), ("fixed", "--", "circle grows, spacing fixed")]:
            xs, m, lo, hi = [], [], [], []
            for n in sizes:
                x = J["fixed"].get(c, {}).get(str(n), {}).get(key)
                if x:
                    xs.append(n); m.append(100 * x["mean"]); lo.append(100 * x["ci95"][0]); hi.append(100 * x["ci95"][1])
            if xs:
                ax.fill_between(xs, lo, hi, color=COL[c], alpha=0.12 if key == "standard" else 0.25, lw=0)
                ax.plot(xs, m, ls=ls, marker="o", ms=3, color="0.35" if key == "standard" else COL[c], label=lab)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_title(f"tested with {LAB[c]}"); ax.set_xticks(sizes); ax.set_xlabel("drones")
    axes[0].set_ylabel("success gap (points)")
    axes[0].legend(frameon=False, loc="lower left")
    save(fig, "fixed_spacing")


def fig_snapshots():
    d = json.load(open("replay/flights.json"))
    sc = {s["key"]: s for s in d["scenarios"]}["swap8"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.4))
    for ax, sim, title in zip(axes, ["training", "capped_downwash", "library_downwash"],
                              ["training simulator", "PyBullet, capped downwash", "PyBullet, library downwash"]):
        fr = sc["sims"][sim]
        P = np.array([f["p"] for f in fr])           # T, n, 3
        g = np.array(fr[0]["g"]) if "g" in fr[0] else None
        n = P.shape[1]
        cmap = plt.get_cmap("tab10")
        for i in range(n):
            crashed = P[-1, i, 2] < 0.1
            ax.plot(P[:, i, 0], P[:, i, 1], color=cmap(i % 10), lw=0.9, alpha=0.9)
            ax.scatter(P[0, i, 0], P[0, i, 1], color=cmap(i % 10), s=8, marker="o")
            ax.scatter(P[-1, i, 0], P[-1, i, 1], color=cmap(i % 10), s=22 if crashed else 10,
                       marker="x" if crashed else "s", lw=1.0)
        if g is not None:
            ax.scatter(g[:, 0], g[:, 1], s=40, facecolors="none", edgecolors="0.5", lw=0.6)
        k = int(sum(P[-1, :, 2] < 0.1))
        ax.set_title(f"{title}\n{k} of {n} crashed" if k else f"{title}\nnone crashed")
        ax.set_aspect("equal"); ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    save(fig, "snapshots_swap8")
    return sc


def fig_sweep(J):
    """Gap against size for each downwash strength (plain policies)."""
    sizes = [2, 4, 6, 8, 12, 16]
    order = [("measured_downwash", 0.105), ("dw_k020", 0.2), ("dw_k035", 0.35), ("dw_k060", 0.6), ("dw_k100", 1.0)]
    cmap = plt.get_cmap("YlOrRd")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax = axes[0]
    for i, (c, k) in enumerate(order):
        xs, m, lo, hi, _ = series({str(n): v for n, v in J["sweep"][c].items()}, sizes)
        col = cmap(0.3 + 0.7 * i / (len(order) - 1))
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(xs, m, marker="o", ms=3, color=col, label=f"{k:g} x library" + (" (measured)" if k == 0.105 else ""))
    xs, m, lo, hi, _ = series({str(n): v for n, v in J["sweep"]["library_downwash"].items()}, sizes)
    ax.plot(xs, m, ls="--", color="k", lw=1, label="library, as shipped")
    xs, m, lo, hi, _ = series({str(n): v for n, v in J["sweep"]["fitted_downwash"].items()}, sizes)
    if len(xs):
        ax.plot(xs, m, ls=":", color=COL["no_downwash"], lw=1.2, label="fitted to both measurements")
    ax.axhline(0, color="0.6", lw=0.6); ax.set_xticks(sizes); ax.set_xlabel("drones")
    ax.set_ylabel("success gap (points)"); ax.set_title("downwash strength (height gaps under 10 cm as 10 cm)")
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    ax = axes[1]
    for c, lab, col in [("lowthrust_no", "no downwash", COL["no_downwash"]),
                        ("lowthrust_measured", "measured", COL["measured_downwash"]),
                        ("lowthrust_library", "library", COL["library_downwash"])]:
        xs, m, lo, hi, _ = series({str(n): v for n, v in J["sweep"][c].items()}, sizes)
        if len(xs):
            ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(xs, m, marker="o", ms=3, color=col, label=lab)
    ax.axhline(0, color="0.6", lw=0.6); ax.set_xticks(sizes); ax.set_xlabel("drones")
    ax.set_title("thrust-to-weight 1.4 (stock Crazyflie)"); ax.legend(frameon=False, loc="lower left")
    save(fig, "sweep")


def fig_blocks_fast(J):
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=True)
    for ax, g, ns, title in [(axes[0], "blocks", [4, 8, 16, 32], "constant crowding: 4-drone blocks"),
                             (axes[1], "fast", [2, 4, 8, 16], "fast swap: 2 m/s, 4 s")]:
        for c in ["no_downwash", "capped_downwash", "measured_downwash", "library_downwash"]:
            xs, m, lo, hi, dots = series({str(n): v for n, v in J["groups"][g][c].items()}, ns)
            if not len(xs):
                continue
            ax.fill_between(xs, lo, hi, color=COL[c], alpha=0.15, lw=0)
            ax.plot(xs, m, marker=MARK[c], ms=3.5, color=COL[c], label=LAB[c])
        ax.axhline(0, color="0.6", lw=0.6); ax.set_xticks(ns); ax.set_xlabel("drones"); ax.set_title(title)
    axes[0].set_ylabel("success gap (points)"); axes[1].legend(frameon=False, loc="lower left")
    save(fig, "blocks_fast")


def fig_crowding(J, R):
    """Left: blocks layout against size. Right: gap against close encounters per drone, every layout and size."""
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax = axes[0]
    for c in ["no_downwash", "capped_downwash", "measured_downwash", "library_downwash"]:
        xs, m, lo, hi, dots = series({str(n): v for n, v in J["groups"]["blocks"][c].items()}, [4, 8, 16, 32])
        if not len(xs):
            continue
        ax.fill_between(xs, lo, hi, color=COL[c], alpha=0.15, lw=0)
        ax.plot(xs, m, marker=MARK[c], ms=3.5, color=COL[c], label=LAB[c])
    ax.axhline(0, color="0.6", lw=0.6); ax.set_xticks([4, 8, 16, 32]); ax.set_xlabel("drones")
    ax.set_title("constant crowding: 4-drone blocks"); ax.set_ylabel("success gap (points)")
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    col2 = dict(COL, lowthrust_no="#7F7F7F"); lab2 = dict(LAB, lowthrust_no="low thrust, no downwash")
    face = {"circle": "full", "fixed": "none", "blocks": "left"}
    for c in ["library_downwash", "lowthrust_no", "measured_downwash", "no_downwash"]:
        for lay, mk in [("circle", "o"), ("fixed", "s"), ("blocks", "^")]:
            P = [p for p in R["enc"]["points"] if p["layout"] == lay and c in p]
            ax.plot([p["near"] for p in P], [100 * p[c] for p in P], mk, ms=4, color=col2[c],
                    mfc=col2[c] if lay == "circle" else ("none" if lay == "fixed" else "white"), lw=0,
                    label=(lab2[c] if lay == "circle" else None))
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("close encounters per drone (within 0.3 m, training simulator)")
    ax.set_title("gap against crowding, every layout and size")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.08)); ax.set_xlim(0, 0.72)
    save(fig, "crowding")


if __name__ == "__main__":
    J = json.load(open("results/paper.json"))
    fig_gap_vs_size(J); fig_downwash_profile(); fig_dwtrain(J); fig_fixed(J); fig_snapshots()
    if "sweep" in J:
        fig_sweep(J)
    if "groups" in J:
        fig_blocks_fast(J)
    if os.path.exists("results/review3.json"):
        fig_crowding(J, json.load(open("results/review3.json")))
    print("figures in", OUT)
