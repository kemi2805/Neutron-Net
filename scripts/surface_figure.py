"""Figure of PHASE7 §28: flattening at zero spin against C, and the same divided by the Darwin-Radau factor.

    PYTHONPATH=. python scripts/surface_figure.py FIT.json OUT.png --pqcd A.h5 ... --eos106 B.h5 ... --soft soft.csv ...
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.discovery import surface_shape as ss

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COL = {"pQCD EOSs": "#2a78d6", "EOS/106": "#eb6834", "random soft EOSs, 1.94 M☉, M_TOV < 2.19 M☉": "#4a3aa7"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit", type=Path)
    ap.add_argument("out", type=Path)
    for k in ("--pqcd", "--eos106", "--soft"):
        ap.add_argument(k, type=Path, nargs="+", required=True)
    a = ap.parse_args()
    ht = lambda ps: {k: np.concatenate([ss.load(p)["ht"][k] for p in ps]) for k in ("C", "Ibar", "flat")}
    t = np.concatenate([np.genfromtxt(p, delimiter=",", names=True) for p in a.soft])
    t = t[t["M_TOV"] < 2.19]
    D = dict(zip(COL, (ht(a.pqcd), ht(a.eos106), {k: t[k] for k in ("C", "Ibar", "flat")})))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=170)
    rng = np.random.default_rng(0)
    for i, (n, d) in enumerate(D.items()):
        k = rng.permutation(len(d["C"]))[:6000]
        o = dict(s=5 if i < 2 else 13, color=COL[n], linewidths=0, alpha=0.35 if i < 2 else 0.8, rasterized=True, zorder=2 + (i == 2))
        ax[0].scatter(d["C"][k], d["flat"][k], **o)
        ax[1].scatter(d["C"][k], (d["flat"] / ss.darwin_radau(d["Ibar"] * d["C"] ** 2))[k], **o)
        ax[0].scatter([], [], s=28, color=COL[n], label=n)
    C = np.linspace(0.18, 0.30, 100)
    ax[0].plot(C, -(0.615 - 2 * C - 0.0539 / C**2 + 0.00079 / C**4), color=INK, lw=2, label="Mauviard et al. 2026 (1.94 M☉)", zorder=5)
    C = np.linspace(0.10, 0.31, 100)
    ax[0].plot(C, 0.788 - 1.03 * C, color=INK, lw=2, ls=(0, (4, 2)), label="AlGendy & Morsink 2014", zorder=5)
    r = json.loads(a.fit.read_text())[ss.COMPACT]["fit"]
    ax[1].plot(C, 1 - r["a"] * C, color=INK, lw=2, zorder=5)
    ax[1].annotate(f"1 − {r['a']:.2f} C", (0.205, 1 - 0.205 * r["a"]), (0.215, 0.62), color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax[0].set(ylabel="(1 − R_pole / R_equator) / σ", title="Flattening at slow rotation: depends on the EOS")
    ax[1].set(ylabel="(1 − R_pole / R_equator) / (σ D(ι))", title="Divided by the Darwin–Radau factor of ι = I/(M R²)")
    for x in ax:
        x.set_xlabel("compactness C = GM / (R c²)")
        x.title.set(fontsize=10.5, color=INK, ha="left", position=(0, 1))
        x.grid(color=GRID, lw=0.7)
        x.set_axisbelow(True)
    ax[0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
