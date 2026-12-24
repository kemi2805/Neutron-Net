"""Figure of PHASE7 §29: flattening of 1.94 Msun stars against C by M_TOV, and the bias of the formulas against M_TOV (zero spin).

    PYTHONPATH=. python scripts/surface_mtov_figure.py FIT.json OUT.png --pqcd A.h5 ... --eos106 B.h5 ...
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
BLUE, ORANGE, VIOLET = "#2a78d6", "#eb6834", "#4a3aa7"
TINY = 1e-6                                    # sigma for the zero-spin limit
M0 = 1.937                                     # PSR J1614-2230


def stars(paths):
    out = []
    for p in paths:
        d = ss.load(p)
        out.append({**{k: d["ht"][k] for k in ("M", "C", "Ibar", "flat")}, "M_TOV": np.asarray(h5_mtov(p))[d["ht"]["eos"]]})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def h5_mtov(p):
    import h5py
    with h5py.File(p) as h:
        return h["M_TOV"][()]


def flat(fit, C, third=None):
    C = np.asarray(C, float)
    return ss.quantities(fit, C, np.full_like(C, TINY), third)[0] / TINY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit", type=Path)
    ap.add_argument("out", type=Path)
    for k in ("--pqcd", "--eos106"):
        ap.add_argument(k, type=Path, nargs="+", required=True)
    a = ap.parse_args()
    J = json.loads(a.fit.read_text())
    two, mass, three = (J[k]["fit"] for k in (ss.TWO, ss.MASS, ss.THREE))
    P, E = stars(a.pqcd), stars(a.eos106)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.7), dpi=170)
    near, low = (lambda d: np.abs(d["M"] - M0) < 0.03), P["M_TOV"] < ss.M_SPLIT
    for d, k, c, n in ((E, near(E), ORANGE, "EOS/106"), (P, near(P) & ~low, BLUE, "pQCD, M_TOV ≥ 2.2 M☉"),
                       (P, near(P) & low, VIOLET, "pQCD, M_TOV 2.0–2.2 M☉ (new)")):
        ax[0].scatter(d["C"][k], d["flat"][k], s=9, color=c, linewidths=0, alpha=0.5, rasterized=True, zorder=2)
        ax[0].scatter([], [], s=28, color=c, label=f"{n}, {k.sum()} stars")
    C = np.linspace(0.185, 0.285, 100)
    ax[0].plot(C, flat(two, C), color=INK, lw=1.6, ls=(0, (1, 1.2)), label="our formula in C, σ (all masses)", zorder=5)
    ax[0].plot(C, flat(mass, C, np.full_like(C, M0)), color=INK, lw=2, label="our formula in C, σ, M", zorder=5)
    ax[0].plot(C, -(0.615 - 2 * C - 0.0539 / C**2 + 0.00079 / C**4), color=INK, lw=2, ls=(0, (4, 2)), label="Mauviard et al. 2026", zorder=5)
    ax[0].set(xlabel="compactness C = GM / (R c²)", ylabel="(1 − R_pole / R_equator) / σ", title="Stars of 1.94 M☉ at slow rotation")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    edge = np.array([2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.8, 3.1])
    mid = (edge[1:] + edge[:-1]) / 2
    ax[1].axhline(0, color="#c3c2b7", lw=1, zorder=1)
    for fit, c, n, x in ((two, ORANGE, "C, σ", None), (mass, BLUE, "C, σ, M", P["M"]), (three, VIOLET, "C, σ, I/(M R²)", P["Ibar"] * P["C"] ** 2)):
        r = 100 * (flat(fit, P["C"], x) / P["flat"] - 1)
        q = np.array([np.quantile(r[(P["M_TOV"] >= u) & (P["M_TOV"] < v)], (0.16, 0.5, 0.84)) for u, v in zip(edge, edge[1:])]).T
        ax[1].fill_between(mid, q[0], q[2], color=c, alpha=0.16, lw=0, zorder=2)
        ax[1].plot(mid, q[1], color=c, lw=2, marker="o", ms=4.5, label=n, zorder=3)
        print(n, "median by M_TOV bin", dict(zip(np.round(mid, 2).tolist(), np.round(q[1], 2).tolist())))
    ax[1].set(xlabel="maximum mass of the EOS, M_TOV (M☉)", ylabel="flattening: formula / star − 1 (%)", title="Error against the maximum mass (all masses ≥ 1 M☉, pQCD)")
    ax[1].legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK, title="formula in (median, 68 % band)", title_fontsize=8.5)
    for x in ax:
        x.title.set(fontsize=10.5, color=INK, ha="left", position=(0, 1))
        x.grid(color=GRID, lw=0.7)
        x.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
