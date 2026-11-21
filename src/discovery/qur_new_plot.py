"""The new shape relation R_p/R_e(C, Ibar, T/W) drawn as a function (PHASE7 §24.4).

    python -m src.discovery.qur_new_plot --frames THREE_FAMILY.h5 --out DIR [--c 0.20 --dc 0.004]

new_qur_rpre.png, two columns (pQCD stars | EOS/106 stars), both with the relation fitted on pQCD:
  top     for the stars with C = c +- dc: R_p/R_e relative to the two-input relation R_p/R_e(C, T/W), against T/W,
          coloured by Ibar (the EOS spread that C and T/W leave); curves: the new relation at that C and three values
          of Ibar, relative to the same two-input relation. The stars follow the curve of their colour.
  bottom  relation − RNS (%) for all test stars of the family, against T/W, coloured by Ibar; with the scatter of the
          two-input relation R_p/R_e(C, T/W) for comparison.
The relation is the degree-8 polynomial in (ln C, ln Ibar, ln T/W) fitted on the pQCD train EOSs (the best fit; the
40-term formula in QURS_precise.md agrees with it to about 0.03 %). Stable stars, u >= 0.45.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.discovery.baseline import Polynomial
from src.discovery.quad_scan import load, robust

FAM = {"pqcd": "pQCD", "eos106": "EOS/106"}
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LIGHT, DARK = "#cfe1f7", "#0e3a70"           # one hue, light to dark, for Ibar


def stars(data, lny, base, names, split, family, max_rows=0, seed=0):
    M = base.copy()
    for n in names:
        M = M & np.isfinite(lny[n])
    idx = data.indices(split)
    idx = idx[np.array([str(data.eos_ids[i]).startswith(family + "_") for i in idx], bool)]
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        sel = np.random.default_rng(seed).choice(len(k), max_rows, replace=False)
        k, ix, iu = k[sel], ix[sel], iu[sel]
    return {n: lny[n][idx[k], ix, iu] for n in names}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--c", type=float, default=0.20)
    ap.add_argument("--dc", type=float, default=0.004)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    data, lny, base = load(a.frames, 0.45)
    names = ("Rp_Re", "C", "Ibar", "TW")
    ins = ("C", "Ibar", "TW")
    tr = stars(data, lny, base, names, "train", "pqcd", max_rows=400_000)
    P3 = Polynomial(8).fit(np.column_stack([tr[n] for n in ins]), tr["Rp_Re"])
    P2 = Polynomial(12).fit(np.column_stack([tr["C"], tr["TW"]]), tr["Rp_Re"])
    cmap = LinearSegmentedColormap.from_list("ibar", [LIGHT, DARK])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), facecolor=SURFACE, sharex="col",
                             gridspec_kw={"height_ratios": [3, 1.3]})
    res = {"c": a.c, "dc": a.dc}
    te0 = stars(data, lny, base, names, "test", "pqcd")
    norm = LogNorm(*np.quantile(np.exp(te0["Ibar"][np.abs(np.exp(te0["C"]) - a.c) < a.dc]), [0.01, 0.99]))
    for col, fam in enumerate(("pqcd", "eos106")):
        ax, rx = axes[0, col], axes[1, col]
        style(ax)
        style(rx)
        te = stars(data, lny, base, names, "test", fam)
        C, I, T, R = (np.exp(te[n]) for n in ("C", "Ibar", "TW", "Rp_Re"))
        band = np.abs(C - a.c) < a.dc
        o = np.argsort(I[band])[::-1]
        R2b = np.exp(P2.predict(np.column_stack([te["C"][band], te["TW"][band]])))
        dev = 100 * (R[band] / R2b - 1)
        sc = ax.scatter(T[band][o], dev[o], c=I[band][o], cmap=cmap, norm=norm, s=6, lw=0)
        for q in (0.1, 0.5, 0.9):
            iv = float(np.quantile(I[band], q))
            near = band & (np.abs(np.log(I / iv)) < 0.03)
            if near.sum() < 20:
                continue
            tg = np.geomspace(T[near].min(), T[near].max(), 150)
            X = np.column_stack([np.full(150, np.log(a.c)), np.full(150, np.log(iv)), np.log(tg)])
            X2 = np.column_stack([np.full(150, np.log(a.c)), np.log(tg)])
            ax.plot(tg, 100 * np.expm1(P3.predict(X) - P2.predict(X2)), color=cmap(norm(iv)), lw=2.4,
                    path_effects=[pe.Stroke(linewidth=4, foreground=SURFACE), pe.Normal()], label=f"Ī = {iv:.3g}")
        ax.set_xscale("log")
        ax.set_title(f"{FAM[fam]} test stars with C = {a.c:g} ± {a.dc:g}" + ("" if fam == "pqcd" else " (relation fitted on pQCD)"),
                     color=TEXT, fontsize=9.5, loc="left")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_ylabel("R_p/R_e relative to R_p/R_e(C, T/W) (%)", color=TEXT, fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="lower left", title=f"new relation at C = {a.c:g} and", title_fontsize=8)
        X3 = np.column_stack([te[n] for n in ins])
        r3 = np.expm1(P3.predict(X3) - te["Rp_Re"])
        r2 = np.expm1(P2.predict(np.column_stack([te["C"], te["TW"]])) - te["Rp_Re"])
        sel = np.random.default_rng(0).choice(len(r3), min(len(r3), 30000), replace=False)
        rx.scatter(T[sel], 100 * r3[sel], c=I[sel], cmap=cmap, norm=norm, s=2, lw=0, alpha=0.6)
        rx.axhline(0, color=TEXT2, lw=0.8)
        rx.set_xscale("log")
        rx.set_ylim(-0.25, 0.25)
        rx.set_xlabel("T / W", color=TEXT, fontsize=9)
        rx.set_ylabel("relation − RNS (%)", color=TEXT, fontsize=8)
        s3 = (robust(r3 - np.median(r3)), float(np.median(r3)), float(np.quantile(np.abs(r3), 0.99)))
        s2 = robust(r2 - np.median(r2))
        rx.text(0.01, 0.97, f"all {FAM[fam]} test stars: robust {100 * s3[0]:.3f} %, offset {100 * s3[1]:+.3f} %, "
                f"P99 {100 * s3[2]:.2f} %\nwithout Ī, R_p/R_e(C, T/W): robust {100 * s2:.2f} %",
                transform=rx.transAxes, va="top", fontsize=7.5, color=TEXT2)
        res[fam] = {"robust": s3[0], "offset": s3[1], "p99": s3[2], "two_input_robust": s2, "band_stars": int(band.sum())}
        from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
        for x in (ax, rx):
            x.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            x.xaxis.set_major_formatter(ScalarFormatter())
            x.xaxis.set_minor_formatter(NullFormatter())
    cb = fig.colorbar(sc, ax=axes[0, :].tolist(), pad=0.01, fraction=0.03)
    cb.set_label("Ī = I/M³", color=TEXT, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    from matplotlib.ticker import NullFormatter as _NF, ScalarFormatter as _SF
    cb.ax.yaxis.set_major_formatter(_SF())
    cb.ax.yaxis.set_minor_formatter(_NF())
    fig.suptitle("New QUR: R_p/R_e(C, Ī, T/W). Ī explains the EOS spread that compactness and T/W leave "
                 "(0.71 % → 0.013 % in pQCD)",
                 color=TEXT, fontsize=10.5, x=0.01, ha="left")
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "new_qur_rpre.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    (a.out / "new_qur_rpre.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
