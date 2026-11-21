"""Plots of the family QUR catalog (PHASE7 §24.1): overview, accuracy against formula length, residuals by family.

    python -m src.discovery.qur_plots --frames THREE_FAMILY.h5 --short DIR/short_formulas.json --out DIR [--set measurable]

  overview.png    every QUR: scatter of its short formula against its number of terms, per family; filled markers
                  hold in both families, open ones in their own only.
  pareto.png      accuracy against the number of terms for the headline relations (best variable chart per count).
  residuals.png   the headline relations' short formulas on the test stars: median and 1st-99th percentile of the
                  relative error in bins of the first input, own family and the other family (the offset).
--set measurable takes the headline relations of QURS_measurable.md (inputs C, sigma, chi, Ibar, Qbar only); there an
input set stands for all equivalent ones (any three of C, sigma, chi, Ibar) and the most accurate formula is drawn.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import src.discovery.formulas as F1
from src.discovery.quad_scan import load
from src.discovery.short_formulas import predict_log

# reference palette (dataviz skill): categorical slots 1-6, light mode; text and surface tokens
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
FAM_COLOR = {"pqcd": SERIES[0], "eos106": SERIES[1]}
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
HEADLINE = [("pqcd", "chi", ("Ibar", "TW", "Qbar")), ("pqcd", "Rp_Re", ("Ibar", "TW", "C")),
            ("pqcd", "chi", ("Ibar", "TW")), ("pqcd", "Ibar", ("chi", "Qbar")), ("pqcd", "M0_M", ("Ibar",)),
            ("pqcd", "M0_M", ("chi", "Ibar", "TW", "C")), ("pqcd", "M0_M", ("Rp_Re", "C")),
            ("eos106", "Rpc", ("Rp_Re", "C"))]
HEADLINE_MEAS = [("pqcd", "Rpc", ("C", "sigma", "chi")), ("pqcd", "TW", ("chi", "Ibar", "Qbar")),
                 ("pqcd", "M0_M", ("C", "sigma", "Ibar")), ("pqcd", "Rp_Re", ("C", "sigma", "chi")),
                 ("pqcd", "Qbar", ("C", "sigma", "Ibar")), ("pqcd", "Ibar", ("chi", "Qbar")),
                 ("pqcd", "Rpc", ("C", "sigma")), ("pqcd", "M0_M", ("C",))]
_SET = {"headline": HEADLINE, "equivalent": False}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def name(f, shown=True):
    ins = f["shown_inputs"] if shown else f["inputs"]
    return f"{F1.SYMBOL[f['dep']]}({', '.join(F1.SYMBOL[n] for n in ins)})"


def find(formulas, fam, dep, ins):
    if _SET["equivalent"]:
        from src.discovery.short_formulas import same_span
        G = [f for f in formulas if f and f["family"] == fam and f["dep"] == dep
             and len(f["shown_inputs"]) == len(ins) and same_span(f["shown_inputs"], ins)]
        return min(G, key=lambda f: f["test"]["robust"]) if G else None
    for f in formulas:
        if f and f["family"] == fam and f["dep"] == dep and set(f["shown_inputs"]) == set(ins):
            return f
    return None


def overview(formulas, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, facecolor=SURFACE)
    marker = {3: "o", 4: "s", 5: "^"}
    for ax, fam in zip(axes, ("pqcd", "eos106")):
        style(ax)
        G = [f for f in formulas if f and f["family"] == fam]
        for f in G:
            both = len(f["tags"]) > 1
            ax.scatter(f["n_terms"] + np.random.default_rng(hash(name(f)) % 2**32).uniform(-0.25, 0.25),
                       max(100 * f["test"]["robust"], 1e-6), s=28, marker=marker[len(f["inputs"]) + 1], lw=1.2,
                       facecolor=FAM_COLOR[fam] if both else SURFACE, edgecolor=FAM_COLOR[fam], zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("terms in the short formula", color=TEXT, fontsize=9)
        ax.set_title(f"{F1.FAMILY[fam]}: {len(G)} QURs", color=TEXT, fontsize=10, loc="left")
    axes[0].set_ylabel("scatter of the formula (robust σ, %)", color=TEXT, fontsize=9)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=m, color=TEXT2, mfc="none", label=f"{k} members") for k, m in marker.items()]
    h += [Line2D([], [], ls="", marker="o", color=TEXT2, mfc=TEXT2, label="holds in both families"),
          Line2D([], [], ls="", marker="o", color=TEXT2, mfc="none", label="own family only")]
    axes[1].legend(handles=h, fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pareto(formulas, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURFACE)
    style(ax)
    j = 0
    for fam, dep, ins in _SET["headline"]:
        f = find(formulas, fam, dep, ins)
        if f is None or j >= len(SERIES):
            continue
        c = SERIES[j]
        j += 1
        k = np.arange(1, len(f["pareto"]) + 1)
        yv = np.maximum(100 * np.array(f["pareto"]), 1e-6)
        ax.plot(k[np.isfinite(yv)], yv[np.isfinite(yv)], color=c, lw=2, label=f"{name(f)} [{F1.FAMILY[fam]}]")
        ax.axhline(max(100 * f["best"], 1e-6), color=c, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("number of terms", color=TEXT, fontsize=9)
    ax.set_ylabel("scatter (robust σ, %)", color=TEXT, fontsize=9)
    ax.set_title("Accuracy against formula length (dotted: best fit of the relation)", color=TEXT, fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def binned(x, r, bins=18):
    bins = int(min(bins, max(3, len(x) // 60)))
    q = np.quantile(x, np.linspace(0, 1, bins + 1))
    xc, med, lo, hi = [], [], [], []
    for a, b in zip(q[:-1], q[1:]):
        s = (x >= a) & (x <= b)
        if s.sum() < 20:
            continue
        xc.append(np.median(x[s]))
        med.append(np.median(r[s]))
        lo.append(np.quantile(r[s], 0.01))
        hi.append(np.quantile(r[s], 0.99))
    return np.array(xc), np.array(med), np.array(lo), np.array(hi)


def residuals(formulas, out):
    import matplotlib.pyplot as plt
    rows = [find(formulas, *h) for h in _SET["headline"]]
    rows = [f for f in rows if f]
    if not rows:
        return
    nc = min(4, len(rows))
    nr = (len(rows) + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 3.0 * nr), facecolor=SURFACE, squeeze=False)
    for ax, f in zip(axes.ravel(), rows):
        style(ax)
        x_name = f["shown_inputs"][0]
        drawn = 0
        for g in ("pqcd", "eos106"):
            names = (f["dep"],) + tuple(f["inputs"])
            te, _ = F1.stars(names, "test", g)
            if len(te[f["dep"]]) < 100:
                continue
            lo = {n: np.log(f["range"][n][0]) for n in f["inputs"]}
            hi = {n: np.log(f["range"][n][1]) for n in f["inputs"]}
            inside = np.all([(te[n] >= lo[n]) & (te[n] <= hi[n]) for n in f["inputs"]], axis=0)
            if inside.sum() < 100:
                continue
            r = 100 * np.expm1(predict_log(f, {n: te[n][inside] for n in f["inputs"]}) - te[f["dep"]][inside])
            xc, med, l1, h1 = binned(np.exp(te[x_name][inside]), r)
            if not len(xc):
                continue
            drawn += 1
            own = g == f["family"]
            ax.fill_between(xc, l1, h1, color=FAM_COLOR[g], alpha=0.18 if own else 0.12, lw=0)
            ax.plot(xc, med, color=FAM_COLOR[g], lw=2 if own else 1.4, ls="-" if own else "--",
                    label=f"{F1.FAMILY[g]}" + (" (fitted)" if own else ""))
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel(F1.SYMBOL[x_name], color=TEXT, fontsize=9)
        if drawn and f["charts"][f["inputs"].index(x_name)] == "log":
            from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("formula − RNS (%)", color=TEXT, fontsize=8)
        ax.set_title(f"{name(f)}\n{f['n_terms']} terms, robust {100 * f['test']['robust']:.3g} %", color=TEXT,
                     fontsize=8.5, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="best")
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    fig.suptitle("Short formulas on the test EOSs: median and 1st–99th percentile of the relative error",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "residuals.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--short", type=Path, required=True)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=("full", "measurable"), default="full")
    a = ap.parse_args(argv)
    if a.set == "measurable":
        _SET.update(headline=HEADLINE_MEAS, equivalent=True)
    import matplotlib
    matplotlib.use("Agg")
    from src.discovery.shape_relations import add_circ_logs
    data, lny, base = load(a.frames, a.u_min)
    add_circ_logs(lny, data)
    F1._CTX.update(data=data, lny=lny, base=base)
    formulas = [f for f in json.loads(a.short.read_text())["formulas"] if f]
    a.out.mkdir(parents=True, exist_ok=True)
    overview(formulas, a.out)
    pareto(formulas, a.out)
    residuals(formulas, a.out)
    print("wrote", sorted(p.name for p in a.out.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
