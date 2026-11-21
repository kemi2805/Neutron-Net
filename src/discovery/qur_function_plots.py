"""Three QURs drawn as functions, with the RNS stars they describe (PHASE7 §24.3).

    python -m src.discovery.qur_function_plots --frames THREE_FAMILY.h5 --short DIR/short_formulas.json --out DIR [--set measurable]

  m0m_vs_C.png   M0/M against C: the formula of each family (QURS.md) and the test stars of both families.
  chi_vs_TW.png  chi against T/W at fixed Ibar (slices of +-2 %): the pQCD formula chi(Ibar, T/W) and the pQCD stars.
  iq.png         Ibar against Qbar at fixed chi (slices of +-0.01): the pQCD formula Ibar(chi, Qbar) and the pQCD stars.
With --set measurable (catalog QURS_measurable.md, PHASE7 §25) chi_vs_TW.png is replaced by
  tw_vs_chi.png  T/W against chi at fixed Ibar (slices of +-2 %): the pQCD formula T/W(chi, Ibar), the same relation with
                 T/W as the output, so that every input is measurable.
Each figure has a lower panel with formula − RNS in %. Test EOSs, stable stars with u >= 0.45.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.discovery.quad_scan import load
from src.discovery.short_formulas import predict_log

FAM = {"pqcd": ("pQCD", "#2a78d6"), "eos106": ("EOS/106", "#eb6834")}
RAMP = ["#9cc3ef", "#5c9be3", "#2a78d6", "#18508f"]          # one hue, light to dark (slices)
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
_D = {}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def stars(names, family, max_rows=0, seed=0):
    data, lny, base = _D["data"], _D["lny"], _D["base"]
    M = base.copy()
    for n in names:
        M = M & np.isfinite(lny[n])
    idx = data.indices("test")
    idx = idx[np.array([str(data.eos_ids[i]).startswith(family + "_") for i in idx], bool)]
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        sel = np.random.default_rng(seed).choice(len(k), max_rows, replace=False)
        k, ix, iu = k[sel], ix[sel], iu[sel]
    return {n: lny[n][idx[k], ix, iu] for n in names}


def formula(F, fam, dep, ins):
    for f in F:
        if f and f["family"] == fam and f["dep"] == dep and set(f["shown_inputs"]) == set(ins):
            return f
    raise KeyError((fam, dep, ins))


def logs_for(f, values: dict):
    """Logs of all inputs of a formula; inputs that dropped out get a harmless value."""
    n = len(next(iter(values.values())))
    return {k: values.get(k, np.zeros(n)) for k in f["inputs"]}


def figure(nrows=2):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, 1, figsize=(7.2, 6.4), facecolor=SURFACE, sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.2]})
    for ax in axes:
        style(ax)
    return fig, axes


def m0m_vs_c(F, out):
    import matplotlib.pyplot as plt
    fig, (ax, rx) = figure()
    for fam in ("pqcd", "eos106"):
        name, col = FAM[fam]
        f = formula(F, fam, "M0_M", ("C",))
        s = stars(("M0_M", "C"), fam, max_rows=6000, seed=1)
        ax.scatter(np.exp(s["C"]), np.exp(s["M0_M"]), s=3, color=col, alpha=0.35, lw=0, label=f"{name} stars")
        c = np.linspace(np.exp(s["C"]).min(), np.exp(s["C"]).max(), 200)
        ax.plot(c, np.exp(predict_log(f, logs_for(f, {"C": np.log(c)}))), color=col, lw=2.2,
                ls="-" if fam == "pqcd" else "--",
                label=f"{name} formula ({f['n_terms']} terms, {100 * f['test']['robust']:.2f} %)")
        r = 100 * np.expm1(predict_log(f, logs_for(f, {"C": s["C"]})) - s["M0_M"])
        rx.scatter(np.exp(s["C"]), r, s=3, color=col, alpha=0.35, lw=0)
    ax.set_ylabel("M₀ / M", color=TEXT, fontsize=9)
    ax.set_title("Baryon over gravitational mass against compactness C = M/R_e (rotating stars, u ≥ 0.45)",
                 color=TEXT, fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", markerscale=4)
    rx.axhline(0, color=TEXT2, lw=0.8)
    rx.set_ylabel("formula − RNS (%)", color=TEXT, fontsize=8)
    rx.set_xlabel("C", color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "m0m_vs_C.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def sliced(F, out, dep, ins, slice_name, slice_values, width, x_name, fname, title, logx, logy, labels):
    import matplotlib.pyplot as plt
    f = formula(F, "pqcd", dep, ins)
    s = stars((dep,) + ins, "pqcd")
    fig, (ax, rx) = figure()
    for v, col in zip(slice_values, RAMP):
        if slice_name == "chi":
            m = np.abs(np.exp(s[slice_name]) - v) < width
        else:
            m = np.abs(s[slice_name] - np.log(v)) < width
        if m.sum() < 30:
            continue
        x = np.exp(s[x_name][m])
        sel = np.random.default_rng(0).choice(m.sum(), min(m.sum(), 2500), replace=False)
        ax.scatter(x[sel], np.exp(s[dep][m])[sel], s=4, color=col, alpha=0.4, lw=0)
        xg = np.geomspace(x.min(), x.max(), 200) if logx else np.linspace(x.min(), x.max(), 200)
        vals = {x_name: np.log(xg), slice_name: np.full(200, np.log(v))}
        ax.plot(xg, np.exp(predict_log(f, logs_for(f, vals))), color=col, lw=2.2,
                label=f"{labels[slice_name]} = {v:g}  ({m.sum()} stars)")
        r = 100 * np.expm1(predict_log(f, logs_for(f, {n: s[n][m] for n in ins})) - s[dep][m])
        rx.scatter(x, r, s=3, color=col, alpha=0.35, lw=0)
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
    for a in (ax, rx):
        if logx:
            a.set_xscale("log")
            a.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            a.xaxis.set_major_formatter(ScalarFormatter())
            a.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(labels[dep], color=TEXT, fontsize=9)
    ax.set_title(f"{title}\npQCD formula ({f['n_terms']} terms, robust {100 * f['test']['robust']:.2f} %), pQCD test stars "
                 f"in slices", color=TEXT, fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    rx.axhline(0, color=TEXT2, lw=0.8)
    rx.set_ylabel("formula − RNS (%)", color=TEXT, fontsize=8)
    rx.set_xlabel(labels[x_name], color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--short", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=("full", "measurable"), default="full",
                    help="measurable: T/W only as an output (the relation T/W(chi, Ibar) instead of chi(Ibar, T/W))")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    data, lny, base = load(a.frames, 0.45)
    _D.update(data=data, lny=lny, base=base)
    F = [f for f in json.loads(a.short.read_text())["formulas"] if f]
    a.out.mkdir(parents=True, exist_ok=True)
    labels = {"chi": "χ = J/M²", "Ibar": "Ī = I/M³", "TW": "T/W", "Qbar": "Q̄", "M0_M": "M₀/M", "C": "C"}
    m0m_vs_c(F, a.out)
    if a.set == "measurable":
        sliced(F, a.out, "TW", ("chi", "Ibar"), "Ibar", (6, 8, 12, 20), 0.02, "chi", "tw_vs_chi.png",
               "T/W against spin χ at fixed Ī (the binding-energy relation W/M(Ī, χ), T/W as the output)", True, True, labels)
    else:
        sliced(F, a.out, "chi", ("Ibar", "TW"), "Ibar", (6, 8, 12, 20), 0.02, "TW", "chi_vs_TW.png",
               "Spin χ against T/W at fixed Ī (the binding-energy relation W/M(Ī, χ))", True, False, labels)
    sliced(F, a.out, "Ibar", ("chi", "Qbar"), "chi", (0.35, 0.5, 0.65, 0.75), 0.01, "Qbar", "iq.png",
           "I–Q: Ī against Q̄ at fixed spin χ", True, True, labels)
    print("wrote", sorted(p.name for p in a.out.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
