"""Plots of the most interesting family QURs, and of the pulse-profile shape at NICER spins (PHASE7 §24.2).

    python -m src.discovery.qur_showcase --frames THREE_FAMILY.h5 --out DIR [--set measurable]

  interesting.png  error distributions, the relation with the usual inputs against the new one:
                   (a) circumferential-type axis ratio R_pc(C, sigma) against R_pc(C, Ibar, chi)   [EOS/106]
                   (b) chi(Ibar, T/W) against chi(Ibar, T/W, Qbar)                                [pQCD fit]
                   (c) M0/M(C) against M0/M(C, chi, Ibar, T/W)                                    [pQCD fit]
                   (d) M0/M(M/M_TOV, chi) fitted on pQCD, scored on EOS/106: plain, and with one EOS number
  nicer.png        error of the circumferential-type axis ratio against sigma = Omega^2 R_e^3 / M for the shape
                   functions NICER uses (AlGendy & Morsink 2014; Papigkiotis et al. 2025) and for our fits, with
                   the NICER pulsars' sigma marked (approximate published M, R_e, spin).
Fits on the train EOSs, scores on the test EOSs; stable stars; u >= 0.45 unless stated (NICER figure: u >= 0.2).

--set measurable (QURS_measurable.md, PHASE7 §25): every input is measurable (C, sigma, chi, Ibar, Qbar), every fit is
made on pQCD and scored on both families:
  interesting.png  (a) R_pc(C, sigma) against R_pc(C, Ibar, chi); (b) T/W(chi, Ibar) against T/W(chi, Ibar, Qbar);
                   (c) M0/M(C) against M0/M(C, sigma, Ibar); (d) Qbar(C, sigma, Ibar) fitted on pQCD, scored on EOS/106:
                   plain, and with one EOS number
  nicer.png        as above, one row per family (pQCD, EOS/106), each with its own fits
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.discovery.baseline import Polynomial
from src.discovery.engine import Hierarchy, halves, measured_residuals
from src.discovery.quad_scan import load, robust
from src.discovery.shape_relations import add_circ_logs, published_circ

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
G_MSUN_KM = 1.476625   # G M_sun / c^2 in km
# approximate published values (mass in M_sun, circumferential equatorial radius in km, spin in Hz)
NICER = {"J0437−4715": (1.42, 11.4, 173.7), "J0030+0451": (1.34, 12.7, 205.5),
         "J0740+6620": (2.07, 12.4, 346.5), "J1231−1411": (1.04, 12.6, 271.5)}
C_LIGHT_KM = 299792.458

_D = {}


def sigma_of(m, r_km, f_hz):
    om = 2 * np.pi * f_hz * r_km / C_LIGHT_KM          # Omega R_e / c
    return om ** 2 / (G_MSUN_KM * m / r_km)              # Omega^2 R_e^3 / (G M) = (Omega R/c)^2 / C


def stars(names, split, family, u_min=0.45, c_min=None, max_rows=0, seed=0):
    data, lny, base = _D["data"], _D["lny"], _D["base"]
    M = base & (data.u[None, None, :] >= u_min - 1e-9)
    for n in names:
        M = M & np.isfinite(lny[n])
    if c_min:
        with np.errstate(invalid="ignore"):
            M = M & (lny["C"] >= np.log(c_min))
    idx = data.indices(split)
    idx = idx[np.array([str(data.eos_ids[i]).startswith(family + "_") for i in idx], bool)]
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        sel = np.sort(np.random.default_rng(seed).choice(len(k), max_rows, replace=False))
        k, ix, iu = k[sel], ix[sel], iu[sel]
    return {n: lny[n][idx[k], ix, iu] for n in names}, idx[k], ix, iu


def poly_rel(dep, ins, fam, evals, deg, **kw):
    """Relative errors of a polynomial relation fitted on fam's train EOSs, on the test EOSs of each family in evals."""
    tr, _, _, _ = stars((dep,) + ins, "train", fam, max_rows=200_000, **kw)
    P = Polynomial(deg).fit(np.column_stack([tr[n] for n in ins]), tr[dep])
    out = {}
    for g in evals:
        te, eos, ix, iu = stars((dep,) + ins, "test", g, **kw)
        if len(eos) < 100:
            continue
        out[g] = np.expm1(P.predict(np.column_stack([te[n] for n in ins])) - te[dep])
    return out, P


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def hist(ax, r, color, ls, label):
    a = np.abs(r[np.isfinite(r)]) * 100
    a = np.clip(a, 1e-6, None)
    bins = np.logspace(-5, 1.3, 70)
    h, e = np.histogram(a, bins=bins, density=False)
    h = h / h.sum()
    ax.step(np.sqrt(e[:-1] * e[1:]), h, where="mid", color=color, ls=ls, lw=1.8,
            label=f"{label}: robust {100 * robust(r - np.median(r)):.3g} %, bias {100 * np.median(r):+.2g} %")


def one_number(ax, dep, ins, label, d0, d1):
    """A relation fitted on pQCD, scored on EOS/106: plain, and with one EOS number measured on the EOS's other stars."""
    tr, eos_tr, _, _ = stars((dep,) + ins, "train", "pqcd", max_rows=150_000)
    te, eos_te, ix, iu = stars((dep,) + ins, "test", "eos106")
    X, y = np.column_stack([tr[n] for n in ins]), tr[dep]
    ue, g = np.unique(eos_tr, return_inverse=True)
    Xe, ye = np.column_stack([te[n] for n in ins]), te[dep]
    H0 = Hierarchy(d0, d1, 0).fit(X, y, g, len(ue))
    H1 = Hierarchy(d0, d1, 1).fit(X, y, g, len(ue))
    r0 = np.expm1(H0.base(Xe) - ye)
    r1 = np.expm1(-measured_residuals(H1, Xe, ye, eos_te, halves(ix, iu)))      # y - pred -> pred/true - 1
    hist(ax, r0, SERIES[0], "-", f"{label}, no EOS number")
    hist(ax, r1, SERIES[1], "-", "with one EOS number (F from pQCD, ζ from the EOS's other stars)")
    ax.set_title("(d) One EOS number carries a relation from pQCD to EOS/106", color=TEXT, fontsize=9.5, loc="left")
    return {"plain": robust(r0 - np.median(r0)), "plain_bias": float(np.median(r0)), "one_number": robust(r1 - np.median(r1))}


def finish(fig, axes, out):
    import matplotlib.pyplot as plt
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.set_xlabel("|relative error| (%)", color=TEXT, fontsize=8.5)
        ax.set_ylabel("share of stars", color=TEXT, fontsize=8.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)                 # room for the legend above the histograms
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_xlim(1e-5, 20)
    fig.suptitle("Test stars of the EOS families, u ≥ 0.45 (spin from moderate to mass shedding)", color=TEXT,
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "interesting.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pair(ax, dep, plain, new, d_plain, d_new, label_plain, label_new, **kw):
    """Fit both relations on pQCD; draw the pQCD scores (solid) and the new relation on EOS/106 (dashed)."""
    r1, _ = poly_rel(dep, plain, "pqcd", ["pqcd", "eos106"], d_plain, **kw)
    r2, _ = poly_rel(dep, new, "pqcd", ["pqcd", "eos106"], d_new, **kw)
    hist(ax, r1["pqcd"], SERIES[0], "-", f"{label_plain}, pQCD")
    hist(ax, r2["pqcd"], SERIES[1], "-", f"{label_new}, pQCD")
    if "eos106" in r2:
        hist(ax, r2["eos106"], SERIES[1], "--", f"{label_new}, pQCD fit on EOS/106")
    return {"plain_pqcd": robust(r1["pqcd"] - np.median(r1["pqcd"])), "new_pqcd": robust(r2["pqcd"] - np.median(r2["pqcd"])),
            "new_eos106": robust(r2["eos106"] - np.median(r2["eos106"])) if "eos106" in r2 else None,
            "new_eos106_bias": float(np.median(r2["eos106"])) if "eos106" in r2 else None}


def interesting_measurable(out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), facecolor=SURFACE)
    res = {}
    for ax in axes.ravel():
        style(ax)
    res["a"] = pair(axes[0, 0], "Rpc", ("C", "sigma"), ("C", "Ibar", "chi"), 12, 8, "R_pc(C, σ), the shape functions' inputs",
                    "R_pc(C, Ī, χ)", c_min=0.088)
    axes[0, 0].set_title("(a) Pulse-profile axis ratio R(μ=1)/R(μ=0) (fitted on pQCD)", color=TEXT, fontsize=9.5, loc="left")
    res["b"] = pair(axes[0, 1], "TW", ("chi", "Ibar"), ("chi", "Ibar", "Qbar"), 12, 10, "T/W(χ, Ī)", "T/W(χ, Ī, Q̄)")
    axes[0, 1].set_title("(b) T/W from spin, Ī and the quadrupole (fitted on pQCD)", color=TEXT, fontsize=9.5, loc="left")
    res["c"] = pair(axes[1, 0], "M0_M", ("C",), ("C", "sigma", "Ibar"), 8, 8, "M₀/M(C)", "M₀/M(C, σ, Ī)")
    axes[1, 0].set_title("(c) Baryon mass from compactness, spin and Ī (fitted on pQCD)", color=TEXT, fontsize=9.5, loc="left")
    res["d"] = one_number(axes[1, 1], "Qbar", ("C", "sigma", "Ibar"), "Q̄(C, σ, Ī)", 8, 4)
    finish(fig, axes, out)
    return res


def interesting(out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), facecolor=SURFACE)
    res = {}
    # (a) shape, EOS/106
    ax = axes[0, 0]
    style(ax)
    r1, _ = poly_rel("Rpc", ("C", "sigma"), "eos106", ["eos106"], 12, c_min=0.088)
    r2, _ = poly_rel("Rpc", ("C", "Ibar", "chi"), "eos106", ["eos106"], 8, c_min=0.088)
    hist(ax, r1["eos106"], SERIES[0], "-", "R_pc(C, σ), the shape functions' inputs")
    hist(ax, r2["eos106"], SERIES[1], "-", "R_pc(C, Ī, χ)")
    ax.set_title("(a) Pulse-profile axis ratio R(μ=1)/R(μ=0), EOS/106", color=TEXT, fontsize=9.5, loc="left")
    res["a"] = {k: robust(v["eos106"] - np.median(v["eos106"])) for k, v in (("C_sigma", r1), ("C_Ibar_chi", r2))}
    # (b) chi, pQCD fit, scored on both
    ax = axes[0, 1]
    style(ax)
    r1, _ = poly_rel("chi", ("Ibar", "TW"), "pqcd", ["pqcd", "eos106"], 12)
    r2, _ = poly_rel("chi", ("Ibar", "TW", "Qbar"), "pqcd", ["pqcd", "eos106"], 10)
    hist(ax, r1["pqcd"], SERIES[0], "-", "χ(Ī, T/W), pQCD")
    hist(ax, r2["pqcd"], SERIES[1], "-", "χ(Ī, T/W, Q̄), pQCD")
    hist(ax, r2["eos106"], SERIES[1], "--", "χ(Ī, T/W, Q̄), pQCD fit on EOS/106")
    ax.set_title("(b) Spin from Ī, T/W and the quadrupole (fitted on pQCD)", color=TEXT, fontsize=9.5, loc="left")
    # (c) M0/M, pQCD fit
    ax = axes[1, 0]
    style(ax)
    r1, _ = poly_rel("M0_M", ("C",), "pqcd", ["pqcd", "eos106"], 8)
    r2, _ = poly_rel("M0_M", ("C", "chi", "Ibar", "TW"), "pqcd", ["pqcd", "eos106"], 6)
    hist(ax, r1["pqcd"], SERIES[0], "-", "M₀/M(C), pQCD")
    hist(ax, r2["pqcd"], SERIES[1], "-", "M₀/M(C, χ, Ī, T/W), pQCD")
    hist(ax, r2["eos106"], SERIES[1], "--", "M₀/M(C, χ, Ī, T/W), pQCD fit on EOS/106")
    ax.set_title("(c) Baryon mass: one family, five observables (fitted on pQCD)", color=TEXT, fontsize=9.5, loc="left")
    # (d) one EOS number carries the relation from pQCD to EOS/106
    ax = axes[1, 1]
    style(ax)
    res["d"] = one_number(ax, "M0_M", ("M", "chi"), "M₀/M(M/M_TOV, χ)", 10, 6)
    finish(fig, axes, out)
    return res


def nicer(out, fams=("eos106",)):
    import matplotlib.pyplot as plt
    kw = {"u_min": 0.2, "c_min": 0.088}
    names = ("Rpc", "C", "sigma", "Ibar", "chi")
    fig, axes = plt.subplots(len(fams), 2, figsize=(12, 4.6 * len(fams)), facecolor=SURFACE, squeeze=False)
    res = {"pulsars": {}}
    for row, fam in enumerate(fams):
        res[fam] = nicer_row(axes[row], fam, names, kw, res["pulsars"])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07 / len(fams), 1, 1))
    fig.savefig(out / "nicer.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    if len(fams) == 1:                       # the single-family layout of PHASE7 §24.2
        res.update(res.pop(fams[0]))
    return res


def nicer_row(axes, fam, names, kw, pulsars):
    te, eos, ix, iu = stars(names, "test", fam, **kw)
    C, s, true = np.exp(te["C"]), np.exp(te["sigma"]), np.exp(te["Rpc"])
    pub = published_circ(C, s)
    r_cs, _ = poly_rel("Rpc", ("C", "sigma"), fam, [fam], 12, **kw)
    r_cic, _ = poly_rel("Rpc", ("C", "Ibar", "chi"), fam, [fam], 8, **kw)
    curves = [("AlGendy & Morsink 2014 (used by NICER)", pub["AlGendy & Morsink 2014"] / true - 1, SERIES[0], "-"),
              ("Papigkiotis et al. 2025, Eq. (25)", pub["PVLS25 Eq. (25)"] / true - 1, SERIES[0], "--"),
              ("our fit, R_pc(C, σ)", r_cs[fam], SERIES[1], "-"),
              ("our fit, R_pc(C, Ī, χ)", r_cic[fam], SERIES[2], "-")]
    q = np.quantile(np.log(s), np.linspace(0, 1, 22))
    res = {"sigma_range": [float(s.min()), float(s.max())], "by_sigma": {}}
    fname = {"pqcd": "pQCD", "eos106": "EOS/106"}[fam]
    for ax, what in zip(axes, ("abs", "flat")):
        style(ax)
        for name, r, c, ls in curves:
            xs, ys = [], []
            for a, b in zip(q[:-1], q[1:]):
                m = (np.log(s) >= a) & (np.log(s) <= b)
                if m.sum() < 20:
                    continue
                xs.append(np.exp(np.median(np.log(s[m]))))
                e = np.abs(r[m]) if what == "abs" else np.abs(r[m] * true[m] / (1 - true[m]))
                ys.append(max(100 * np.quantile(e, 0.9), 1e-6))
            ax.plot(xs, ys, color=c, ls=ls, lw=2, label=name)
            if what == "abs":
                m = s <= 0.05
                res["by_sigma"][name] = {"sigma<=0.05": {"robust": robust(r[m] - np.median(r[m])), "bias": float(np.median(r[m])),
                                                         "p90_abs": float(np.quantile(np.abs(r[m]), 0.9)), "n": int(m.sum())}}
        ax.axvspan(1e-3, s.min(), color=GRID, alpha=0.6, lw=0)
        for p, (mm, rr, f) in NICER.items():
            sp = sigma_of(mm, rr, f)
            pulsars[p] = {"sigma": float(sp), "C": float(G_MSUN_KM * mm / rr)}
            ax.axvline(sp, color=TEXT2, lw=0.8, ls=":")
            ax.text(sp, 0.98, p, rotation=90, va="top", ha="right", fontsize=7, color=TEXT2, transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.006, 1.1)
        ax.set_xlabel("σ = Ω² R_e³ / (G M)", color=TEXT, fontsize=9)
    axes[0].set_ylabel("90th percentile of |error| of R_p/R_e (%)", color=TEXT, fontsize=9)
    axes[1].set_ylabel("90th percentile of |error| / flattening 1 − R_p/R_e (%)", color=TEXT, fontsize=9)
    axes[0].set_title(f"Pulse-profile axis ratio, {fname} test EOSs (grey: below our slowest rotating stars)",
                      color=TEXT, fontsize=9, loc="left")
    axes[1].set_title(f"The same, relative to the flattening ({fname})", color=TEXT, fontsize=9, loc="left")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=("full", "measurable"), default="full")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    data, lny, base = load(a.frames, 0.2)
    add_circ_logs(lny, data)
    _D.update(data=data, lny=lny, base=base)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.set == "measurable":
        res = {"interesting": interesting_measurable(a.out), "nicer": nicer(a.out, ("pqcd", "eos106"))}
    else:
        res = {"interesting": interesting(a.out), "nicer": nicer(a.out)}
    (a.out / "showcase.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
