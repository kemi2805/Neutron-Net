"""New QURs drawn as functions (PHASE7 §24.4): R_p/R_e(C, Ibar, T/W) and chi(Ibar, T/W, Qbar).

    python -m src.discovery.qur_new_plot --frames THREE_FAMILY.h5 --out DIR [--which rpre chi rpc tw]

Each figure is drawn the same way; for the shape relation (new_qur_rpre.png):

new_qur_rpre.png, two columns (pQCD stars | EOS/106 stars), both with the relation fitted on pQCD:
  top     for the stars with C = c +- dc: R_p/R_e relative to the two-input relation R_p/R_e(C, T/W), against T/W,
          coloured by Ibar (the EOS spread that C and T/W leave); curves: the new relation at that C and three values
          of Ibar, relative to the same two-input relation. The stars follow the curve of their colour.
          The curves are drawn only where stars with that Ibar exist (per grid row of the slice with >= 3 such
          stars, at the row's median C), so a polynomial is never shown off the stars' manifold.
  bottom  relation − RNS (%) for all test stars of the family, against T/W, coloured by Ibar; with the scatter of the
          two-input relation R_p/R_e(C, T/W) for comparison.
The relation is the degree-8 polynomial in (ln C, ln Ibar, ln T/W) fitted on the pQCD train EOSs (the best fit; the
40-term formula in QURS_precise.md agrees with it to about 0.03 %). Stable stars, u >= 0.45.
For chi(Ibar, T/W, Qbar) (new_qur_chi.png) the top panels are an added-variable plot: for every test star, chi relative
to the two-input relation chi(Ibar, T/W) against Qbar relative to what Ibar and T/W predict for it (Qbar(Ibar, T/W)),
coloured by T/W; the line is what the new relation predicts for the same stars (bin medians). At fixed Ibar and T/W
the EOS moves Qbar by a fraction of a per cent, so slices in Ibar and T/W cannot show it.
With measurable inputs only (QURS_measurable.md, PHASE7 §25): rpc draws the pulse-profile axis ratio R_pc(C, sigma, Ibar)
like rpre (stars at C = 0.20, against sigma, relative to R_pc(C, sigma)); tw draws T/W(chi, Ibar, Qbar) like chi (added
variable: T/W relative to T/W(chi, Ibar) against Qbar relative to Qbar(chi, Ibar)). Default: rpre and chi.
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


def row_groups(lx, gap=0.01, width=0.06):
    """Group values of ln x: split where sorted neighbours are more than `gap` apart (the grid rows of a slice), and cut
    groups wider than `width` into equal parts. Returns a group label per value."""
    o = np.argsort(lx)
    s = lx[o]
    lab = np.concatenate([[0], np.cumsum(np.diff(s) > gap)])
    out = np.empty(len(s), int)
    n = 0
    for g in np.unique(lab):
        m = lab == g
        parts = max(1, int(np.ceil((s[m].max() - s[m].min()) / width)))
        sub = np.minimum(((s[m] - s[m].min()) / width).astype(int), parts - 1) if parts > 1 else np.zeros(m.sum(), int)
        out[m] = n + sub
        n += parts
    res = np.empty(len(lx), int)
    res[o] = out
    return res


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


SPECS = {
    "rpre": {"dep": "Rp_Re", "base": ("C", "TW"), "extra": "Ibar", "slice": ("C", 0.20, 0.004, "abs"),
             "fname": "new_qur_rpre", "ylim": 0.25,
             "title": "New QUR: R_p/R_e(C, Ī, T/W). Ī explains the EOS spread that compactness and T/W leave"},
    "chi": {"dep": "chi", "base": ("Ibar", "TW"), "extra": "Qbar", "slice": ("Ibar", 8.0, 0.02, "rel"),
            "added": True, "fname": "new_qur_chi", "ylim": 0.15,
            "title": "New QUR: χ(Ī, T/W, Q̄). The quadrupole explains the EOS spread that Ī and T/W leave"},
    "rpc": {"dep": "Rpc", "base": ("C", "sigma"), "extra": "Ibar", "slice": ("C", 0.20, 0.004, "abs"),
            "fname": "meas_qur_rpc", "ylim": 0.25,
            "title": "Measurable inputs: pulse-profile axis ratio R_pc(C, σ, Ī). Ī explains the EOS spread that C and σ leave"},
    "tw": {"dep": "TW", "base": ("chi", "Ibar"), "extra": "Qbar", "slice": ("Ibar", 8.0, 0.02, "rel"),
           "added": True, "fname": "meas_qur_tw", "ylim": 0.15,
           "title": "Measurable inputs: T/W(χ, Ī, Q̄). The quadrupole explains the EOS spread that χ and Ī leave"},
}
LABEL = {"Rp_Re": "R_p/R_e", "chi": "χ", "Ibar": "Ī", "TW": "T/W", "C": "C", "Qbar": "Q̄", "Rpc": "R_pc", "sigma": "σ"}


def draw(data, lny, base, spec, out):
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
    dep, b2, ex = spec["dep"], spec["base"], spec["extra"]
    sname, sval, swid, smode = spec["slice"]
    xname = [n for n in b2 if n != sname][0]
    ins = b2 + (ex,)
    names = (dep,) + ins
    tr = stars(data, lny, base, names, "train", "pqcd", max_rows=400_000)
    P3 = Polynomial(8).fit(np.column_stack([tr[n] for n in ins]), tr[dep])
    P2 = Polynomial(12).fit(np.column_stack([tr[n] for n in b2]), tr[dep])
    cmap = LinearSegmentedColormap.from_list("extra", [LIGHT, DARK])

    def in_band(te):
        v = np.exp(te[sname])
        return np.abs(v - sval) < swid if smode == "abs" else np.abs(np.log(v / sval)) < swid
    te0 = stars(data, lny, base, names, "test", "pqcd")
    norm = LogNorm(*np.quantile(np.exp(te0[ex][in_band(te0)]), [0.01, 0.99]))
    band_txt = f"{LABEL[sname]} = {sval:g} ± {swid:g}" if smode == "abs" else f"{LABEL[sname]} = {sval:g} ± {100 * swid:g} %"
    _Pex = []
    norm_cb = None
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), facecolor=SURFACE,
                             sharex=False if (spec.get("boxes") or spec.get("added")) else "col",
                             gridspec_kw={"height_ratios": [3, 1.3]})
    res = {"spec": {k: v for k, v in spec.items() if k != "title"}}
    for col, fam in enumerate(("pqcd", "eos106")):
        ax, rx = axes[0, col], axes[1, col]
        style(ax)
        style(rx)
        te = stars(data, lny, base, names, "test", fam)
        E, X, Y = np.exp(te[ex]), np.exp(te[xname]), np.exp(te[dep])
        band = in_band(te)
        o = np.argsort(E[band])[::-1]
        Y2 = np.exp(P2.predict(np.column_stack([te[n][band] for n in b2])))
        dev = 100 * (Y[band] / Y2 - 1)
        if spec.get("added"):
            Pex = _Pex[0] if _Pex else None
            if Pex is None:
                Pex = Polynomial(12).fit(np.column_stack([tr[n] for n in b2]), tr[ex])
                _Pex.append(Pex)
            Xb = np.column_stack([te[n] for n in b2])
            xd = 100 * np.expm1(te[ex] - Pex.predict(Xb))
            yd = 100 * np.expm1(te[dep] - P2.predict(Xb))
            pr = 100 * np.expm1(P3.predict(np.column_stack([te[n] for n in ins])) - P2.predict(Xb))
            nrm = LogNorm(*np.quantile(X, [0.01, 0.99]))
            sel = np.random.default_rng(1).choice(len(xd), min(len(xd), 25000), replace=False)
            sc = ax.scatter(xd[sel], yd[sel], c=X[sel], cmap=cmap, norm=nrm, s=3, lw=0, alpha=0.6)
            qx = np.quantile(xd, np.linspace(0.005, 0.995, 26))
            xm, ym, pm = [], [], []
            for lo_, hi_ in zip(qx[:-1], qx[1:]):
                m = (xd >= lo_) & (xd < hi_)
                if m.sum() > 50:
                    xm.append(np.median(xd[m]))
                    ym.append(np.median(yd[m]))
                    pm.append(np.median(pr[m]))
            ax.plot(xm, pm, color="#eb6834", lw=2.4, label="new relation (bin medians)", zorder=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground=SURFACE), pe.Normal()])
            ax.scatter(xm, ym, color=TEXT, s=16, zorder=5, label="RNS stars (bin medians)")
            cc = float(np.corrcoef(xd, yd)[0, 1])
            ax.text(0.99, 0.03, f"correlation {cc:+.3f}", transform=ax.transAxes, ha="right", fontsize=8, color=TEXT2)
            ax.set_xlabel(f"{LABEL[ex]} relative to {LABEL[ex]}({', '.join(LABEL[n] for n in b2)}) (%)", color=TEXT, fontsize=9)
            ax.axvline(0, color=TEXT2, lw=0.8)
            norm_cb = nrm
            res.setdefault("added", {})[fam] = {"corr": cc}
        elif spec.get("boxes"):
            # the extra member as the x axis, at fixed slice and fixed values of the other input (on the stars' manifold)
            bname, bvals, bwid = spec["boxes"]
            ramp = ["#9cc3ef", "#2a78d6", "#18508f"]
            B = np.exp(te[bname])[band]
            for bv, colr in zip(bvals, ramp):
                m = np.abs(np.log(B / bv)) < bwid
                if m.sum() < 20:
                    continue
                ax.scatter(E[band][m], dev[m], s=7, color=colr, lw=0, alpha=0.8)
                eg = np.geomspace(E[band][m].min(), E[band][m].max(), 120)
                vals = {sname: np.full(120, np.log(sval)), bname: np.full(120, np.log(bv)), ex: np.log(eg)}
                curve = P3.predict(np.column_stack([vals[n] for n in ins])) - P2.predict(np.column_stack([vals[n] for n in b2]))
                ax.plot(eg, 100 * np.expm1(curve), color=colr, lw=2.4,
                        path_effects=[pe.Stroke(linewidth=4, foreground=SURFACE), pe.Normal()],
                        label=f"{LABEL[bname]} = {bv:g} ± {100 * bwid:g} %  ({m.sum()} stars)")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0)))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(LABEL[ex], color=TEXT, fontsize=9)
            sc = None
        else:
            sc = ax.scatter(X[band][o], dev[o], c=E[band][o], cmap=cmap, norm=norm, s=6, lw=0)
        for q in ((0.1, 0.5, 0.9) if not (spec.get("boxes") or spec.get("added")) else ()):
            ev = float(np.quantile(E[band], q))
            near = band & (np.abs(np.log(E / ev)) < 0.03)
            if near.sum() < 20:
                continue
            # evaluate the relation only where stars with this value of the extra member exist: per group of stars in
            # ln x (one grid row at fixed C; see row_groups) holding at least 3 such stars, at the group's median slice
            # value and x (no curve between grid rows or outside the stars' range, where a polynomial in three inputs is
            # unconstrained)
            lx, ls_ = te[xname][near], te[sname][near]
            k = row_groups(lx)
            pts = [(np.median(ls_[k == b]), np.median(lx[k == b])) for b in np.unique(k) if (k == b).sum() >= 3]
            if len(pts) < 2:
                continue
            sv, xv = np.array(pts).T
            vals = {sname: sv, xname: xv, ex: np.full(len(xv), np.log(ev))}
            curve = P3.predict(np.column_stack([vals[n] for n in ins])) - P2.predict(np.column_stack([vals[n] for n in b2]))
            ax.plot(np.exp(xv), 100 * np.expm1(curve), color=cmap(norm(ev)), lw=2.2, marker="o", ms=3.5,
                    path_effects=[pe.Stroke(linewidth=4, foreground=SURFACE), pe.Normal()], label=f"{LABEL[ex]} = {ev:.3g}")
        ttl = f"all {FAM[fam]} test stars" if spec.get("added") else f"{FAM[fam]} test stars with {band_txt}"
        ax.set_title(ttl + ("" if fam == "pqcd" else " (relation fitted on pQCD)"), color=TEXT, fontsize=9.5, loc="left")
        ax.axhline(0, color=TEXT2, lw=0.8)
        two = f"{LABEL[dep]}({', '.join(LABEL[n] for n in b2)})"
        ax.set_ylabel(f"{LABEL[dep]} relative to {two} (%)", color=TEXT, fontsize=9)
        if spec.get("added"):
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        else:
            ax.legend(fontsize=8, frameon=False, loc="best", title=f"new relation at {LABEL[sname]} = {sval:g} and",
                      title_fontsize=8)
        r3 = np.expm1(P3.predict(np.column_stack([te[n] for n in ins])) - te[dep])
        r2 = np.expm1(P2.predict(np.column_stack([te[n] for n in b2])) - te[dep])
        sel = np.random.default_rng(0).choice(len(r3), min(len(r3), 30000), replace=False)
        rx.scatter(X[sel], 100 * r3[sel], c=(X[sel] if spec.get("added") else E[sel]), cmap=cmap,
                   norm=(norm_cb if spec.get("added") else norm), s=2, lw=0, alpha=0.6)
        rx.axhline(0, color=TEXT2, lw=0.8)
        rx.set_ylim(-spec["ylim"], spec["ylim"])
        rx.set_xlabel(LABEL[xname], color=TEXT, fontsize=9)
        rx.set_ylabel("relation − RNS (%)", color=TEXT, fontsize=8)
        s3 = (robust(r3 - np.median(r3)), float(np.median(r3)), float(np.quantile(np.abs(r3), 0.99)))
        s2 = robust(r2 - np.median(r2))
        rx.text(0.01, 0.97, f"all {FAM[fam]} test stars: robust {100 * s3[0]:.3f} %, offset {100 * s3[1]:+.3f} %, "
                f"P99 {100 * s3[2]:.2f} %\nwithout {LABEL[ex]}, {two}: robust {100 * s2:.2f} %",
                transform=rx.transAxes, va="top", fontsize=7.5, color=TEXT2,
                bbox={"facecolor": SURFACE, "alpha": 0.85, "edgecolor": "none", "pad": 1.5})
        res[fam] = {"robust": s3[0], "offset": s3[1], "p99": s3[2], "two_input_robust": s2, "band_stars": int(band.sum())}
        for x in ((ax, rx) if not (spec.get("boxes") or spec.get("added")) else (rx,)):
            x.set_xscale("log")
            x.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            x.xaxis.set_major_formatter(ScalarFormatter())
            x.xaxis.set_minor_formatter(NullFormatter())
    import matplotlib.cm as cm
    cb = fig.colorbar(sc if sc is not None else cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=(axes[0, :] if sc is not None else axes[1, :]).tolist(), pad=0.01, fraction=0.03)
    cb.set_label(LABEL[xname] if spec.get("added") else LABEL[ex], color=TEXT, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    lo_, hi_ = cb.mappable.norm.vmin, cb.mappable.norm.vmax
    nice = [v * 10.0 ** e for e in range(-4, 4) for v in (1, 1.5, 2, 3, 4, 5, 6, 7, 8)]
    ticks = [v for v in nice if lo_ <= v <= hi_]
    if len(ticks) > 7:
        ticks = ticks[::(len(ticks) + 6) // 7]
    cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(ScalarFormatter())
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    fig.suptitle(f"{spec['title']} ({100 * res['pqcd']['two_input_robust']:.2f} % → {100 * res['pqcd']['robust']:.3f} % in pQCD)",
                 color=TEXT, fontsize=10.5, x=0.01, ha="left")
    fig.savefig(out / f"{spec['fname']}.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--which", nargs="+", default=["rpre", "chi"], choices=list(SPECS))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    data, lny, base = load(a.frames, 0.45)
    if any(SPECS[w]["dep"] == "Rpc" or "Rpc" in SPECS[w]["base"] for w in a.which):
        from src.discovery.shape_relations import add_circ_logs
        add_circ_logs(lny, data)
    a.out.mkdir(parents=True, exist_ok=True)
    for w in a.which:
        res = draw(data, lny, base, SPECS[w], a.out)
        (a.out / f"{SPECS[w]['fname']}.json").write_text(json.dumps(res, indent=1))
        print(w, json.dumps({k: v for k, v in res.items() if k != "spec"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
