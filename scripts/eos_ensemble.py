"""The EOS ensembles behind the QURs: pressure and sound speed of every family, drawn from the RNS tables.

    # on iota (reads 3000 small text tables, a few seconds):
    python scripts/eos_ensemble.py extract --out eos_ensemble.npz
    # anywhere:
    python scripts/eos_ensemble.py plot --data eos_ensemble.npz --out DIR

Tables: RNS format (rows e [g/cm^3], p [dyn/cm^2], h [cm^2/s^2], n [cm^-3]), exactly the files RNS read:
  EOS/106        (1000, 200 rows)   generic piecewise-c_s^2 EOSs, no pQCD condition
  pqcd_v1        (1000, 709 rows)   our sampler: Hebeler et al. monotrope cEFT band to 1.1 n_s, c_s^2(mu) with 7
                                    segments, pQCD matched at mu = 2.6 GeV (X in [1/2, 2]), M_TOV >= 2.2
  pqcd_v2        (1000, 709 rows)   the same with Drischler et al. 2020 N3LO cEFT band (+-2 sigma)
c_s^2 is the secant dp/de between neighbouring rows, placed at the interval's geometric-mean density and joined
linearly in ln n (EOS/106 has only ~12 rows between 1 and 10 n_sat, so its curves are coarse there). M_TOV, R_TOV, n_c,TOV and the static M-R curve (x = e_c/e_TOV in [0.3, 1.3]) come from the frames.

Figures: eos_ensemble.png (per family: p(e) and c_s^2(n), 150 random EOSs, median and 5-95 % band, where the
centres of the maximum-mass stars lie), eos_compare.png (the three bands overlaid, M-R, the largest c_s^2 inside
the maximum-mass star).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

C2 = 2.99792458e10 ** 2
MEV_FM3 = 1.602176634e33          # erg/cm^3 per MeV/fm^3
NSAT = 0.16                        # fm^-3
FAMS = {"eos106": "EOS/106", "pqcd_v1": "pQCD v1", "pqcd_v2": "pQCD v2"}
DIRS = {"eos106": "106", "pqcd_v1": "pqcd_v1/tables", "pqcd_v2": "pqcd_v2/tables"}
NGRID = np.geomspace(0.05, 200.0, 500)   # n / n_sat


def read_table(path):
    rows = np.loadtxt(path, skiprows=1)
    e = rows[:, 0] * C2 / MEV_FM3
    p = rows[:, 1] / MEV_FM3
    n = rows[:, 3] * 1e-39 / NSAT
    return e, p, n


def on_grid(e, p, n):
    """e, p (log-interpolated) and the secant c_s^2 of the segment containing each grid density."""
    out = np.full((3, len(NGRID)), np.nan)
    inside = (NGRID >= n[0]) & (NGRID <= n[-1])
    ln = np.log(n)
    out[0, inside] = np.exp(np.interp(np.log(NGRID[inside]), ln, np.log(e)))
    out[1, inside] = np.exp(np.interp(np.log(NGRID[inside]), ln, np.log(np.maximum(p, 1e-30))))
    cs2 = np.diff(p) / np.diff(e)                      # secant of each row interval
    mid = 0.5 * (ln[1:] + ln[:-1])                      # at the interval's geometric-mean density
    out[2, inside] = np.interp(np.log(NGRID[inside]), mid, cs2)
    return out


def extract(a):
    import h5py
    with h5py.File(a.frames, "r") as f:
        ids = [s.decode() for s in f["eos_ids"][:]]
        feat = f["eos_features"][:]
        names = list(f["eos_features"].attrs["feature_names"])
        names = [s.decode() if isinstance(s, bytes) else s for s in names]
        ch = list(f.attrs["channel_names"])
        ch = [s.decode() if isinstance(s, bytes) else s for s in ch]
        static = f["frames"][:, [ch.index("M_over_MTOV"), ch.index("R_e_over_RTOV")], :, 0]
        vmask = f["valid_mask"][:, :, 0]
        x = f["x"][:]
    col = {k: names.index(k) for k in ("M_TOV", "R_TOV", "n_c_TOV_over_nsat", "R_1p4")}
    grid, fam, keep = [], [], []
    for i, eid in enumerate(ids):
        g, stem = eid.split("_", 1) if eid.startswith("eos106") else (eid[:7], eid[8:])
        e, p, n = read_table(Path(a.eos_root) / DIRS[g] / f"{stem}.rns")
        grid.append(on_grid(e, p, n))
        fam.append(g)
        keep.append(i)
    grid = np.array(grid, dtype=np.float32)
    M = np.where(vmask, static[:, 0] * feat[:, [col["M_TOV"]]], np.nan)
    R = np.where(vmask, static[:, 1] * feat[:, [col["R_TOV"]]], np.nan)
    np.savez_compressed(a.out, n=NGRID, e=grid[:, 0], p=grid[:, 1], cs2=grid[:, 2], family=np.array(fam),
                        ids=np.array(ids), M_TOV=feat[:, col["M_TOV"]], R_TOV=feat[:, col["R_TOV"]],
                        n_TOV=feat[:, col["n_c_TOV_over_nsat"]], R_1p4=feat[:, col["R_1p4"]],
                        x=x, M_static=M.astype(np.float32), R_static=R.astype(np.float32))
    print("wrote", a.out, grid.shape)


# reference palette (dataviz skill), light mode; the families keep the colours of the QUR plots
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
COLOR = {"pqcd_v1": SERIES[0], "pqcd_v2": SERIES[2], "eos106": SERIES[1]}
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plain_log(ax, axis="x"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def band(y, q=(5, 50, 95)):
    with np.errstate(all="ignore"):
        ok = np.isfinite(y).sum(0) >= 0.9 * len(y)
        lo, med, hi = np.nanpercentile(y, q, axis=0)
    return np.where(ok, lo, np.nan), np.where(ok, med, np.nan), np.where(ok, hi, np.nan)


def ensemble(D, out, n_show=150):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), facecolor=SURFACE)
    rng = np.random.default_rng(1)
    n = D["n"]
    for j, g in enumerate(FAMS):
        s = D["family"] == g
        c = COLOR[g]
        pick = rng.choice(np.flatnonzero(s), n_show, replace=False)
        nt = D["n_TOV"][s]
        nt_lo, nt_hi = np.percentile(nt, [5, 95])
        # pressure against energy density
        ax = axes[0, j]
        style(ax)
        for i in pick:
            ax.plot(D["e"][i], D["p"][i], color=c, lw=0.5, alpha=0.25)
        lo, med, hi = band(np.log(D["p"][s]))
        el = np.exp(np.nanmedian(np.log(D["e"][s]), axis=0))
        ax.plot(el, np.exp(med), color=TEXT, lw=1.6, label="median")
        ax.plot(el, np.exp(lo), color=TEXT, lw=0.9, ls="--", label="5–95 %")
        ax.plot(el, np.exp(hi), color=TEXT, lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 3e4)
        ax.set_ylim(1, 3e4)
        plain_log(ax, "x")
        plain_log(ax, "y")
        ax.set_xlabel("energy density ε (MeV fm⁻³)", color=TEXT, fontsize=9)
        if j == 0:
            ax.set_ylabel("pressure p (MeV fm⁻³)", color=TEXT, fontsize=9)
        ax.set_title(f"{FAMS[g]}: {s.sum()} EOSs, M_TOV {D['M_TOV'][s].min():.2f}–{D['M_TOV'][s].max():.2f} M☉",
                     color=TEXT, fontsize=10, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        # sound speed against density
        ax = axes[1, j]
        style(ax)
        ax.axvspan(nt_lo, nt_hi, color=GRID, alpha=0.8, lw=0, zorder=0)
        ax.text(np.sqrt(nt_lo * nt_hi), 1.02, "centres of the\nM_TOV stars (5–95 %)", ha="center", va="bottom",
                fontsize=7, color=TEXT2)
        for i in pick:
            ax.plot(n, D["cs2"][i], color=c, lw=0.5, alpha=0.25)
        lo, med, hi = band(D["cs2"][s])
        ax.plot(n, med, color=TEXT, lw=1.6)
        ax.plot(n, lo, color=TEXT, lw=0.9, ls="--")
        ax.plot(n, hi, color=TEXT, lw=0.9, ls="--")
        ax.axhline(1 / 3, color=TEXT2, lw=1, ls=":")
        ax.text(0.33, 1 / 3 + 0.015, "c_s² = 1/3", fontsize=7, color=TEXT2)
        if g == "eos106":
            ax.text(0.33, 0.86, "200 table rows,\n~12 of them\nbetween 1 and 10 n_sat", fontsize=7, color=TEXT2, va="top")
        else:
            ax.axvline(1.1, color=TEXT2, lw=0.8, ls="-.")
            ax.text(1.05, 0.86, "cEFT up to 1.1 n_sat", fontsize=7, color=TEXT2, ha="right", rotation=90, va="top")
        ax.set_xscale("log")
        ax.set_xlim(0.3, 60)
        ax.set_ylim(0, 1.15)
        plain_log(ax, "x")
        ax.set_xlabel("baryon density n / n_sat", color=TEXT, fontsize=9)
        if j == 0:
            ax.set_ylabel("sound speed squared c_s² (c²)", color=TEXT, fontsize=9)
    fig.suptitle("The EOS ensembles of the QUR study: 150 random EOSs per family (thin), median and 5–95 % (black)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "eos_ensemble.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def compare(D, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor=SURFACE)
    n = D["n"]
    handles = [Patch(color=COLOR[g], alpha=0.5, label=FAMS[g]) for g in FAMS]
    # (a) c_s^2 bands
    ax = axes[0]
    style(ax)
    for g in FAMS:
        s = D["family"] == g
        lo, med, hi = band(D["cs2"][s])
        ax.fill_between(n, lo, hi, color=COLOR[g], alpha=0.12, lw=0)
        ax.plot(n, lo, color=COLOR[g], lw=0.8, ls="--")
        ax.plot(n, hi, color=COLOR[g], lw=0.8, ls="--")
        ax.plot(n, med, color=COLOR[g], lw=1.8)
    ax.axhline(1 / 3, color=TEXT2, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 60)
    ax.set_ylim(0, 1.05)
    plain_log(ax)
    ax.set_xlabel("n / n_sat", color=TEXT, fontsize=9)
    ax.set_ylabel("c_s² (median, dashed 5 and 95 %)", color=TEXT, fontsize=9)
    ax.set_title("(a) sound speed", color=TEXT, fontsize=10, loc="left")
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper right")
    # (b) pressure bands
    ax = axes[1]
    style(ax)
    for g in FAMS:
        s = D["family"] == g
        lo, med, hi = band(np.log(D["p"][s]))
        ax.fill_between(n, np.exp(lo), np.exp(hi), color=COLOR[g], alpha=0.22, lw=0)
        ax.plot(n, np.exp(med), color=COLOR[g], lw=1.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 60)
    ax.set_ylim(0.3, 3e4)
    plain_log(ax)
    plain_log(ax, "y")
    ax.set_xlabel("n / n_sat", color=TEXT, fontsize=9)
    ax.set_ylabel("p (MeV fm⁻³)", color=TEXT, fontsize=9)
    ax.set_title("(b) pressure", color=TEXT, fontsize=10, loc="left")
    # (c) static M-R from the frames (stable branch, x <= 1)
    ax = axes[2]
    style(ax)
    rng = np.random.default_rng(2)
    st = D["x"] <= 1.0 + 1e-9
    for g in FAMS:
        for i in rng.choice(np.flatnonzero(D["family"] == g), 80, replace=False):
            ax.plot(D["R_static"][i, st], D["M_static"][i, st], color=COLOR[g], lw=0.6, alpha=0.4)
    ax.set_xlabel("R (km)", color=TEXT, fontsize=9)
    ax.set_ylabel("M (M☉)", color=TEXT, fontsize=9)
    ax.set_title("(c) static stars, 80 EOSs per family\n(grid: ε_c from 0.3 ε_TOV to ε_TOV)", color=TEXT,
                 fontsize=10, loc="left")
    # (d) the largest c_s^2 inside the maximum-mass star
    ax = axes[3]
    style(ax)
    bins = np.linspace(0, 1, 41)
    for g in FAMS:
        s = np.flatnonzero(D["family"] == g)
        inside = n[None, :] <= D["n_TOV"][s, None]
        peak = np.nanmax(np.where(inside & (n[None, :] >= 0.5), D["cs2"][s], np.nan), axis=1)
        ax.hist(peak, bins=bins, color=COLOR[g], histtype="step", lw=1.8,
                label=f"{FAMS[g]}: median {np.median(peak):.2f}")
        D.setdefault("peak", {})[g] = peak
    ax.axvline(1 / 3, color=TEXT2, lw=1, ls=":")
    ax.set_xlabel("largest c_s² inside the M_TOV star", color=TEXT, fontsize=9)
    ax.set_ylabel("EOSs", color=TEXT, fontsize=9)
    ax.set_title("(d) how stiff the cores get", color=TEXT, fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "eos_compare.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def summary(D):
    for g in FAMS:
        s = D["family"] == g
        pk = D["peak"][g]
        print(f"{FAMS[g]:8s} M_TOV {np.percentile(D['M_TOV'][s], [0, 50, 100]).round(2)}  "
              f"R_1.4 {np.nanpercentile(D['R_1p4'][s], [0, 50, 100]).round(2)}  "
              f"n_TOV {np.percentile(D['n_TOV'][s], [0, 50, 100]).round(2)}  "
              f"peak cs2 in star: median {np.median(pk):.2f}, >1/3 {np.mean(pk > 1/3):.2f}, "
              f"5-95 {np.percentile(pk, [5, 95]).round(2)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--eos-root", default="/mnt/rafast/miler/EOS")
    e.add_argument("--frames", default="/mnt/rafast/miler/rns_grid/datasets/frames_eos106rp_pqcdrp_64x32.h5")
    e.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract(a)
        return 0
    import matplotlib
    matplotlib.use("Agg")
    D = dict(np.load(a.data))
    a.out.mkdir(parents=True, exist_ok=True)
    ensemble(D, a.out)
    compare(D, a.out)
    summary(D)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
