"""Scaling with the number of training EOS (SCALING.md): collect the runs, fit power laws, plot.

    python -m src.eval.scaling ROOT [--out reports/scaling]

ROOT holds one directory per run, named N{n}_s{seed}[_tag], laid out as on Goethe
(slurm/goethe_scaling.sh, goethe_scaling_cpu.sh; N800_s* are Phase 6's M_z16 runs):

    results.json                         src.eval.capacity_sweep (held-out reconstruction, PCA-16)
    critical_decoder/summary.json        src.eval.critical_decoder (R etc. against Phase 5)
    search_deg12/search.json             src.discovery.search, control fitted on the run's N EOS
    search_deg12_ctlall/search.json      ... control fitted on all 800 train EOS (N800: = search_deg12)
    critical_pairs/critical_pairs.json   src.discovery.critical_pairs (optional)

Writes OUT/scaling.json (per-run metrics, power-law fits, extrapolations) and OUT/scaling.png.
Runs with a tag (e.g. N100_s0_e400, a diagnostic) are tabulated but not fitted.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

N_EXTRA = (1e4, 1e5, 1e6)
KEY_RELATIONS = {"chi(Ibar,TW)": ({"chi", "Ibar", "TW"}, "chi"),
                 "Ibar(C,chi)": ({"Ibar", "C", "chi"}, "Ibar"),
                 "M0_M(Ibar,C)": ({"M0_M", "Ibar", "C"}, "M0_M")}


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _region_stats(search: dict, reg: str) -> dict:
    r = search["regions"][reg]
    lat = np.array([c["latent_scatter"] for c in r["candidates"]])
    dat = np.array([c["data_scatter"] for c in r["candidates"]])
    ok = np.isfinite(lat) & np.isfinite(dat) & (dat > 0)
    q = np.quantile(lat[ok] / dat[ok], [0.16, 0.5, 0.84])
    return {"spearman": r["spearman_latent_vs_data"], "ratio_median": float(q[1]),
            "ratio_16": float(q[0]), "ratio_84": float(q[2]), "n": int(ok.sum())}


def _member(search: dict, members: set, name: str) -> dict:
    """Latent scatter of one member of a triple (at fixed the other two), and the model-free scatter
    if that member is the reported dependent."""
    for c in search["regions"]["2d"]["candidates"]:
        if set(c["subset"]) == members:
            i = c["subset"].index(name)
            return {"latent": c["latent_median_all"][i],
                    "data": c["data_scatter"] if c["dependent"] == name else None, "dependent": c["dependent"],
                    "dep_latent": c["latent_scatter"], "dep_data": c["data_scatter"],
                    "decoder_floor": search["regions"]["2d"]["floor"][name]}
    raise KeyError(members)


def _top_agreement(search: dict, ref: dict, k: int = 12) -> dict:
    """The run's latent scatter for the top-k triples of the reference (by reference latent score):
    median |ln(latent / reference latent)|, and the share of the reference top k in the run's top k."""
    rc = {tuple(c["subset"]): c for c in search["regions"]["2d"]["candidates"]}
    top = ref["regions"]["2d"]["candidates"][:k]
    d = [abs(math.log(rc[tuple(c["subset"])]["latent_scatter"] / c["latent_scatter"])) for c in top]
    mine = {tuple(c["subset"]) for c in search["regions"]["2d"]["candidates"][:k]}
    return {"median_abs_log_ratio": float(np.median(d)),
            "top_overlap": len(mine & {tuple(c["subset"]) for c in top}) / k}


def collect_run(d: Path, ref_search: dict | None) -> dict:
    m = re.fullmatch(r"N(\d+)_s(\d+)(_\w+)?", d.name)
    row = {"run": d.name, "n_train": int(m[1]), "seed": int(m[2]), "tag": (m[3] or "")[1:]}
    res = _load(d / "results.json")
    if res:
        r = res["results"]

        def agg(key, stat, fn):
            return float(fn([v[stat] for v in r[key]["rel"].values() if stat in v]))
        row.update(
            nmse_heldout=r["heldout"]["nmse"], nmse_pca_heldout=r["pca_heldout"]["nmse"],
            nmse_capacity=r["capacity"]["nmse"], nmse_train_refit=r["train_refit"]["nmse"],
            med_rel_heldout=agg("heldout", "median", np.median), rp99_heldout=agg("heldout", "rot_p99", np.max),
            static_abs_heldout=agg("heldout", "static_abs_max", np.max),
            med_rel_pca_heldout=agg("pca_heldout", "median", np.median),
            rel_heldout_per_channel={k: {"median": v["median"], "rot_p99": v.get("rot_p99")}
                                     for k, v in r["heldout"]["rel"].items()},
            train_seconds=res["train_seconds"], train_effective=res.get("train_effective"))
        assert res["n_train"] == row["n_train"], (d, res["n_train"])
    cd = _load(d / "critical_decoder" / "summary.json")
    if cd:
        row.update(R_err_median=cd["heldout"]["R"]["median_abs"], R_err_p95=cd["heldout"]["R"]["p95_abs"],
                   a2_err_median=cd["heldout"]["a2"]["median_abs"], jK_err_median=cd["heldout"]["j_Kep"]["median_abs"],
                   lines_complete=cd["heldout"]["line_complete"])
    for tag, sub in (("own", "search_deg12"), ("all", "search_deg12_ctlall")):
        s = _load(d / sub / "search.json")
        if s is None and tag == "all" and row["n_train"] == 800:
            s = _load(d / "search_deg12" / "search.json")      # the control is the same for N = 800
        if s is None:
            continue
        row[f"search_{tag}"] = {reg: _region_stats(s, reg) for reg in s["regions"]}
        if tag == "own":
            row["floor_2d"] = s["regions"]["2d"]["floor"]
            row["floor_kepler"] = s["regions"]["kepler"]["floor"]
            row["ctov_head_r2_test"] = s["ctov_head_r2_test"]
            row["relations"] = {k: _member(s, mem, name) for k, (mem, name) in KEY_RELATIONS.items()}
            if ref_search is not None:
                row["top12_vs_N800_s0"] = _top_agreement(s, ref_search)
        else:
            row["relations_data_all"] = {k: _member(s, mem, name)["data"] for k, (mem, name) in KEY_RELATIONS.items()}
            row["relations_dep_all"] = {k: {q: _member(s, mem, name)[q] for q in ("dependent", "dep_latent", "dep_data")}
                                        for k, (mem, name) in KEY_RELATIONS.items()}
    cp = _load(d / "critical_pairs" / "critical_pairs.json")
    if cp:
        y = np.asarray(cp["y"])
        i1 = int(np.argmin(abs(y - 1.0)))
        row["critical_pairs"] = {"R_latent": cp["R"]["latent"], "R_rns": cp["R"]["rns"],
                                 "M_y1_latent": cp["M_at_y"]["latent"][i1], "M_y1_rns": cp["M_at_y"]["rns"][i1],
                                 "jK_at_C_latent": cp["jK_at_C_TOV"]["latent"], "jK_at_C_rns": cp["jK_at_C_TOV"]["rns"]}
    return row


def fit_power(N, y) -> dict:
    """ln y = ln a - b ln N by least squares; b's standard error from the residuals."""
    N, y = np.asarray(N, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    X = np.column_stack([np.ones(ok.sum()), np.log(N[ok])])
    coef, *_ = np.linalg.lstsq(X, np.log(y[ok]), rcond=None)
    r = np.log(y[ok]) - X @ coef
    dof = max(ok.sum() - 2, 1)
    cov = np.linalg.inv(X.T @ X) * (r @ r) / dof
    return {"a": float(math.exp(coef[0])), "b": float(-coef[1]), "b_err": float(math.sqrt(cov[1, 1])),
            "rms_log_resid": float(np.sqrt(np.mean(r**2))),
            "extrapolated": {f"{n:.0e}": float(math.exp(coef[0]) * n ** coef[1]) for n in N_EXTRA}}


def fit_floor(N, y, bs=np.linspace(0.05, 3.0, 300)) -> dict:
    """y = c + a N^-b with c, a >= 0 (b on a grid, (c, a) by non-negative least squares in relative
    error). With few distinct N the floor c is constrained only if the curve visibly bends."""
    from scipy.optimize import nnls
    N, y = np.asarray(N, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    N, y = N[ok], y[ok]
    best = None
    for b in bs:
        A = np.column_stack([np.ones_like(N), N ** -b]) / y[:, None]
        (c, a), rn = nnls(A, np.ones_like(y))
        if best is None or rn < best[0]:
            best = (rn, b, c, a)
    rn, b, c, a = best
    return {"c": float(c), "a": float(a), "b": float(b), "rms_rel_resid": float(rn / math.sqrt(len(y))),
            "extrapolated": {f"{n:.0e}": float(c + a * n ** -b) for n in N_EXTRA}}


def _series(rows, get):
    N, y = [], []
    for r in rows:
        try:
            v = get(r)
        except (KeyError, TypeError):
            continue
        if v is not None and np.isfinite(v):
            N.append(r["n_train"]), y.append(float(v))
    return np.array(N), np.array(y)


METRICS = {
    # name: (getter, description)
    "nmse_heldout": (lambda r: r["nmse_heldout"], "held-out nMSE (Phase 6), test EOS"),
    "med_rel_heldout": (lambda r: r["med_rel_heldout"], "median over channels of the median relative error"),
    "rp99_heldout": (lambda r: r["rp99_heldout"], "worst channel's p99 relative error, rotating stars"),
    "static_abs_heldout": (lambda r: r["static_abs_heldout"], "static row, largest absolute error"),
    "nmse_pca_heldout": (lambda r: r["nmse_pca_heldout"], "PCA-16 on the same N EOS, held-out nMSE"),
    "nmse_capacity": (lambda r: r["nmse_capacity"], "train EOS, learned codes (fit)"),
    "R_err_median": (lambda r: r["R_err_median"], "decoder critical line: median |R - R_RNS|"),
    "floor_TW": (lambda r: r["floor_2d"]["TW"], "decoder floor of ln T/W, 2-D domain"),
    "floor_chi": (lambda r: r["floor_2d"]["chi"], "decoder floor of ln chi"),
    "floor_Ibar": (lambda r: r["floor_2d"]["Ibar"], "decoder floor of ln Ibar"),
    "floor_C": (lambda r: r["floor_2d"]["C"], "decoder floor of ln C (includes the C_TOV head)"),
    "floor_M": (lambda r: r["floor_2d"]["M"], "decoder floor of ln M/M_TOV"),
    "floor_median": (lambda r: float(np.median(list(r["floor_2d"].values()))), "median decoder floor over observables"),
    "ctov_head_1mR2": (lambda r: 1 - r["ctov_head_r2_test"], "1 - R^2 of the C_TOV(z) head on test EOS"),
    "spearman_def_2d_own": (lambda r: 1 - r["search_own"]["2d"]["spearman"], "1 - Spearman, triples, own control"),
    "spearman_def_2d_all": (lambda r: 1 - r["search_all"]["2d"]["spearman"], "1 - Spearman, triples, 800-EOS control"),
    "spearman_def_kep_all": (lambda r: 1 - r["search_all"]["kepler"]["spearman"], "1 - Spearman, Kepler pairs, 800-EOS control"),
    "ratio_2d_all": (lambda r: r["search_all"]["2d"]["ratio_median"], "latent / model-free (800 EOS), triples, median"),
    "ratio_kep_all": (lambda r: r["search_all"]["kepler"]["ratio_median"], "latent / model-free (800 EOS), Kepler, median"),
    "top12_dev": (lambda r: r["top12_vs_N800_s0"]["median_abs_log_ratio"], "top-12 triples: median |ln latent(N)/latent(800)|"),
    "chi_Ibar_TW": (lambda r: r["relations"]["chi(Ibar,TW)"]["latent"], "latent scatter of chi at fixed (Ibar, T/W)"),
    "Ibar_C_chi": (lambda r: r["relations"]["Ibar(C,chi)"]["latent"], "latent scatter of Ibar at fixed (C, chi)"),
}
FIT = ("nmse_heldout", "med_rel_heldout", "rp99_heldout", "static_abs_heldout", "nmse_pca_heldout", "R_err_median",
       "floor_TW", "floor_chi", "floor_Ibar", "floor_C", "floor_M", "floor_median", "ctov_head_1mR2",
       "spearman_def_2d_all", "spearman_def_kep_all", "top12_dev")


def summarize(rows: list[dict]) -> dict:
    main = [r for r in rows if not r["tag"]]
    out = {}
    for name, (get, desc) in METRICS.items():
        N, y = _series(main, get)
        if len(set(N[y > 0].tolist())) < 2:
            continue
        per_n = {int(n): {"mean": float(np.mean(y[N == n])), "min": float(y[N == n].min()),
                          "max": float(y[N == n].max()), "k": int((N == n).sum())} for n in sorted(set(N.tolist()))}
        e = {"description": desc, "per_n": per_n}
        if name in FIT:
            e["power"] = fit_power(N, y)
            hi = (N >= 400) & (y > 0)
            e["power_400_800"] = fit_power(N[hi], y[hi]) if len(set(N[hi].tolist())) == 2 else None
            e["floor_fit"] = fit_floor(N, y)
        out[name] = e
    return out


def plot(rows: list[dict], fits: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    main = [r for r in rows if not r["tag"]]
    Nx = np.geomspace(40, 1.2e6, 50)

    def series(ax, name, color, label, extrap=True):
        N, y = _series(main, METRICS[name][0])
        ax.plot(N, y, "o", ms=5, mfc=color, mec="#fcfcfb", mew=1.0, color=color, label=label, zorder=3)
        ns = sorted(set(N.tolist()))
        ax.plot(ns, [y[N == n].mean() for n in ns], "-", lw=1.5, color=color, zorder=2)
        f = fits.get(name, {})
        if extrap and "power" in f:
            p = f["power"]
            ax.plot(Nx[Nx >= 800], p["a"] * Nx[Nx >= 800] ** -p["b"], ":", lw=1.5, color=color, zorder=1)
        if extrap and "floor_fit" in f:
            q = f["floor_fit"]
            ax.plot(Nx[Nx >= 800], q["c"] + q["a"] * Nx[Nx >= 800] ** -q["b"], "--", lw=1.0, color=color, alpha=0.7,
                    zorder=1)

    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for ax in axs.flat:
        ax.set_xscale("log")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.axvspan(800, 1.2e6, color=GRID, alpha=0.35, lw=0)
        ax.set_xlim(40, 1.2e6)
        ax.set_xlabel("training EOS, N")

    a = axs[0, 0]
    series(a, "nmse_heldout", S1, "network z = 16")
    series(a, "nmse_pca_heldout", S2, "PCA-16")
    a.set(yscale="log", ylabel="held-out nMSE", title="Reconstruction, test EOS (Phase 6)")
    a.legend(loc="upper right")

    a = axs[0, 1]
    series(a, "med_rel_heldout", S1, "median rel. error")
    series(a, "rp99_heldout", S2, "worst-channel p99, rotating")
    series(a, "static_abs_heldout", S3, "static row, max abs")
    a.set(yscale="log", ylabel="error", title="Reconstruction errors (physical units)")
    a.legend(loc="upper right")

    a = axs[0, 2]
    series(a, "floor_TW", S1, "ln T/W (worst)")
    series(a, "floor_Ibar", S2, "ln Ī")
    series(a, "floor_chi", S3, "ln χ")
    a.set(yscale="log", ylabel="RMS error of ln y (test stars)", title="Decoder floor of the score")
    a.legend(loc="upper right")

    a = axs[1, 0]
    for name, color, label in (("spearman_def_2d_all", S1, "triples (118)"),
                               ("spearman_def_kep_all", S2, "Kepler pairs (45)")):
        series(a, name, color, label, extrap=False)
    a.set(yscale="log", ylabel="1 − Spearman ρ", title="Ranking: latent vs model-free (800 EOS)")
    a.legend(loc="upper right")

    a = axs[1, 1]
    for name, color, label in (("ratio_2d_all", S1, "triples"), ("ratio_kep_all", S2, "Kepler pairs")):
        series(a, name, color, label, extrap=False)
    a.axhline(1.0, color=INK2, lw=0.8)
    a.set(ylabel="latent / model-free scatter, median", title="Size: latent vs model-free (800 EOS)")
    a.legend(loc="upper right")

    a = axs[1, 2]
    for name, color, label, ref in (("chi_Ibar_TW", S1, "χ at fixed (Ī, T/W)", "chi(Ibar,TW)"),
                                    ("Ibar_C_chi", S2, "Ī at fixed (C, χ)", "Ibar(C,chi)")):
        series(a, name, color, label, extrap=False)
        d = [r["relations_data_all"][ref] for r in main if r.get("relations_data_all", {}).get(ref)]
        if d:
            a.axhline(np.mean(d), color=color, lw=0.8, ls="-.")
    a.set(yscale="log", ylabel="relative scatter (latent)", title="Key relations (dash-dot: model-free, 800)")
    a.legend(loc="center right")

    fig.text(0.5, 0.005, "points: runs (seeds); line: mean per N; dotted: power law, dashed: power law + floor, "
             "extrapolated (shaded: N > 800)", ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out / "scaling.png", dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/scaling"))
    a = ap.parse_args(argv)
    dirs = sorted((d for d in a.root.iterdir() if d.is_dir() and re.fullmatch(r"N\d+_s\d+(_\w+)?", d.name)),
                  key=lambda d: (int(re.match(r"N(\d+)", d.name)[1]), d.name))
    ref = _load(a.root / "N800_s0" / "search_deg12" / "search.json")
    rows = [collect_run(d, ref) for d in dirs]
    fits = summarize(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "scaling.json").write_text(json.dumps({"runs": rows, "fits": fits}, indent=1))
    plot(rows, fits, a.out)
    hdr = ("run", "nmse_heldout", "med_rel_heldout", "rp99_heldout", "R_err_median")
    print(" ".join(f"{h:>15s}" for h in hdr))
    for r in rows:
        print(" ".join(f"{r.get(h, float('nan')):>15.3e}" if h != "run" else f"{r[h]:>15s}" for h in hdr))
    for name, e in fits.items():
        if "power" in e:
            p, q = e["power"], e["floor_fit"]
            print(f"{name:22s} b = {p['b']:.2f} ± {p['b_err']:.2f}  1e6: {p['extrapolated']['1e+06']:.2e} "
                  f"| floor fit c = {q['c']:.2e} b = {q['b']:.2f}  1e6: {q['extrapolated']['1e+06']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
