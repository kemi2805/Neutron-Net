"""Scaling with the number of training EOS (SCALING.md): collect the runs, fit power laws, plot.

    python -m src.eval.scaling ROOT [--out reports/scaling]

ROOT holds one directory per run, named N{n}_s{seed}[_tag], laid out as on Goethe
(slurm/goethe_scaling.sh, goethe_scaling_cpu.sh; N800_s* are Phase 6's M_z16 runs):

    results.json                         src.eval.capacity_sweep (held-out reconstruction, PCA-16)
    critical_decoder/summary.json        src.eval.critical_decoder (R etc. against Phase 5)
    search_deg12/search.json             src.discovery.search, control fitted on the run's N EOS
    search_deg12_ctlall/search.json      ... control fitted on all 800 train EOS (N800: = search_deg12)
    critical_pairs/critical_pairs.json   src.discovery.critical_pairs (optional)
    breaking/breaking_maps.npz           src.discovery.breaking on N800_s0's top triples (optional):
                                         latent / model-free at the slow-rotation edge vs the interior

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


CTOV_OBS = {"C", "sigma"}   # observables that need C_TOV, i.e. the latent world's head ln C_TOV(z)
U_EDGE, U_INNER = 0.2, (0.3, 0.95)   # first rotating row; interior rows (as in PHASE7.md section 9)


def edge_split(maps) -> dict:
    """Latent and model-free (degree 12) scatter maps of src.discovery.breaking, split into the first
    rotating row u = 0.2 and the interior 0.3 <= u <= 0.95: median over the nodes of each map."""
    u = np.asarray(maps["_u"])
    rows = {"edge": np.isclose(u, U_EDGE), "inner": (u >= U_INNER[0] - 1e-9) & (u <= U_INNER[1] + 1e-9)}
    out = {}
    for k in maps.keys():
        if k.startswith("_"):
            continue
        lat, dat = np.asarray(maps[k][0]), np.asarray(maps[k][2])
        e = {"no_ctov": not any(o in k.replace("(", ",").replace(")", "").split(",") for o in CTOV_OBS)}
        for w, m in rows.items():
            e[f"{w}_latent"] = float(np.nanmedian(lat[:, m]))
            e[f"{w}_data"] = float(np.nanmedian(dat[:, m]))
            e[f"{w}_ratio"] = e[f"{w}_latent"] / e[f"{w}_data"]
        out[k] = e
    return out


def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1]) if ok.sum() > 2 else float("nan")


def _region_stats(search: dict, reg: str, no_ctov: bool = False) -> dict:
    """Spearman latent vs model-free and the latent / model-free ratio (median, 16-84 %) over the
    candidates of a region; no_ctov: only candidates without C or sigma (independent of the C_TOV head)."""
    cands = [c for c in search["regions"][reg]["candidates"] if not (no_ctov and CTOV_OBS & set(c["subset"]))]
    lat = np.array([c["latent_scatter"] for c in cands])
    dat = np.array([c["data_scatter"] for c in cands])
    ok = np.isfinite(lat) & np.isfinite(dat) & (dat > 0)
    q = np.quantile(lat[ok] / dat[ok], [0.16, 0.5, 0.84])
    return {"spearman": _spearman(lat, dat), "ratio_median": float(q[1]),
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


def _top_agreement(search: dict, ref: dict, k: int = 12, no_ctov: bool = False) -> dict:
    """The run's latent scores against the reference run's (N800_s0), triples: Spearman over all
    candidates, median |ln(latent / reference latent)| over the reference top k, and the share of
    the reference top k in the run's top k. no_ctov: candidates without C or sigma only."""
    keep = lambda c: not (no_ctov and CTOV_OBS & set(c["subset"]))
    mine = [c for c in search["regions"]["2d"]["candidates"] if keep(c)]
    refc = [c for c in ref["regions"]["2d"]["candidates"] if keep(c)]
    rc = {tuple(c["subset"]): c for c in mine}
    top = refc[:k]
    d = [abs(math.log(rc[tuple(c["subset"])]["latent_scatter"] / c["latent_scatter"])) for c in top]
    return {"median_abs_log_ratio": float(np.median(d)),
            "top_overlap": len({tuple(c["subset"]) for c in mine[:k]} & {tuple(c["subset"]) for c in top}) / k,
            "spearman_vs_ref": _spearman([rc[tuple(c["subset"])]["latent_scatter"] for c in refc],
                                         [c["latent_scatter"] for c in refc])}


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
        row[f"search_{tag}_noctov"] = {reg: _region_stats(s, reg, True) for reg in ("2d", "kepler")}
        if tag == "own":
            row["floor_2d"] = s["regions"]["2d"]["floor"]
            row["floor_kepler"] = s["regions"]["kepler"]["floor"]
            row["ctov_head_r2_test"] = s["ctov_head_r2_test"]
            row["relations"] = {k: _member(s, mem, name) for k, (mem, name) in KEY_RELATIONS.items()}
            if ref_search is not None:
                row["top12_vs_N800_s0"] = _top_agreement(s, ref_search)
                row["top12_vs_N800_s0_noctov"] = _top_agreement(s, ref_search, no_ctov=True)
        else:
            row["relations_data_all"] = {k: _member(s, mem, name)["data"] for k, (mem, name) in KEY_RELATIONS.items()}
            row["relations_dep_all"] = {k: {q: _member(s, mem, name)[q] for q in ("dependent", "dep_latent", "dep_data")}
                                        for k, (mem, name) in KEY_RELATIONS.items()}
    own, full = _load(d / "search_deg12" / "search.json"), _load(d / "search_deg12_ctlall" / "search.json")
    if own is not None and full is not None:
        # the model-free control fitted on the run's N EOS against the one fitted on all 800 (same
        # candidates, dependents and test stars): how many EOS the regression route needs
        row["modelfree_N_vs_800"] = {}
        for reg in ("2d", "kepler"):
            fc = {(tuple(c["subset"]), c["dependent"]): c["data_scatter"] for c in full["regions"][reg]["candidates"]}
            for no_c in (False, True):
                rr = [c["data_scatter"] / fc[(tuple(c["subset"]), c["dependent"])]
                      for c in own["regions"][reg]["candidates"]
                      if (tuple(c["subset"]), c["dependent"]) in fc and not (no_c and CTOV_OBS & set(c["subset"]))]
                q = np.quantile(rr, [0.16, 0.5, 0.84, 0.95])
                row["modelfree_N_vs_800"][reg + ("_noctov" if no_c else "")] = {
                    "median": float(q[1]), "q16": float(q[0]), "q84": float(q[2]), "q95": float(q[3]), "max": float(max(rr))}
    cp = _load(d / "critical_pairs" / "critical_pairs.json")
    if cp:
        y = np.asarray(cp["y"])
        i1 = int(np.argmin(abs(y - 1.0)))
        ratio = lambda q: float(np.median(np.asarray(cp[q]["latent"])[y >= 0.25] / np.asarray(cp[q]["rns"])[y >= 0.25]))
        # M_crit/M_TOV at y = 1 is R by construction; R_p/R_e at y = 1 and the ratios along the line add to it
        row["critical_pairs"] = {"R_latent": cp["R"]["latent"], "R_rns": cp["R"]["rns"], "n_ok": cp["n_ok"],
                                 "Rp_y1_latent": cp["Rp_at_y"]["latent"][i1], "Rp_y1_rns": cp["Rp_at_y"]["rns"][i1],
                                 "M_line_ratio": ratio("M_at_y"), "Rp_line_ratio": ratio("Rp_at_y"),
                                 "jK_at_C_latent": cp["jK_at_C_TOV"]["latent"], "jK_at_C_rns": cp["jK_at_C_TOV"]["rns"]}
    bm = d / "breaking" / "breaking_maps.npz"
    if bm.exists():
        with np.load(bm) as z:
            row["edge"] = edge_split(z)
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
    "nmse_gap": (lambda r: r["nmse_heldout"] - r["nmse_capacity"], "generalisation gap: held-out minus train-fit nMSE"),
    "nmse_train_refit": (lambda r: r["nmse_train_refit"], "train EOS, codes re-fitted from z = 0"),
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
    "spearman_def_2d_noctov": (lambda r: 1 - r["search_all_noctov"]["2d"]["spearman"],
                               "1 - Spearman, triples without C/sigma, 800-EOS control"),
    "spearman_def_kep_noctov": (lambda r: 1 - r["search_all_noctov"]["kepler"]["spearman"],
                                "1 - Spearman, Kepler pairs without C/sigma, 800-EOS control"),
    "ratio_2d_noctov": (lambda r: r["search_all_noctov"]["2d"]["ratio_median"],
                        "latent / model-free (800 EOS), triples without C/sigma, median"),
    "ratio_kep_noctov": (lambda r: r["search_all_noctov"]["kepler"]["ratio_median"],
                         "latent / model-free (800 EOS), Kepler pairs without C/sigma, median"),
    "mf_excess_2d": (lambda r: r["modelfree_N_vs_800"]["2d"]["median"] - 1,
                     "model-free control fitted on N EOS: median excess scatter over the 800-EOS fit, triples"),
    "mf_excess_2d_q95": (lambda r: r["modelfree_N_vs_800"]["2d"]["q95"] - 1, "... 95th percentile over triples"),
    "ratio_2d_all": (lambda r: r["search_all"]["2d"]["ratio_median"], "latent / model-free (800 EOS), triples, median"),
    "ratio_kep_all": (lambda r: r["search_all"]["kepler"]["ratio_median"], "latent / model-free (800 EOS), Kepler, median"),
    "top12_dev": (lambda r: r["top12_vs_N800_s0"]["median_abs_log_ratio"], "top-12 triples: median |ln latent(N)/latent(800)|"),
    "top12_dev_noctov": (lambda r: r["top12_vs_N800_s0_noctov"]["median_abs_log_ratio"],
                         "top-12 triples without C/sigma: median |ln latent(N)/latent(800, s0)|"),
    "spearman_def_vs800_noctov": (lambda r: 1 - r["top12_vs_N800_s0_noctov"]["spearman_vs_ref"],
                                  "1 - Spearman of latent(N) vs latent(800, s0), triples without C/sigma"),
    "R_scatter_ratio": (lambda r: r["critical_pairs"]["R_latent"] / r["critical_pairs"]["R_rns"],
                        "population scatter of R = M_crit(y=1)/M_TOV: latent / RNS lines"),
    "chi_Ibar_TW": (lambda r: r["relations"]["chi(Ibar,TW)"]["latent"], "latent scatter of chi at fixed (Ibar, T/W)"),
    "edge_ratio_chi": (lambda r: r["edge"]["chi(Ibar,TW)"]["edge_ratio"],
                       "chi(Ibar, T/W), latent / model-free at the slow-rotation edge u = 0.2"),
    "inner_ratio_chi": (lambda r: r["edge"]["chi(Ibar,TW)"]["inner_ratio"],
                        "chi(Ibar, T/W), latent / model-free in the interior 0.3 <= u <= 0.95"),
    "ratio_chi_all": (lambda r: r["relations_dep_all"]["chi(Ibar,TW)"]["dep_latent"] / r["relations_dep_all"]["chi(Ibar,TW)"]["dep_data"],
                      "chi(Ibar, T/W), latent / model-free over the whole 2-D domain (search)"),
    "edge_latent_chi": (lambda r: r["edge"]["chi(Ibar,TW)"]["edge_latent"],
                        "chi(Ibar, T/W), latent scatter at u = 0.2 (median over x)"),
    "edge_data_chi": (lambda r: r["edge"]["chi(Ibar,TW)"]["edge_data"],
                      "chi(Ibar, T/W), model-free (degree 12) spread at u = 0.2"),
    "Ibar_C_chi": (lambda r: r["relations"]["Ibar(C,chi)"]["latent"], "latent scatter of Ibar at fixed (C, chi)"),
}
FIT = ("nmse_heldout", "nmse_capacity", "nmse_gap", "med_rel_heldout", "rp99_heldout", "static_abs_heldout", "nmse_pca_heldout", "R_err_median",
       "floor_TW", "floor_chi", "floor_Ibar", "floor_C", "floor_M", "floor_median", "ctov_head_1mR2",
       "spearman_def_2d_all", "spearman_def_kep_all", "spearman_def_2d_noctov", "spearman_def_kep_noctov",
       "top12_dev", "top12_dev_noctov", "spearman_def_vs800_noctov", "mf_excess_2d", "mf_excess_2d_q95",
       "edge_ratio_chi", "inner_ratio_chi", "edge_latent_chi")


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
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": BG,
                         "axes.facecolor": BG, "savefig.facecolor": BG})
    main = [r for r in rows if not r["tag"]]
    Nx = np.geomspace(800, 1.2e6, 40)

    def series(ax, get, color, label, fit=None, ls_fit=":"):
        N, y = _series(main, get if callable(get) else METRICS[get][0])
        if not len(N):
            return
        ax.plot(N, y, "o", ms=5, mfc=color, mec=BG, mew=1.0, label=label, zorder=3)
        ns = sorted(set(N.tolist()))
        ax.plot(ns, [y[N == n].mean() for n in ns], "-", lw=1.5, color=color, zorder=2)
        f = fits.get(fit or "", {})
        if "power" in f and ls_fit == ":":
            ax.plot(Nx, f["power"]["a"] * Nx ** -f["power"]["b"], ":", lw=1.5, color=color, zorder=1)
        if "floor_fit" in f and ls_fit == "--":
            q = f["floor_fit"]
            ax.plot(Nx, q["c"] + q["a"] * Nx ** -q["b"], "--", lw=1.2, color=color, zorder=1)

    fig, axs = plt.subplots(3, 3, figsize=(12.5, 10.5))
    for ax in axs.flat:
        ax.set_xscale("log")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlim(40, 1.2e6)
        ax.set_xlabel("training EOS, N")

    for ax in axs[0]:
        ax.axvspan(800, 1.2e6, color=GRID, alpha=0.35, lw=0)
    a = axs[0, 0]
    series(a, "nmse_heldout", S1, "held-out (test EOS)")
    series(a, "nmse_capacity", S2, "fit (train EOS)", "nmse_capacity")
    series(a, "nmse_gap", S3, "gap = held-out − fit", "nmse_gap")
    a.set(yscale="log", ylim=(1e-9, 1e-4), ylabel="nMSE (normalised channels)",
          title="Reconstruction: fit and generalisation")
    a.legend(loc="lower right")

    a = axs[0, 1]
    series(a, "med_rel_heldout", S1, "median rel. error", "med_rel_heldout", "--")
    series(a, "rp99_heldout", S2, "worst-channel p99, rotating", "rp99_heldout", "--")
    series(a, "static_abs_heldout", S3, "static row, max abs", "static_abs_heldout", "--")
    a.set(yscale="log", ylabel="relative error (static row: absolute)", title="Reconstruction errors, held-out stars")
    a.legend(loc="upper right")

    a = axs[0, 2]
    series(a, "floor_TW", S1, "ln T/W (worst)", "floor_TW", "--")
    series(a, "floor_Ibar", S2, "ln Ī", "floor_Ibar", "--")
    series(a, "floor_chi", S3, "ln χ", "floor_chi", "--")
    a.set(yscale="log", ylabel="RMS error of ln y, test stars", title="Decoder floor of the score")
    a.legend(loc="upper right")

    a = axs[1, 0]
    series(a, "spearman_def_2d_all", S1, "latent vs model-free, all 118 triples")
    series(a, "spearman_def_2d_noctov", S2, "latent vs model-free, 55 without C, σ")
    series(a, "spearman_def_vs800_noctov", S3, "latent(N) vs latent(800), without C, σ")
    a.set(yscale="log", ylim=(1e-4, 5), ylabel="1 − Spearman ρ", title="Ranking of the triples")
    a.legend(loc="upper right")

    a = axs[1, 1]
    series(a, "ratio_2d_all", S1, "triples, all")
    series(a, "ratio_2d_noctov", S2, "triples without C, σ")
    series(a, "ratio_kep_noctov", S3, "Kepler pairs without C, σ")
    a.axhline(1.0, color=INK2, lw=0.8)
    a.set(ylabel="latent / model-free (800 EOS), median", title="Size of the latent score")
    a.legend(loc="upper right")

    a = axs[1, 2]
    series(a, "edge_ratio_chi", S1, "first rotating row, u = 0.2")
    series(a, "ratio_chi_all", S2, "whole 2-D domain")
    series(a, "inner_ratio_chi", S3, "interior, 0.3 ≤ u ≤ 0.95")
    a.axhline(1.0, color=INK2, lw=0.8)
    a.set(yscale="log", ylim=(0.8, 30), ylabel="latent / model-free (degree 12, 800 EOS)",
          title="χ(Ī, T/W): the excess sits at slow rotation")
    a.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    a.legend(loc="upper right")

    a = axs[2, 0]
    series(a, "ctov_head_1mR2", S1, "C_TOV(z) head, 1 − R² (test)")
    series(a, "floor_C", S2, "floor of ln C")
    a.set(yscale="log", ylabel="", title="Compactness needs a head ln C_TOV(z)")
    a.legend(loc="upper right")

    a = axs[2, 1]
    series(a, lambda r: r["modelfree_N_vs_800"]["2d"]["median"], S1, "median over triples")
    series(a, lambda r: r["modelfree_N_vs_800"]["2d"]["q95"], S2, "95th percentile")
    series(a, lambda r: r["modelfree_N_vs_800"]["2d"]["max"], S3, "maximum")
    a.axhline(1.0, color=INK2, lw=0.8)
    a.set(ylabel="model-free scatter, N-EOS / 800-EOS fit", title="The model-free control needs few EOS")
    a.legend(loc="upper right")

    a = axs[2, 2]
    series(a, lambda r: r["critical_pairs"]["R_latent"] / r["critical_pairs"]["R_rns"], S1, "R = M_crit(y=1)/M_TOV")
    series(a, lambda r: r["critical_pairs"]["Rp_y1_latent"] / r["critical_pairs"]["Rp_y1_rns"], S2, "R_p/R_e at y = 1")
    series(a, lambda r: r["critical_pairs"]["jK_at_C_latent"] / r["critical_pairs"]["jK_at_C_rns"], S3, "j_Kep at fixed C_TOV")
    a.axhline(1.0, color=INK2, lw=0.8)
    a.set(ylabel="population scatter, latent / RNS lines", title="Critical line (finite differences)")
    a.legend(loc="upper left")

    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    for a in list(axs[1]) + list(axs[2]):                    # no extrapolation drawn: measured range only
        a.set_xlim(40, 1000)
        a.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 800]))
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_locator(NullLocator())
    fig.text(0.5, 0.004, "points: runs (seeds); solid: mean per N; top row: dotted = power law, dashed = power law + constant, "
             "extrapolated past N = 800 (shaded) at fixed model size and optimiser steps", ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(out / "scaling.png", dpi=140)
    plt.close(fig)


def _fmt(v, f="{:.2g}"):
    return "—" if v is None or not np.isfinite(v) else f.format(v)


def markdown(fits: dict, rows: list[dict]) -> str:
    """Per-N table (mean over seeds, min–max in brackets when there are several) and the fits."""
    ns = sorted({r["n_train"] for r in rows if not r["tag"]})

    def cell(name, f="{:.2g}"):
        out = []
        for n in ns:
            e = fits.get(name, {}).get("per_n", {}).get(str(n)) or fits.get(name, {}).get("per_n", {}).get(n)
            if e is None:
                out.append("—")
            elif e["k"] > 1:
                out.append(f"{_fmt(e['mean'], f)} ({_fmt(e['min'], f)}–{_fmt(e['max'], f)})")
            else:
                out.append(_fmt(e["mean"], f))
        return out

    L = ["| metric | " + " | ".join(f"N = {n}" for n in ns) + " |", "|---" * (len(ns) + 1) + "|"]
    for name, (_, desc) in METRICS.items():
        if name in fits:
            f = "{:.3f}" if name.startswith(("ratio", "R_scatter")) else "{:.2g}"
            L.append(f"| {desc} | " + " | ".join(cell(name, f)) + " |")
    L += ["", "| metric | b (y ∝ N^-b) | y(1e4) | y(1e5) | y(1e6) | with a constant: c | b | y(1e6) |",
          "|---|---|---|---|---|---|---|---|"]
    for name, e in fits.items():
        if "power" not in e:
            continue
        p, q = e["power"], e["floor_fit"]
        L.append(f"| {e['description']} | {p['b']:.2f} ± {p['b_err']:.2f} | " +
                 " | ".join(_fmt(p["extrapolated"][k]) for k in ("1e+04", "1e+05", "1e+06")) +
                 f" | {_fmt(q['c'])} | {q['b']:.2f} | {_fmt(q['extrapolated']['1e+06'])} |")
    return "\n".join(L) + "\n"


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
    (a.out / "scaling_tables.md").write_text(markdown(fits, rows))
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
