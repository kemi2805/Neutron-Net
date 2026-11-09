#!/usr/bin/env python3
"""Figures that explain the Neutron-Net decoder on real data, for reading (not part of the pipeline).

    python scripts/explain_network.py RUN_DIR FRAMES OUT [--log RUN.log] [--breaking-maps NPZ]

RUN_DIR holds last.pt, results.json and test_predictions.npz of a trained auto-decoder (Phase 6);
FRAMES is its frames.h5. Writes OUT/01_*.png ... OUT/11_*.png:

  01 one EOS's frame: the nine channels on the (x, u) grid, with its critical line
  02 the decoder as a continuous function through the grid stars (held-out code)
  03 where the decoder errs, for that EOS
  04 decoder vs PCA-16, per channel, over all 100 test EOS
  05 the Fourier features the decoder sees, against the grid spacing
  06 the latent space: variance per code direction, codes coloured by C_TOV, what each direction encodes
  07 moving along the two leading code directions: how the star family changes
  08 FiLM: how strongly the code reshapes each layer
  09 training: loss and learning rate
  10 a QUR from the data: W/M against I_bar, and the collapse once chi is added
  11 the universality score of chi(I_bar, T/W) on the grid: latent vs model-free
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from src.data.frames import load_frames  # noqa: E402
from src.train import load_model  # noqa: E402

# reference palette (dataviz skill): sequential blue, categorical order, ink and surface
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
       "#1c5cab", "#184f95", "#104281", "#0d366b"]
ORD = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]          # ordinal, >= step 250
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, RULE, SURF, NAN = "#0b0b0b", "#52514e", "#888780", "#e4e3df", "#fcfcfb", "#d3d1c7"
CMAP = LinearSegmentedColormap.from_list("seq", SEQ)
CMAP.set_bad(NAN)
LABEL = {"M_over_MTOV": "M / M_TOV", "R_e_over_RTOV": "R_e / R_TOV", "Rp_over_Re": "R_p / R_e (proper)",
         "chi": "χ = cJ / GM²", "eta": "η = χ / χ_Kep", "I_bar": "Ī = I / M³", "Omega_over_OmegaK": "Ω / Ω_K",
         "T_W": "T / W", "M0_over_M": "M₀ / M", "Q_bar": "Q̄"}


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "normal", "axes.titlecolor": INK,
        "axes.labelcolor": INK2, "axes.edgecolor": "#b4b2a9", "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "savefig.dpi": 150,
        "lines.linewidth": 2.0, "figure.titlesize": 13, "figure.titleweight": "normal"})


def edges(v, log=False):
    w = np.log(v) if log else v
    mid = 0.5 * (w[1:] + w[:-1])
    e = np.r_[w[0] - (mid[0] - w[0]), mid, w[-1] + (w[-1] - mid[-1])]
    return np.exp(e) if log else e


def logx(ax):
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.4, 0.5, 0.7, 1.0, 1.3])
    ax.set_xticklabels(["0.3", "0.4", "0.5", "0.7", "1", "1.3"])
    ax.minorticks_off()


def grid_map(ax, x, u, F, title, norm=None, cbar_label=None):
    im = ax.pcolormesh(edges(x, log=True), edges(u), np.ma.masked_invalid(F).T, cmap=CMAP, norm=norm,
                       shading="flat", rasterized=True)
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 0.7, 1.0, 1.3])
    ax.set_xticklabels(["0.3", "0.5", "0.7", "1", "1.3"])
    ax.minorticks_off()
    ax.set_title(title, loc="left")
    cb = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    if cbar_label:
        cb.set_label(cbar_label, color=INK2, fontsize=8)
    return im


class Decoder:
    """The trained decoder in physical units: f(z, x, u) -> channels."""

    def __init__(self, run):
        model, ck = load_model(Path(run) / "last.pt")
        self.model, self.ck = model.eval(), ck
        self.names = list(ck["channel_names"])
        self.mean = np.asarray(ck["normalizer"]["mean"])
        self.std = np.asarray(ck["normalizer"]["std"])

    @torch.no_grad()
    def __call__(self, z, x, u):
        z = torch.as_tensor(np.atleast_2d(z), dtype=torch.float32)
        x = torch.as_tensor(np.asarray(x, float), dtype=torch.float32).reshape(-1)
        u = torch.as_tensor(np.asarray(u, float), dtype=torch.float32).reshape(-1)
        out = self.model.decoder(z.expand(len(x), -1) if z.shape[0] == 1 else z, x, u).numpy()
        return out * self.std + self.mean

    @torch.no_grad()
    def film(self, z):
        d = self.model.decoder
        f = d.film(torch.as_tensor(z, dtype=torch.float32)).view(len(z), d.n_layers, 2, d.hidden).numpy()
        return f[:, :, 0], f[:, :, 1]                     # gamma, beta: (K, layers, hidden)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--log", type=Path, help="training log (epoch lines) for figure 09")
    ap.add_argument("--breaking-maps", type=Path, help="breaking_maps.npz (src.discovery.breaking) for figure 11")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    style()

    data = load_frames(a.frames)
    with h5py.File(a.frames, "r") as h:
        x_crit, stable = h["x_crit"][()], h["stable_mask"][()]
    dec = Decoder(a.run)
    names, x, u = dec.names, data.x, data.u
    ci = {n: i for i, n in enumerate(names)}
    pred = np.load(a.run / "test_predictions.npz")
    te_ids = [str(e) for e in pred["test_eos_ids"]]
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    fn = list(data.feature_names)
    feat = lambda n, idx: data.eos_features[idx, fn.index(n)].astype(float)

    # the example EOS: the test EOS with the median C_TOV
    te_pos = np.array([pos[e] for e in te_ids])
    c_te = feat("C_TOV", te_pos)
    j = int(np.argsort(c_te)[len(c_te) // 2])
    k = te_pos[j]
    eid = te_ids[j]
    z_ex = pred["z_heldout"][j]
    F = data.frames[k]
    tag = f"{eid} (test EOS; M_TOV = {feat('M_TOV', k):.2f} M☉, C_TOV = {feat('C_TOV', k):.3f})"

    # 01 the data of one EOS
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    for ax, n in zip(axes.ravel(), names):
        grid_map(ax, x, u, F[ci[n]], LABEL[n])
        ax.plot(x_crit[k], u, color=INK, lw=1.2, ls="--")
    for ax in axes[-1]:
        ax.set_xlabel("x = ε_c / ε_TOV  (central density)")
    for ax in axes[:, 0]:
        ax.set_ylabel("u  (0 = static, 1 = mass shedding)")
    axes[0, 0].text(0.31, 0.06, "critical line (dashed):\nstable to its left", fontsize=8, color=INK, va="bottom")
    fig.suptitle(f"01  One EOS = one frame: 64 × 32 RNS stars, nine quantities each   ·   {tag}")
    fig.savefig(a.out / "01_one_eos_frame.png")
    plt.close(fig)

    # 02 the decoder as a continuous function through the grid stars
    score = pred["heldout_score_sel"][j]                   # True = star NOT used to fit the code
    xs = np.geomspace(x[0], x[-1], 400)
    us = np.linspace(0, 1, 400)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    rows = [0, 10, 22, len(u) - 1]
    for col, iu in zip(CAT, rows):
        y = dec(z_ex, xs, np.full_like(xs, u[iu]))[:, ci["M_over_MTOV"]]
        a1.plot(xs, y, color=col, label=f"u = {u[iu]:.2f}")
        v = data.valid_mask[k, :, iu]
        fit_m, sc_m = v & ~score[:, iu], v & score[:, iu]
        a1.plot(x[fit_m], F[ci["M_over_MTOV"], fit_m, iu], "o", ms=5, color=col, mec=SURF, mew=0.8)
        a1.plot(x[sc_m], F[ci["M_over_MTOV"], sc_m, iu], "o", ms=5, mfc=SURF, mec=col, mew=1.2)
    logx(a1)
    a1.set_xlabel("x = ε_c / ε_TOV")
    a1.set_ylabel("M / M_TOV")
    a1.set_title("Mass along constant-spin rows: decoder (lines) through the RNS stars (dots)", loc="left")
    a1.legend(loc="upper left", title="row", title_fontsize=9, fontsize=9)
    for col, ix in zip(CAT, [10, 35, 53]):
        y = dec(z_ex, np.full_like(us, x[ix]), us)[:, ci["chi"]]
        a2.plot(us, y, color=col, label=f"x = {x[ix]:.2f}")
        v = data.valid_mask[k, ix]
        fit_m, sc_m = v & ~score[ix], v & score[ix]
        a2.plot(u[fit_m], F[ci["chi"], ix, fit_m], "o", ms=5, color=col, mec=SURF, mew=0.8)
        a2.plot(u[sc_m], F[ci["chi"], ix, sc_m], "o", ms=5, mfc=SURF, mec=col, mew=1.2)
    a2.set_xlabel("u")
    a2.set_ylabel("χ = cJ / GM²")
    a2.set_title("Spin along constant-density columns", loc="left")
    a2.legend(loc="upper left", bbox_to_anchor=(0.22, 1.0), title="column", title_fontsize=9, fontsize=9)
    a2.text(0.98, 0.04, "filled dot: star used to fit this EOS's code\nopen dot: held-out star, never seen",
            transform=a2.transAxes, ha="right", fontsize=8, color=INK2)
    a2.axvspan(0, 0.2, color=RULE, alpha=0.6, lw=0)
    a2.text(0.1, 0.36, "no RNS stars\nbetween u = 0\nand 0.2: the\ndecoder only\ninterpolates\nhere", ha="center",
            va="center", fontsize=8, color=INK2)
    fig.suptitle(f"02  The decoder is a smooth function f(z, x, u); one code z fits the whole EOS   ·   {eid}")
    fig.savefig(a.out / "02_decoder_through_the_stars.png")
    plt.close(fig)

    # 03 where the decoder errs, for this EOS
    P = pred["pred_heldout"][j]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    for ax, n in zip(axes, ["M_over_MTOV", "I_bar", "T_W"]):
        err = np.abs(P[ci[n]] / F[ci[n]] - 1)
        err[~data.valid_mask[k] | (F[ci[n]] == 0)] = np.nan
        grid_map(ax, x, u, np.clip(err, 1e-7, None), LABEL[n], norm=LogNorm(1e-6, 1e-2), cbar_label="|relative error|")
        ax.plot(x_crit[k], u, color=INK, lw=1.0, ls="--")
        ax.set_xlabel("x")
    axes[0].set_ylabel("u")
    fig.suptitle(f"03  Decoder error on this EOS (held-out code): ~1e-4 typical, largest on the slowest row (u = 0.2)   ·   {eid}")
    fig.savefig(a.out / "03_decoder_error_one_eos.png")
    plt.close(fig)

    # 04 decoder vs PCA-16 per channel, all test EOS
    res = json.loads((a.run / "results.json").read_text())["results"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    w = 0.38
    xi = np.arange(len(names))
    for ax, stat, title in ((axes[0], "rot_median", "median"), (axes[1], "rot_p99", "99th percentile")):
        dv = [res["heldout"]["rel"][n][stat] for n in names]
        pv = [res["pca_heldout"]["rel"][n][stat] for n in names]
        ax.bar(xi - w / 2 - 0.01, dv, w, color=CAT[0], label="decoder, z = 16")
        ax.bar(xi + w / 2 + 0.01, pv, w, color=CAT[1], label="PCA-16 (linear)")
        ax.set_yscale("log")
        ax.set_xticks(xi)
        ax.set_xticklabels([LABEL[n].split(" (")[0] for n in names], rotation=35, ha="right", fontsize=9)
        ax.set_title(f"Relative error on held-out stars, {title} (rotating stars, 100 test EOS)", loc="left")
        ax.grid(axis="y", color=RULE, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left")
    fig.suptitle("04  Same 16 numbers per EOS: the decoder is 7–13× more accurate than PCA at the median, 2–7× at the 99th percentile")
    fig.savefig(a.out / "04_decoder_vs_pca.png")
    plt.close(fig)

    # 05 the Fourier features
    d = dec.model.decoder
    freqs = d.enc.freqs.numpy()
    c = np.linspace(-1, 1, 800)
    lx = np.log(x)
    cx = 2 * (lx - lx[0]) / (lx[-1] - lx[0]) - 1
    cu = 2 * (u - u[0]) / (u[-1] - u[0]) - 1
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
    for ax, fun, nm in ((axes[0], np.sin, "sin"), (axes[1], np.cos, "cos")):
        for i, f in enumerate(freqs):
            col = ORD[min(i * len(ORD) // len(freqs), len(ORD) - 1)]
            ax.plot(c, fun(f * c), color=col, lw=1.4)
        ax.plot(c, c, color=CAT[1], lw=1.6)
        ax.set_ylabel(f"{nm}(k π c / 2)")
        ax.set_ylim(-1.35, 1.25)
        ax.text(1.01, fun(freqs[0]), "k = 1", fontsize=8, color=ORD[0], va="center", transform=ax.get_yaxis_transform())
        ax.text(1.01, fun(freqs[-1]), "k = 8", fontsize=8, color=ORD[-1], va="center", transform=ax.get_yaxis_transform())
        ax.plot(cx, np.full_like(cx, -1.22), "|", color=INK2, ms=6)
        ax.plot(cu, np.full_like(cu, -1.31), "|", color=MUTED, ms=6)
    axes[0].text(-1, 1.12, "orange: the raw coordinate c (also fed in)", fontsize=8, color=INK2)
    axes[1].text(-1, -1.12, "ticks: grid nodes of x (dark, 64) and u (light, 32), in the same scaled coordinate",
                 fontsize=8, color=INK2)
    axes[1].set_xlabel("c = coordinate scaled to [−1, 1]   (c = 2 (ln x − ln 0.3)/(ln 1.3 − ln 0.3) − 1 for x;  2u − 1 for u)")
    fig.suptitle("05  What the decoder sees of (x, u): 17 smooth features per coordinate, 34 in all")
    axes[0].text(1.0, 1.12, "fastest wave (k = 8): one period = 16 steps in x, ~8 steps in u, so it cannot wiggle between stars",
                 fontsize=8, color=INK2, ha="right")
    fig.savefig(a.out / "05_fourier_features.png")
    plt.close(fig)

    # 06 the latent space
    Z = dec.model.codes.weight.detach().numpy().astype(float)
    tr_pos = np.array([pos[e] for e in dec.ck["train_eos_ids"]])
    Zc = Z - Z.mean(0)
    lam, V = np.linalg.eigh(np.cov(Zc, rowvar=False))
    lam, V = lam[::-1], V[:, ::-1]
    S = Zc @ V
    fig = plt.figure(figsize=(14, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.25])
    a1 = fig.add_subplot(gs[0])
    a1.bar(np.arange(1, 17), lam / lam.sum(), color=CAT[0])
    a1.set_xlabel("code direction (principal component of the 800 train codes)")
    a1.set_ylabel("share of code variance")
    a1.set_title("How many numbers matter", loc="left")
    a1.set_xticks([1, 4, 8, 12, 16])
    a2 = fig.add_subplot(gs[1])
    sc = a2.scatter(S[:, 0], S[:, 1], c=feat("C_TOV", tr_pos), cmap=CMAP, s=12, edgecolors="none")
    a2.set_xlabel("code direction 1")
    a2.set_ylabel("code direction 2")
    a2.set_title("800 train EOS in code space", loc="left")
    cb = plt.colorbar(sc, ax=a2, fraction=0.05, pad=0.02)
    cb.set_label("C_TOV = M_TOV / R_TOV", color=INK2, fontsize=8)
    cb.outline.set_linewidth(0.4)
    a3 = fig.add_subplot(gs[2])
    fl = ["M_TOV", "R_TOV", "C_TOV", "n_c_TOV_over_nsat", "R_1p4", "log10_Lambda_1p4", "cs2_n3", "log10_p_n4"]
    fl = [f for f in fl if f in fn]
    R = np.array([[abs(np.corrcoef(S[:, p], feat(f, tr_pos))[0, 1]) for f in fl] for p in range(6)])
    im = a3.imshow(R, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    a3.set_yticks(range(6))
    a3.set_yticklabels([f"dir {p + 1}" for p in range(6)])
    a3.set_xticks(range(len(fl)))
    a3.set_xticklabels([f.replace("_over_nsat", "/n_sat").replace("log10_", "log ") for f in fl], rotation=35,
                       ha="right", fontsize=9)
    for p in range(6):
        for q in range(len(fl)):
            a3.text(q, p, f"{R[p, q]:.2f}", ha="center", va="center", fontsize=8, color=SURF if R[p, q] > 0.55 else INK)
    a3.set_title("|correlation| of each direction with EOS features", loc="left")
    cb = plt.colorbar(im, ax=a3, fraction=0.05, pad=0.02)
    cb.outline.set_linewidth(0.4)
    fig.suptitle("06  The latent space: each EOS is a point; nearby points = similar star families")
    fig.savefig(a.out / "06_latent_space.png")
    plt.close(fig)

    # 07 moving along code directions
    ts = [-2, -1, 0, 1, 2]
    DIV = ["#184f95", "#6da7ec", "#888780", "#ec835a", "#a32d2d"]       # blue (−) · gray (mean) · red (+)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for r, p in enumerate((0, 1)):
        for t, col in zip(ts, DIV):
            zt = Z.mean(0) + t * np.sqrt(lam[p]) * V[:, p]
            lab = f"{t:+d} σ" if t else "mean code"
            y0 = dec(zt, xs, np.zeros_like(xs))
            y1 = dec(zt, xs, np.ones_like(xs))
            axes[r, 0].plot(xs, y0[:, ci["M_over_MTOV"]], color=col, label=lab)
            axes[r, 1].plot(xs, y0[:, ci["R_e_over_RTOV"]], color=col)
            axes[r, 2].plot(xs, y1[:, ci["chi"]], color=col)
        axes[r, 0].set_ylabel(f"along code direction {p + 1}")
        for ax in axes[r]:
            logx(ax)
            ax.grid(color=RULE, lw=0.5)
            ax.set_axisbelow(True)
    axes[0, 0].legend(loc="lower right", fontsize=9)
    axes[0, 0].set_title("static stars: M / M_TOV", loc="left")
    axes[0, 1].set_title("static stars: R / R_TOV", loc="left")
    axes[0, 2].set_title("mass-shedding stars: χ_Kep", loc="left")
    for ax in axes[1]:
        ax.set_xlabel("x = ε_c / ε_TOV")
    fig.suptitle("07  Turning one code knob changes the whole star family smoothly (decoded, 5 steps of ±2 σ)")
    fig.savefig(a.out / "07_moving_along_the_code.png")
    plt.close(fig)

    # 08 FiLM
    gam, bet = dec.film(pred["z_unseen"])                   # (100, 6, 256)
    fig = plt.figure(figsize=(14, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    L = np.arange(1, gam.shape[1] + 1)
    for ax, arr, nm in ((a1, 1 + gam, "scale 1 + γ"), (a2, bet, "shift β")):
        q = np.quantile(arr.transpose(1, 0, 2).reshape(len(L), -1), [0.05, 0.25, 0.5, 0.75, 0.95], axis=1)
        ax.vlines(L, q[0], q[4], color=CAT[0], lw=1.2)
        ax.vlines(L, q[1], q[3], color=CAT[0], lw=6)
        ax.plot(L, q[2], "o", color=SURF, mec=CAT[0], ms=5)
        ax.set_xticks(L)
        ax.set_xlabel("layer")
        ax.set_title(f"{nm}: all neurons × 100 test EOS", loc="left")
        ax.grid(axis="y", color=RULE, lw=0.5)
        ax.set_axisbelow(True)
    a1.text(0.02, 0.97, "bar: middle 50 %, line: 90 %", transform=a1.transAxes, fontsize=8, color=INK2, va="top")
    spread = gam.std(0)                                     # (6, 256): how much the EOS changes each neuron's scale
    order = np.argsort(-spread.mean(0))
    im = a3.imshow(spread[:, order], cmap=CMAP, aspect="auto", norm=LogNorm(max(spread.min(), 1e-4), spread.max()))
    a3.set_yticks(range(len(L)))
    a3.set_yticklabels([f"layer {i}" for i in L])
    a3.set_xlabel("neuron (sorted by how much its scale varies between EOS)")
    a3.set_title("How much the EOS changes each neuron's scale: s.d. of γ over EOS", loc="left")
    cb = plt.colorbar(im, ax=a3, fraction=0.04, pad=0.02)
    cb.outline.set_linewidth(0.4)
    fig.suptitle("08  FiLM: the code does not enter once, it rescales and shifts every neuron of every layer")
    fig.savefig(a.out / "08_film_modulation.png")
    plt.close(fig)

    # 09 training
    if a.log and a.log.exists():
        ep, tr, lr, vep, vl = [], [], [], [], []
        for line in a.log.read_text().splitlines():
            m = re.match(r"epoch\s+(\d+)/\d+ step\s+\d+ train ([\d.e+-]+) lr ([\d.e+-]+)(?: val ([\d.e+-]+))?", line)
            if m:
                ep.append(int(m[1]))
                tr.append(float(m[2]))
                lr.append(float(m[3]))
                if m[4]:
                    vep.append(int(m[1]))
                    vl.append(float(m[4]))
        fig, (b1, b2) = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.6, 1]})
        b1.plot(ep, tr, color=CAT[0], lw=1.6, label="train loss (stars of the 800 train EOS)")
        b1.plot(vep, vl, "o-", color=CAT[1], lw=1.6, ms=6, label="validation during training (code fit: 300 steps only)")
        b1.plot([ep[-1]], [res["heldout"]["nmse"]], "D", color=CAT[2], ms=8,
                label="final held-out test (code fit: 1000 steps, other half of the stars)")
        b1.text(0.02, 0.04, "The flat orange curve is the short code fit, not overfitting: with a converged code\n"
                "the unseen EOS reach the train level (green diamond).", transform=b1.transAxes, fontsize=8, color=INK2)
        b1.set_yscale("log")
        b1.set_xlabel("epoch")
        b1.set_ylabel("mean squared error (normalised units)")
        b1.legend(loc="upper right")
        b1.grid(color=RULE, lw=0.5)
        b1.set_title("Loss", loc="left")
        b2.plot(ep, lr, color=CAT[0], lw=1.6)
        b2.set_xlabel("epoch")
        b2.set_ylabel("learning rate (network)")
        b2.set_title("Learning rate (cosine decay)", loc="left")
        b2.grid(color=RULE, lw=0.5)
        fig.suptitle(f"09  Training: 400 epochs on a Goethe GPU; final held-out error {res['heldout']['nmse']:.1e} (normalised)")
        fig.savefig(a.out / "09_training.png")
        plt.close(fig)

    # 10 a QUR straight from the data
    from src.discovery.closed_forms import _mono, _region_masks, star_table
    with h5py.File(a.frames, "r") as h:
        st = h["stable_mask"][()]
    ln_ctov = np.log(data.eos_features[:, fn.index("C_TOV")].astype(float))
    m2d, _, _ = _region_masks(data, st)
    sel = lambda idx: m2d & np.isin(np.arange(data.n_eos), idx)[:, None, None]
    T1 = star_table(data.frames, names, ln_ctov, sel(tr_pos))
    T2 = star_table(data.frames, names, ln_ctov, sel(te_pos))

    def fit(cols, deg):
        X1, X2 = cols(T1), cols(T2)
        mu, sd = [v.mean() for v in X1], [v.std() for v in X1]
        zz = lambda X: [(v - m_) / s_ for v, m_, s_ in zip(X, mu, sd)]
        A = _mono(zz(X1), deg)
        yy = np.log(T1["WM"])
        ok = np.isfinite(yy) & np.isfinite(A).all(1)
        cf, *_ = np.linalg.lstsq(A[ok], yy[ok], rcond=None)
        return np.exp(_mono(zz(X2), deg) @ cf) / T2["WM"] - 1

    r1 = fit(lambda t: [np.log(t["Ibar"])], 4)
    r2 = fit(lambda t: [np.log(t["Ibar"]), t["chi"] ** 2], 6)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(r1), min(40000, len(r1)), replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    s0 = axes[0].scatter(T2["Ibar"][pick], T2["WM"][pick], c=T2["chi"][pick], cmap=CMAP, s=2, edgecolors="none",
                         rasterized=True)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Ī = I / M³")
    axes[0].set_ylabel("W / M  (binding energy per mass)")
    axes[0].set_title("Stars of 100 test EOS, coloured by spin χ", loc="left")
    cb = plt.colorbar(s0, ax=axes[0], fraction=0.05, pad=0.02)
    cb.set_label("χ", color=INK2, fontsize=8)
    cb.outline.set_linewidth(0.4)
    lim = 0.06
    for ax, rr, title in ((axes[1], r1, "Fit W/M(Ī) only: residual (Ī alone leaves ±2–5 %)"),
                          (axes[2], r2, "Fit W/M(Ī, χ): residual (χ added: ±0.2 %)")):
        ax.scatter(T2["Ibar"][pick], 100 * rr[pick], c=T2["chi"][pick], cmap=CMAP, s=2, edgecolors="none", rasterized=True)
        ax.set_xscale("log")
        ax.set_ylim(-100 * lim, 100 * lim)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel("Ī")
        ax.set_ylabel("relative residual (%)")
        ax.set_title(title, loc="left")
        rob = 1.4826 * np.nanmedian(np.abs(rr - np.nanmedian(rr)))
        ax.text(0.98, 0.04, f"robust σ = {100 * rob:.2f} %", transform=ax.transAxes, ha="right", fontsize=9, color=INK)
    fig.suptitle("10  The top QUR, from RNS data alone: W/M is a function of (Ī, χ) for every EOS "
                 "(fit on 800 train EOS, shown on 100 test EOS)")
    fig.savefig(a.out / "10_qur_collapse.png")
    plt.close(fig)

    # 11 the score map
    if a.breaking_maps and a.breaking_maps.exists():
        bm = np.load(a.breaking_maps, allow_pickle=True)
        key = "chi(Ibar,TW)"
        if key in bm.files:
            M = bm[key]                                     # [latent, data deg 6, data deg 12], each (Nx, Nu)
            both = np.concatenate([M[0][np.isfinite(M[0])], M[2][np.isfinite(M[2])]])
            norm = LogNorm(np.quantile(both, 0.02), np.quantile(both, 0.98))
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
            for ax, Mi, title in ((axes[0], M[0], "From the network: latent scatter of χ at fixed (Ī, T/W)"),
                                  (axes[1], M[2], "From the data alone: residual of a fitted χ(Ī, T/W)")):
                grid_map(ax, x, u, Mi, title, norm=norm, cbar_label="relative scatter of χ")
                ax.plot(np.nanmedian(x_crit[te_pos], 0), u, color=INK, lw=1.0, ls="--")
                ax.set_xlabel("x = ε_c / ε_TOV")
            axes[0].set_ylabel("u")
            fig.suptitle("11  Scatter of χ(Ī, T/W) across the grid: network (left) vs data (right). Same level in the bulk; "
                         "the network overstates it on the slowest row and next to the critical line")
            fig.savefig(a.out / "11_score_map.png")
            plt.close(fig)
    print("\n".join(sorted(p.name for p in a.out.glob("*.png"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
