"""Relations on the critical line and boundary relations (plan, Phase 7.2-7.3), latent vs RNS.

On the critical (turning-point) line the paper's relations are pairs on a 1-D set:
M_crit/M_TOV and R_p/R_e (proper and coordinate) against y = j/j_Kep, with j_Kep the line's value
at mass shedding (one constant per EOS). Both the line and j_Kep move when the EOS changes, so the
latent score is taken by finite differences of the whole construction in the code:

    for each whitened latent direction k:  z +- h Sigma^(1/2) e_k  ->  trace the decoder's line again
    scatter of ln Q at fixed y  =  | d ln Q(y) / d xi |  (xi: whitened code, first order)

which includes the line's motion and the change of j_Kep without implicit-function algebra. The
boundary relations are EOS-level: R = M_crit(y = 1)/M_TOV (its population scatter) and
ln j_Kep against ln C_TOV (scatter of j_Kep at fixed C_TOV, Most et al.'s chi_Kep(C_TOV)).

The model-free control is the RNS grid's own critical lines (Phase 5, Something_with_rns): the
robust spread over the test EOS of ln Q at fixed y, of R, and of the residual of a quadratic
ln j_Kep(ln C_TOV) fitted on the train EOS.

    python -m src.discovery.critical_pairs RUN_DIR --rns-lines rns_critical_lines.npz \
        --phase5 phase5_eos.csv [--workers 40] [--h 0.2] [--n-test 100]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.eval.critical_decoder import U_END, field_derivatives, trace

Y_GRID = np.linspace(0.05, 1.0, 39)
_G = {}


def _fields(dec, mean, std, names, z):
    zz = z.double().reshape(1, -1)
    mu, sd = torch.tensor(mean, dtype=torch.float64), torch.tensor(std, dtype=torch.float64)
    im, ic, ir = names.index("M_over_MTOV"), names.index("chi"), names.index("Rp_over_Re")

    def field(s, u, all_channels=False):
        out = dec(zz.expand(s.shape[0], -1), torch.exp(s), u) * sd + mu
        if all_channels:
            return out
        return out[:, im], out[:, ic]
    return field, (im, ic, ir)


def line_curves(dec, mean, std, names, z, s_lo, s_hi, n_s=300, n_u=100, u_min=0.2):
    """ln M~, ln Rp/Re on Y_GRID along the decoder's critical line of code z, and ln R, ln j_Kep."""
    field, (im, ic, ir) = _fields(dec, mean, std, names, z)
    s_grid = np.linspace(s_lo, s_hi, n_s)
    u_grid = np.linspace(0.0, U_END, n_u)
    M, chi, F = field_derivatives(field, s_grid, u_grid)
    sc = trace(s_grid, M, F)
    if not np.isfinite(sc).all():
        return None
    s1 = sc[-1] + (sc[-1] - sc[-2]) / (u_grid[-1] - u_grid[-2]) * (1.0 - u_grid[-1])
    s_all, u_all = np.append(sc, s1), np.append(u_grid, 1.0)
    with torch.no_grad():
        out = field(torch.tensor(s_all, dtype=torch.float64), torch.tensor(u_all, dtype=torch.float64),
                    all_channels=True).numpy()
    Ml, chil, Rl = out[:, im], out[:, ic], out[:, ir]
    jK = chil[-1]
    y = np.where(u_all == 0, 0.0, chil / jK)
    keep = (u_all >= u_min) | (u_all == 0)
    y, Ml, Rl = y[keep], Ml[keep], Rl[keep]
    if np.any(np.diff(y) <= 0):
        return None
    return {"lnM": np.log(np.interp(Y_GRID, y, Ml)), "lnRp": np.log(np.interp(Y_GRID, y, Rl)),
            "lnR": float(np.log(Ml[-1])), "lnjK": float(np.log(jK))}


def _init(run, device_threads):
    from src.train import load_model
    torch.set_num_threads(device_threads)
    model, ck = load_model(Path(run) / "last.pt")
    _G.update(dec=model.decoder.double().eval(), mean=np.asarray(ck["normalizer"]["mean"]),
              std=np.asarray(ck["normalizer"]["std"]), names=list(ck["channel_names"]),
              xr=ck["model_kwargs"]["x_range"])


def _one_eos(args):
    z, S, h = args
    g = _G
    s_lo, s_hi = float(np.log(g["xr"][0])), float(np.log(g["xr"][1]))
    z = torch.as_tensor(z, dtype=torch.float64)
    base = line_curves(g["dec"], g["mean"], g["std"], g["names"], z, s_lo, s_hi)
    if base is None:
        return None
    grads = {k: [] for k in ("lnM", "lnRp", "lnR", "lnjK")}
    for k in range(S.shape[1]):
        step = torch.as_tensor(h * S[:, k], dtype=torch.float64)
        p = line_curves(g["dec"], g["mean"], g["std"], g["names"], z + step, s_lo, s_hi)
        m = line_curves(g["dec"], g["mean"], g["std"], g["names"], z - step, s_lo, s_hi)
        if p is None or m is None:
            return None
        for q in grads:
            grads[q].append((np.asarray(p[q]) - np.asarray(m[q])) / (2 * h))
    return base, {q: np.array(v) for q, v in grads.items()}      # grads: (d, ...) per whitened direction


def _robust_sd(a, axis=0):
    med = np.nanmedian(a, axis=axis)
    return 1.4826 * np.nanmedian(np.abs(a - med), axis=axis)


def main(argv=None) -> int:
    from src.discovery.score import sqrtm_psd
    from src.discovery.search import fit_ctov_head
    from src.train import load_model
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--rns-lines", type=Path, required=True)
    ap.add_argument("--phase5", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--h", type=float, default=0.2, help="finite-difference step in units of the code spread")
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    model, ck = load_model(a.run / "last.pt")
    Z = model.codes.weight.detach().numpy().astype(float)
    S = sqrtm_psd(np.cov(Z, rowvar=False))
    pred = np.load(a.run / "test_predictions.npz")
    te_ids = [str(e) for e in pred["test_eos_ids"]][: a.n_test]
    Zte = pred["z_unseen"].astype(float)[: len(te_ids)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(a.run), 1)) as ex:
        res = list(ex.map(_one_eos, [(z, S, a.h) for z in Zte], chunksize=1))
    ok = [i for i, r in enumerate(res) if r is not None]
    G = {q: np.stack([res[i][1][q] for i in ok]) for q in ("lnM", "lnRp", "lnR", "lnjK")}   # (n, d, ...)
    lat_M = np.linalg.norm(G["lnM"], axis=1)                       # (n, Ny): scatter of ln M at fixed y
    lat_Rp = np.linalg.norm(G["lnRp"], axis=1)
    lat_R = np.linalg.norm(G["lnR"], axis=1)
    # j_Kep at fixed C_TOV: remove the component of grad ln j_Kep along grad ln C_TOV (quadratic head)
    with open(a.phase5, newline="") as fh:
        p5 = {r["eos"]: r for r in csv.DictReader(fh)}

    def num(e, k):          # Phase 5 value, NaN where the EOS has none (no critical line: empty row)
        try:
            return float(p5.get(e, {}).get(k, ""))
        except ValueError:
            return np.nan
    tr_all = list(ck["train_eos_ids"])
    ftr = np.array([np.isfinite(num(e, "C_TOV")) and np.isfinite(num(e, "j_Kep_Musolino")) for e in tr_all])
    tr_ids = [e for e, f in zip(tr_all, ftr) if f]
    lnC_tr = np.log([num(e, "C_TOV") for e in tr_ids])
    head, head_grad, r2 = fit_ctov_head(Z[ftr], lnC_tr)
    gC = head_grad(Zte[ok]) @ S                                    # whitened gradient of ln C_TOV, (n, d)
    gJ = G["lnjK"]                                                 # (n, d)
    proj = (np.sum(gJ * gC, 1) / np.sum(gC * gC, 1))[:, None] * gC
    lat_jK_at_C = np.linalg.norm(gJ - proj, axis=1)
    lat_jK = np.linalg.norm(gJ, axis=1)

    # model-free control: RNS critical lines of the same test EOS (and train EOS for the j_Kep fit)
    L = np.load(a.rns_lines)
    pos = {e: i for i, e in enumerate(L["eos"])}

    def rns_curves(e):
        if e not in pos or not all(np.isfinite(num(e, k)) for k in ("M_TOV", "j_Kep_Musolino", "C_TOV", "R")):
            return None
        i = pos[e]
        Mt = num(e, "M_TOV")
        jK = num(e, "j_Kep_Musolino")
        u, chi, M, Rp = L["u"][i], L["chi"][i], L["M"][i], L["Rp_Re"][i]
        y = np.where(u == 0, 0.0, chi / jK)
        keep = (u >= 0.2) | (u == 0)
        y, M, Rp = y[keep], M[keep] / Mt, Rp[keep]
        if np.any(np.diff(y) <= 0):
            return None
        return np.log(np.interp(Y_GRID, y, M)), np.log(np.interp(Y_GRID, y, Rp))
    te_ok = [te_ids[i] for i in ok]
    rc = [rns_curves(e) for e in te_ok]
    rc_ok = [c for c in rc if c is not None]
    te_rns = [e for e, c in zip(te_ok, rc) if c is not None]    # test EOS with an RNS line and Phase 5 values
    dat_M = _robust_sd(np.stack([c[0] for c in rc_ok]))
    dat_Rp = _robust_sd(np.stack([c[1] for c in rc_ok]))
    dat_R = float(_robust_sd(np.log([num(e, "R") for e in te_rns])))
    lnjK_tr = np.log([num(e, "j_Kep_Musolino") for e in tr_ids])
    cf = np.polyfit(lnC_tr, lnjK_tr, 2)
    lnC_te = np.log([num(e, "C_TOV") for e in te_rns])
    dat_jK_at_C = float(_robust_sd(np.log([num(e, "j_Kep_Musolino") for e in te_rns]) - np.polyval(cf, lnC_te)))
    dat_jK = float(_robust_sd(np.log([num(e, "j_Kep_Musolino") for e in te_rns])))
    med = lambda v: np.nanmedian(v, axis=0)
    out = {"run": str(a.run), "h": a.h, "n_test": len(te_ids), "n_ok": len(ok), "n_rns": len(te_rns),
           "n_train_head": len(tr_ids), "y": Y_GRID.tolist(),
           "ctov_head_cv_r2": r2,
           "M_at_y": {"latent": med(lat_M).tolist(), "rns": dat_M.tolist()},
           "Rp_at_y": {"latent": med(lat_Rp).tolist(), "rns": dat_Rp.tolist()},
           "R": {"latent": float(med(lat_R)), "rns": dat_R},
           "jK": {"latent": float(med(lat_jK)), "rns": dat_jK},
           "jK_at_C_TOV": {"latent": float(med(lat_jK_at_C)), "rns": dat_jK_at_C}}
    o = a.out or a.run / "critical_pairs"
    o.mkdir(parents=True, exist_ok=True)
    (o / "critical_pairs.json").write_text(json.dumps(out, indent=1))
    pick = [Y_GRID.searchsorted(v) for v in (0.25, 0.5, 0.75, 1.0)]
    print(f"test EOS with complete lines under all perturbations: {len(ok)}/{len(te_ids)}")
    for q in ("M_at_y", "Rp_at_y"):
        print(q, "  ".join(f"y={Y_GRID[i]:.2f}: latent {out[q]['latent'][i]:.2e} rns {out[q]['rns'][i]:.2e}" for i in pick))
    for q in ("R", "jK", "jK_at_C_TOV"):
        print(f"{q}: latent {out[q]['latent']:.3e}  rns {out[q]['rns']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
