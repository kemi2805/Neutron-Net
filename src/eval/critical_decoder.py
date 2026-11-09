"""Phase 5 quantities from the decoder: does the latent model reproduce the critical line? (Phase 6.6)

For an EOS code z the decoder gives smooth fields M/M_TOV(x, u) and chi(x, u). With
J~ = chi (M/M_TOV)^2 (J in units of M_TOV^2, which does not move its zero set), the turning
points at fixed J are the zeros of

    F = (dM/ds)_J = M_s - M_u J_s / J_u,    s = ln x,

taken by autograd, exactly as `Something_with_rns/rns_driver/analysis/critical.py` does on the
RNS grid with splines: traced from the global static maximum, followed in u up to the last grid
node below the Kepler row (u = 0.9956) and closed linearly at u = 1. From the line:
R = M(u=1)/M_TOV, j_Kep = chi(u=1), and a2 of M/M_TOV = 1 + a2 y^2 + (R - 1 - a2) y^4
(y = chi/j_Kep, trapezoid weights in y). These are compared per EOS with the Phase 5 results of
the RNS grid (phase5_eos.csv):

    python -m src.eval.critical_decoder RUN_DIR --phase5 phase5_eos.csv [--n-train 100]

RUN_DIR holds last.pt and test_predictions.npz from src.eval.capacity_sweep. Groups scored:
test EOS with codes fitted on all their stars (``unseen``) and on half (``heldout``), and
train EOS with their learned codes (``train``). With ``--oof-codes`` (src.eval.out_of_family) the EOS
of another family instead (``oof_unseen``, ``oof_heldout``), against that family's phase5_eos.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

U_END = 0.9956                     # last grid node below the Kepler row (64x32 grid of the RNS run)


def field_derivatives(field, s_grid: np.ndarray, u_grid: np.ndarray):
    """M, chi and F = (dM/ds)_J on the tensor grid (n_s, n_u); `field(s, u) -> (M, chi)` in torch."""
    S, U = np.meshgrid(s_grid, u_grid, indexing="ij")
    s = torch.tensor(S.ravel(), dtype=torch.float64, requires_grad=True)
    u = torch.tensor(U.ravel(), dtype=torch.float64, requires_grad=True)
    M, chi = field(s, u)
    J = chi * M**2
    Ms, Mu = torch.autograd.grad(M.sum(), (s, u), retain_graph=True)
    Js, Ju = torch.autograd.grad(J.sum(), (s, u))
    F = Ms - Mu * Js / Ju
    shape = S.shape
    return (M.detach().numpy().reshape(shape), chi.detach().numpy().reshape(shape),
            F.detach().numpy().reshape(shape))


def trace(s_grid: np.ndarray, M: np.ndarray, F: np.ndarray) -> np.ndarray:
    """ln x of the turning point at each u column: zeros of F (+ -> -), the global maximum first,
    then the zero nearest the previous one; NaN where there is none."""
    out = np.full(F.shape[1], np.nan)
    prev = None
    for k in range(F.shape[1]):
        f = F[:, k]
        idx = np.flatnonzero((f[:-1] > 0) & (f[1:] <= 0))
        if not idx.size:
            continue
        t = f[idx] / (f[idx] - f[idx + 1])
        roots = s_grid[idx] + t * (s_grid[idx + 1] - s_grid[idx])
        if prev is None:
            m_at = M[idx, k] + t * (M[idx + 1, k] - M[idx, k])
            pick = roots[np.argmax(m_at)]
        else:
            pick = roots[np.argmin(np.abs(roots - prev))]
        out[k] = prev = pick
    return out


def line_metrics(field, s_lo: float, s_hi: float, n_s: int = 300, n_u: int = 100, u_end: float = U_END,
                 u_min: float = 0.2) -> dict:
    s_grid = np.linspace(s_lo, s_hi, n_s)
    u_grid = np.linspace(0.0, u_end, n_u)
    M, chi, F = field_derivatives(field, s_grid, u_grid)
    sc = trace(s_grid, M, F)
    if not np.isfinite(sc).all():
        return {"line_complete": False}
    s1 = sc[-1] + (sc[-1] - sc[-2]) / (u_grid[-1] - u_grid[-2]) * (1.0 - u_grid[-1])
    s_all, u_all = np.append(sc, s1), np.append(u_grid, 1.0)
    with torch.no_grad():
        Ml, chil = field(torch.tensor(s_all, dtype=torch.float64), torch.tensor(u_all, dtype=torch.float64))
    Ml, chil = Ml.numpy(), chil.numpy()
    R, jK = float(Ml[-1]), float(chil[-1])
    y = chil / jK
    ok = np.isfinite(y) & np.isfinite(Ml)
    res = {"line_complete": True, "R": R, "j_Kep": jK, "x_kepler": float(np.exp(s1)),
           "x_static": float(np.exp(sc[0])), "y_monotone": bool(np.all(np.diff(y[ok]) > 0))}
    # The fit uses what the data constrain: the static star (y = 0) and the line from the first
    # rotating grid row (u >= u_min) on. In between the decoder only interpolates, and its chi is
    # not exactly 0 at u = 0 (~1e-3), which can make y non-monotone there.
    keep = ok & ((u_all >= u_min) | (u_all == 0))
    y, m = np.where(u_all == 0, 0.0, y)[keep], Ml[keep]
    res["y_monotone_fit"] = bool(np.all(np.diff(y) > 0))
    if res["y_monotone_fit"] and abs(y[-1] - 1) < 1e-9:
        dy = np.diff(y)
        w = np.concatenate([[dy[0]], dy[:-1] + dy[1:], [dy[-1]]]) / 2
        t2, t4 = y**2, y**4
        res["a2"] = float(np.sum(w * (m - 1 - (R - 1) * t4) * (t2 - t4)) / np.sum(w * (t2 - t4) ** 2))
    return res


def decoder_field(decoder, mean: np.ndarray, std: np.ndarray, i_m: int, i_chi: int, z: torch.Tensor):
    """M/M_TOV and chi of one code z in physical units, as torch functions of (s = ln x, u)."""
    dec = decoder.double()
    zz = z.double().reshape(1, -1)
    mu = torch.tensor(mean, dtype=torch.float64)
    sd = torch.tensor(std, dtype=torch.float64)

    def field(s, u):
        out = dec(zz.expand(s.shape[0], -1), torch.exp(s), u)
        return out[:, i_m] * sd[i_m] + mu[i_m], out[:, i_chi] * sd[i_chi] + mu[i_chi]
    return field


def _num(text) -> float:
    """A CSV field as a float; NaN where Phase 5 left it empty (an EOS whose line it could not trace)."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def main(argv=None) -> int:
    from src.train import load_model
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--phase5", type=Path, required=True, help="phase5_eos.csv of the RNS grid")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=None, help="limit the test EOS (smoke tests)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--oof-codes", type=Path, help="codes.npz of src.eval.out_of_family: score that family's EOS "
                    "(codes from all / half of their stars) against its own --phase5 instead")
    a = ap.parse_args(argv)
    model, ck = load_model(a.run / "last.pt")
    names = list(ck["channel_names"])
    i_m, i_chi = names.index("M_over_MTOV"), names.index("chi")
    mean, std = np.asarray(ck["normalizer"]["mean"]), np.asarray(ck["normalizer"]["std"])
    xr = ck["model_kwargs"]["x_range"]
    s_lo, s_hi = float(np.log(xr[0])), float(np.log(xr[1]))
    if a.oof_codes:
        c = np.load(a.oof_codes)
        ids = [str(e) for e in c["eos_ids"]][: a.n_test]
        groups = {f"oof_{t}": (ids, torch.as_tensor(c[f"z_{t}"])[: len(ids)]) for t in ("unseen", "heldout")}
    else:
        pred = np.load(a.run / "test_predictions.npz")
        test_ids = [str(e) for e in pred["test_eos_ids"]][: a.n_test]
        nt = len(test_ids)
        groups = {"unseen": (test_ids, torch.as_tensor(pred["z_unseen"])[:nt]),
                  "heldout": (test_ids, torch.as_tensor(pred["z_heldout"])[:nt]),
                  "train": (list(ck["train_eos_ids"])[: a.n_train], model.codes.weight.detach()[: a.n_train])}
    with open(a.phase5, newline="") as fh:                     # no pandas on the GPU nodes
        truth = {r["eos"]: r for r in csv.DictReader(fh)}
    tcol = {"R": "R", "a2": "a2", "j_Kep": "j_Kep_Musolino", "x_kepler": "line_x_kepler", "x_static": "line_x_static"}
    rows = []
    for g, (ids, Z) in groups.items():
        for e, z in zip(ids, Z):
            r = line_metrics(decoder_field(model.decoder, mean, std, i_m, i_chi, z), s_lo, s_hi)
            r.update(group=g, eos=e)
            if e in truth:
                r.update({f"{q}_true": _num(truth[e][c]) for q, c in tcol.items()})
            rows.append(r)
    out = a.out or (a.oof_codes.parent / "critical_decoder" if a.oof_codes else a.run / "critical_decoder")
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "per_eos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for g in groups:
        d = [r for r in rows if r["group"] == g]
        s = {"n": len(d), "line_complete": int(sum(r.get("line_complete", False) for r in d))}
        for q in ("R", "a2", "j_Kep", "x_kepler"):
            diff = np.array([abs(r[q] - r[f"{q}_true"]) for r in d if q in r and f"{q}_true" in r], float)
            diff = diff[np.isfinite(diff)]
            if diff.size:
                tv = np.array([_num(v[tcol[q]]) for v in truth.values()])
                s[q] = {"median_abs": float(np.median(diff)), "p95_abs": float(np.quantile(diff, 0.95)),
                        "max_abs": float(diff.max()), "truth_std": float(np.nanstd(tv))}
        summ[g] = s
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
