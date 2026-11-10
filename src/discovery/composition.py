"""Is chi(T/W, Qbar) more than W/M(Ibar, chi) composed with Ibar(Qbar, chi)? (PHASE7 §20)

Four observables y = (ln chi, ln Ibar, ln T/W, ln Qbar) on the 2-D domain of stable rotating stars
(u >= 0.45, where RNS resolves Qbar). If

    R1: ln chi  = h(ln Ibar, ln T/W)      (equivalent to W/M(Ibar, chi), the top relation)
    R2: ln Ibar = g(ln Qbar, ln chi)      (I-Q at fixed chi)

held exactly, eliminating Ibar would give R3: ln chi = k(ln T/W, ln Qbar) (the best Qbar triple of the
search) and R4: ln Ibar = m(ln T/W, ln Qbar) exactly. With EOS scatter, a star's residuals d1 (of R1,
in ln chi) and d2 (of R2, in ln Ibar) propagate to first order into the error of chi predicted from
(T/W, Qbar) by the two relations,

    e3 = (d1 + a d2) / (1 - a b),   e4 = (b d1 + d2) / (1 - a b),   a = dh/d ln Ibar,  b = dg/d ln chi.

If the EOS moved stars off R1 and R2 independently, e3 would spread by sqrt(s1^2 + (a s2)^2)/|1 - ab|.
A direct R3 much tighter than that means the EOS deviations of R1 and R2 cancel: R3 is then tighter
than its two parents imply.

Model-free (RNS stars of the test EOSs; Chebyshev polynomials fitted on the train EOSs as in the search):
  * direct: robust sigma of ln chi - k(ln T/W, ln Qbar) (and of R4);
  * composed: chi from (T/W, Qbar) by solving c = h(g(ln Qbar, c), ln T/W) (Newton), and its first-order e3;
  * independent: e3 with d2 permuted among the test EOSs at each grid node (same node structure, no EOS
    correlation between the two residuals);
  * cancellation kappa = s(c1 + c2) / sqrt(s(c1)^2 + s(c2)^2) of the node-centred c1 = d1, c2 = a d2
    (1: independent; < 1: the deviations cancel; > 1: they add), and the correlation of the per-EOS means.
Composition is exact to first order: R3's residual IS e3, so "composed" and "direct" agree up to the
fits' own errors, and any two of the four triples imply the other two. What the composition cannot
tell is how the EOS displacement of a star is distributed in the 2-D normal plane of the four
observables. If it is effectively one-dimensional (one EOS direction), some combination of all four
observables is much tighter than every triple. So the decisive test is the four-observable relation
    R5: ln chi  = p(ln Ibar, ln T/W, ln Qbar)     R6: ln Ibar = p(ln chi, ln T/W, ln Qbar)
against the best triple. (The `independent` scatter above is only what the parents' two scatters
predict without their correlation; the residuals of R1 and R2 are correlated by geometry alone.)

Latent (each decoder): per star the whitened EOS responses r1, r2, r3, r4 of the four relations (signed,
in units of the dependent member, from the decoder's normals). To first order r3 = (r1 + a r2)/(1 - ab)
exactly (checked, `identity_error`). The EOS displacement in the normal plane, D = N^T B Sigma^1/2
(N: orthonormal basis of the normal plane, B: EOS response of the four ln y), has the covariance
C = D D^T; its eigenvalue ratio sqrt(l2/l1) says how one-dimensional it is, and the tightest relation
for chi in the plane has scatter 1/sqrt(c^T C^-1 c) with c the chi row of N (R5 latent).

    python -m src.discovery.composition --frames FRAMES.h5 [--family pqcd_v1 ...] [--runs RUN ...] \
        [--deg 12] [--device cpu] --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.baseline import Polynomial
from src.discovery.observables import U_MIN

OBS = ("chi", "Ibar", "TW", "Qbar")
RELATIONS = {"R1": ("chi", ("Ibar", "TW")), "R2": ("Ibar", ("Qbar", "chi")),
             "R3": ("chi", ("TW", "Qbar")), "R4": ("Ibar", ("TW", "Qbar"))}
QUADS = {"R5": ("chi", ("Ibar", "TW", "Qbar")), "R6": ("Ibar", ("chi", "TW", "Qbar"))}
LABELS = {"R1": "chi(Ibar, T/W)", "R2": "Ibar(Qbar, chi)", "R3": "chi(T/W, Qbar)", "R4": "Ibar(T/W, Qbar)",
          "R5": "chi(Ibar, T/W, Qbar)", "R6": "Ibar(chi, T/W, Qbar)"}
N_MIN = 0.1


def robust(r) -> float:
    """1.4826 median |r| (the search's robust sigma of residuals), on finite entries."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r))) if len(r) else float("nan")


def _X(d, names):
    return np.column_stack([d[n] for n in names])


def _partial(P: Polynomial, X: np.ndarray, j: int) -> np.ndarray:
    """d P / d X_j by central differences (the polynomial is smooth; step 1e-4 of the input range)."""
    h = 1e-4 * P.span[j]
    Xp, Xm = X.copy(), X.copy()
    Xp[:, j] += h
    Xm[:, j] -= h
    return (P.predict(Xp) - P.predict(Xm)) / (2 * h)


def _node_centre(v, node):
    """v minus its mean over the stars of the same grid node (removes the fit's misfit, keeps the EOS part)."""
    uniq, inv = np.unique(node, return_inverse=True)
    s = np.bincount(inv, weights=np.nan_to_num(v), minlength=len(uniq))
    c = np.bincount(inv, weights=np.isfinite(v).astype(float), minlength=len(uniq))
    return v - (s / np.maximum(c, 1))[inv]


def _permute_within(v, node, rng):
    """v with its entries shuffled among the stars of each node (a null without EOS correlation)."""
    out = v.copy()
    order = np.argsort(node, kind="stable")
    bounds = np.flatnonzero(np.diff(node[order])) + 1
    for grp in np.split(order, bounds):
        out[grp] = v[rng.permutation(grp)]
    return out


def _pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def compose_model_free(tr: dict, te: dict, deg: int = 12, seed: int = 0, newton_steps: int = 40,
                       deg_quad=(8, 10)) -> dict:
    """tr / te: dicts with ln chi, ln Ibar, ln TW, ln Qbar (keys OBS) per star, and for te also `eos` and
    `node` (int labels). Returns the direct, composed and independent scatters of R3 and R4, and the
    four-observable relations R5, R6 at the degrees `deg_quad`."""
    P = {k: Polynomial(deg).fit(_X(tr, ins), tr[dep]) for k, (dep, ins) in RELATIONS.items()}
    res = {k: te[dep] - P[k].predict(_X(te, ins)) for k, (dep, ins) in RELATIONS.items()}
    quad = {f"{k}_deg{dq}": robust(te[dep] - Polynomial(dq).fit(_X(tr, ins), tr[dep]).predict(_X(te, ins)))
            for k, (dep, ins) in QUADS.items() for dq in deg_quad}
    d1, d2 = res["R1"], res["R2"]
    a = _partial(P["R1"], _X(te, ("Ibar", "TW")), 0)
    b = _partial(P["R2"], _X(te, ("Qbar", "chi")), 1)
    den = 1.0 - a * b
    e3, e4 = (d1 + a * d2) / den, (b * d1 + d2) / den
    rng = np.random.default_rng(seed)
    d2p = _permute_within(d2, te["node"], rng)
    e3n, e4n = (d1 + a * d2p) / den, (b * d1 + d2p) / den
    # exact composition: solve c = h(g(q, c), t) from the direct R3 prediction
    t, q = te["TW"], te["Qbar"]
    c = P["R3"].predict(_X(te, ("TW", "Qbar")))
    for _ in range(newton_steps):
        I = P["R2"].predict(np.column_stack([q, c]))
        XI = np.column_stack([I, t])
        F = c - P["R1"].predict(XI)
        ac = _partial(P["R1"], XI, 0)
        bc = _partial(P["R2"], np.column_stack([q, c]), 1)
        c = c - np.clip(F / (1.0 - ac * bc), -0.05, 0.05)
    I = P["R2"].predict(np.column_stack([q, c]))
    F = c - P["R1"].predict(np.column_stack([I, t]))
    conv = np.abs(F) < 1e-9
    e3x = np.where(conv, te["chi"] - c, np.nan)
    e4x = np.where(conv, te["Ibar"] - I, np.nan)
    c1, c2 = _node_centre(d1, te["node"]), _node_centre(a * d2, te["node"])
    kappa = robust(c1 + c2) / np.sqrt(robust(c1) ** 2 + robust(c2) ** 2)
    eos = te["eos"]
    ue, inv = np.unique(eos, return_inverse=True)
    m1 = np.bincount(inv, np.nan_to_num(c1)) / np.bincount(inv)
    m2 = np.bincount(inv, np.nan_to_num(c2)) / np.bincount(inv)
    out = {"n_train_stars": int(len(tr["chi"])), "n_test_stars": int(len(te["chi"])), "n_test_eos": int(len(ue)),
           "deg": deg, "direct": {k: robust(v) for k, v in res.items()},
           "a_median": float(np.median(a)), "b_median": float(np.median(b)),
           "one_minus_ab_median": float(np.median(den)), "frac_small_denominator": float(np.mean(np.abs(den) < 0.1)),
           "newton_converged": float(conv.mean()),
           "R3": {"direct": robust(res["R3"]), "composed": robust(e3x), "composed_first_order": robust(e3),
                  "independent": robust(e3n),
                  "independent_formula": float(np.sqrt(robust(d1) ** 2 + robust(a * d2) ** 2) / np.median(np.abs(den)))},
           "R4": {"direct": robust(res["R4"]), "composed": robust(e4x), "composed_first_order": robust(e4),
                  "independent": robust(e4n)},
           "quad": quad,
           "parts": {"s_d1": robust(d1), "s_a_d2": robust(a * d2), "s_d2": robust(d2)},
           "kappa_within_node": float(kappa), "corr_within_node": _pearson(c1, c2),
           "corr_per_eos": _pearson(m1, m2)}
    return out


# ---------------------------------------------------------------------------------------------- data

def load_stars(frames_path: str, family: str | None = None, max_train: int = 400_000, seed: int = 0):
    """Train / test star dicts (OBS logs, eos, node) of stable rotating stars with u >= U_MIN['Qbar']
    whose RNS values of all four observables are finite."""
    from src.data.frames import load_frames
    from src.discovery.search import _data_logs, rotating_rows
    data = load_frames(frames_path)
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()].astype(bool)
    names = data.channel_names
    ln_ctov = np.zeros(len(data.eos_ids))                    # none of the four observables uses C_TOV
    lny = _data_logs(data.frames, names, np.arange(len(data.eos_ids)), ln_ctov)
    rot = rotating_rows(data.u) & (data.u >= U_MIN["Qbar"] - 1e-9)
    M = stable & data.valid_mask & rot[None, None, :]
    for n in OBS:
        M &= np.isfinite(lny[n])
    fam = np.array([family is None or str(e).startswith(family + "_") for e in data.eos_ids])
    out = {}
    rng = np.random.default_rng(seed)
    for split in ("train", "test"):
        idx = data.indices(split)
        idx = idx[fam[idx]]
        k, ix, iu = np.nonzero(M[idx])
        if split == "train" and len(k) > max_train:
            sel = np.sort(rng.choice(len(k), max_train, replace=False))
            k, ix, iu = k[sel], ix[sel], iu[sel]
        d = {n: lny[n][idx[k], ix, iu] for n in OBS}
        d["eos"], d["node"] = idx[k], ix * len(data.u) + iu
        d["k"], d["ix"], d["iu"] = k, ix, iu
        out[split] = d
    return data, stable, out


# -------------------------------------------------------------------------------------------- latent

def _responses(Jys, sigma_half, dep_index):
    """Signed normal n, whitened response r = (n . B Sigma^1/2) / n_dep of one triple, and n."""
    J = np.stack(Jys, 1)                                        # (P, 3, 2 + d)
    A, B = J[:, :, :2], J[:, :, 2:]
    n = np.cross(A[:, :, 0], A[:, :, 1])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    g = np.einsum("pi,pid->pd", n, B) @ sigma_half
    with np.errstate(divide="ignore", invalid="ignore"):
        r = g / n[:, dep_index][:, None]
    return r, n


def compose_latent(L: dict, sigma_half: np.ndarray) -> dict:
    """L: observable -> Jacobian (P, 2 + d) of ln y w.r.t. (s, u, z). Latent version of the test."""
    tri = {k: (dep,) + tuple(ins) for k, (dep, ins) in RELATIONS.items()}
    R, N = {}, {}
    for k, S in tri.items():
        R[k], N[k] = _responses([L[n] for n in S], sigma_half, 0)
    a = -N["R1"][:, 1] / N["R1"][:, 0]                         # d ln chi / d ln Ibar at fixed T/W (R1)
    b = -N["R2"][:, 2] / N["R2"][:, 0]                         # d ln Ibar / d ln chi at fixed Qbar (R2)
    den = 1.0 - a * b
    r1, r2 = R["R1"], a[:, None] * R["R2"]
    e3 = (r1 + r2) / den[:, None]
    e4 = (b[:, None] * R["R1"] + R["R2"]) / den[:, None]
    ok = np.all([np.abs(N[k][:, 0]) >= N_MIN for k in tri], 0) & np.isfinite(e3).all(1) & np.isfinite(R["R3"]).all(1)
    nr = lambda v: np.linalg.norm(v, axis=1)                    # noqa: E731
    n1, n2 = nr(r1), nr(r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.sum(r1 * r2, 1) / (n1 * n2)
        kap = nr(r1 + r2) / np.sqrt(n1 ** 2 + n2 ** 2)
        ident3 = nr(e3 - R["R3"]) / nr(R["R3"])
        ident4 = nr(e4 - R["R4"]) / nr(R["R4"])
    # the EOS displacement in the normal plane of the four observables
    A = np.stack([L[n][:, :2] for n in OBS], 1)                 # (P, 4, 2) tangent
    B = np.stack([L[n][:, 2:] for n in OBS], 1)                 # (P, 4, d) EOS response
    fin = np.isfinite(A).all((1, 2)) & np.isfinite(B).all((1, 2))
    lam_ratio = np.full(len(A), np.nan)
    best = {"chi": np.full(len(A), np.nan), "Ibar": np.full(len(A), np.nan)}
    if fin.any():
        U = np.linalg.svd(A[fin], full_matrices=True)[0]       # (P, 4, 4)
        Nn = U[:, :, 2:]                                        # orthonormal normal plane (P, 4, 2)
        D = np.einsum("pin,pid->pnd", Nn, B[fin]) @ sigma_half  # (P, 2, d)
        C = D @ np.transpose(D, (0, 2, 1))                      # (P, 2, 2)
        lam = np.linalg.eigvalsh(C)                             # ascending
        lam_ratio[fin] = np.sqrt(np.clip(lam[:, 0], 0, None) / lam[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):   # a degenerate plane gives 0 (an exact relation)
            Ci = np.linalg.pinv(C)
            for n in best:
                c = Nn[:, OBS.index(n), :]                      # (P, 2)
                best[n][fin] = 1.0 / np.sqrt(np.einsum("pi,pij,pj->p", c, Ci, c))
    med = lambda v: float(np.nanmedian(v[ok]))                  # noqa: E731
    return {"n_stars": int(ok.sum()), "scatter": {k: med(nr(R[k])) for k in tri},
            "R5_best_chi": med(best["chi"]), "R6_best_Ibar": med(best["Ibar"]),
            "normal_plane_sqrt_l2_l1": med(lam_ratio),
            "s_r1": med(n1), "s_a_r2": med(n2),
            "R3_independent": med(np.sqrt(n1 ** 2 + n2 ** 2) / np.abs(den)),
            "R4_independent": med(np.sqrt((b * nr(R["R1"])) ** 2 + nr(R["R2"]) ** 2) / np.abs(den)),
            "cos_r1_ar2": med(cos), "kappa": med(kap),
            "identity_error_R3": med(ident3), "identity_error_R4": med(ident4),
            "a_median": med(a), "b_median": med(b)}


def latent_for_run(run: Path, data, stars_te: dict, families, device: str = "cpu") -> dict:
    from src.discovery.representations import DecoderRep
    from src.discovery.score import observable_logs, sqrtm_psd
    rep = DecoderRep(run, data, device)
    pos = {e: i for i, e in enumerate(rep.test_ids)}
    te_ids = [str(data.eos_ids[i]) for i in stars_te["eos"]]
    k_rep = np.array([pos[e] for e in te_ids])
    vals, J = rep.log_jacobians(k_rep, stars_te["ix"], stars_te["iu"])
    d = J.shape[2] - 2
    L = observable_logs(vals, J, rep.channel_names, np.zeros(len(vals)), np.zeros(d), OBS)
    L = {n: v[1] for n, v in L.items()}
    out = {"run": str(run), "label": rep.label}
    for fam in families:
        trm = np.array([fam is None or e.startswith(fam + "_") for e in rep.train_ids])
        tem = np.array([fam is None or e.startswith(fam + "_") for e in te_ids])
        Sh = sqrtm_psd(np.cov(rep.Z[trm], rowvar=False))
        out[fam or "all"] = compose_latent({n: v[tem] for n, v in L.items()}, Sh)
    return out


# ------------------------------------------------------------------------------------------- report

def report(res: dict) -> str:
    L = ["# Is chi(T/W, Qbar) more than W/M(Ibar, chi) composed with Ibar(Qbar, chi)?\n",
         "Robust sigma in %, test EOSs, stable stars with u >= 0.45. `independent`: the EOS deviations of the",
         "two parent relations made independent (residual of Ibar(Qbar, chi) permuted among the EOSs at each",
         "grid node). kappa < 1: the parents' EOS deviations cancel in the composition.\n",
         "| family | stars | R1 chi(Ibar,T/W) | R2 Ibar(Qbar,chi) | R3 direct | R3 composed | R3 independent | "
         "R4 direct | R4 composed | R4 independent | kappa | corr per EOS | R5 chi(Ibar,T/W,Qbar) | R6 Ibar(chi,T/W,Qbar) |",
         "|---" * 14 + "|"]
    for fam, r in res["model_free"].items():
        q = r["quad"]
        q5 = " / ".join(f"{v*100:.3f}" for k, v in q.items() if k.startswith("R5"))
        q6 = " / ".join(f"{v*100:.3f}" for k, v in q.items() if k.startswith("R6"))
        L.append(f"| {fam} | {r['n_test_stars']} | {r['direct']['R1']*100:.3f} | {r['direct']['R2']*100:.3f} | "
                 f"{r['R3']['direct']*100:.3f} | {r['R3']['composed']*100:.3f} | {r['R3']['independent']*100:.3f} | "
                 f"{r['R4']['direct']*100:.3f} | {r['R4']['composed']*100:.3f} | {r['R4']['independent']*100:.3f} | "
                 f"{r['kappa_within_node']:.2f} | {r['corr_per_eos']:+.2f} | {q5} | {q6} |")
    L.append("\n(R5, R6 at the degrees " + ", ".join(sorted({k.split('deg')[1] for k in q})) + ".)")
    if res.get("latent"):
        L += ["\nLatent (median over stars; first-order identity error of R3 / R4 in brackets):\n",
              "| run | family | R1 | R2 | R3 | R3 independent | R4 | R4 independent | cos(r1, a r2) | kappa | identity | "
              "R5 best chi | R6 best Ibar | sqrt(l2/l1) |",
              "|---" * 14 + "|"]
        for lr in res["latent"]:
            for fam, r in lr.items():
                if not isinstance(r, dict):
                    continue
                s = r["scatter"]
                L.append(f"| {Path(lr['run']).name} | {fam} | {s['R1']*100:.3f} | {s['R2']*100:.3f} | {s['R3']*100:.3f} | "
                         f"{r['R3_independent']*100:.3f} | {s['R4']*100:.3f} | {r['R4_independent']*100:.3f} | "
                         f"{r['cos_r1_ar2']:+.2f} | {r['kappa']:.2f} | {r['identity_error_R3']:.1e} / {r['identity_error_R4']:.1e} | "
                         f"{r['R5_best_chi']*100:.3f} | {r['R6_best_Ibar']*100:.3f} | {r['normal_plane_sqrt_l2_l1']:.2f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--family", nargs="*", default=[], help="family prefixes scored separately (and all together)")
    ap.add_argument("--runs", nargs="*", default=[], type=Path)
    ap.add_argument("--deg", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    fams = [None] + list(a.family)
    res = {"frames": a.frames, "deg": a.deg, "model_free": {}, "latent": []}
    stars_all = None
    for fam in fams:
        data, _, st = load_stars(a.frames, fam)
        res["model_free"][fam or "all"] = compose_model_free(st["train"], st["test"], a.deg)
        if fam is None:
            stars_all = (data, st["test"])
        print(f"[{fam or 'all'}] {json.dumps(res['model_free'][fam or 'all']['R3'])}", flush=True)
    for run in a.runs:
        res["latent"].append(latent_for_run(run, stars_all[0], stars_all[1], fams, a.device))
        print(f"[{run}] done", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "composition.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (a.out / "composition.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
