"""QUR engine (PHASE7 §23): every relation among the observables, model-free on RNS frames, together with the
number of EOS numbers it needs.

A relation among a set S of observables (one dependent y, k inputs x, all as logarithms) is fitted in a hierarchy

    ln y = F_0(x) + sum_{j=1}^{m} zeta_{e,j} F_j(x),        m = 0, 1, 2, ...

with polynomials F_j shared by every EOS and zeta_e a few numbers per EOS e. m = 0 is a standard quasi-universal
relation. m = 1 is "universal plus one EOS number": the shape of the EOS dependence is common to all EOSs, only
its amount differs. The scatter against m says how many EOS numbers a relation carries.

Fit: alternating least squares on the train EOSs (F_j given zeta: one linear solve; zeta given F_j: a tiny solve
per EOS), started from the SVD of per-EOS residual fits. Scores, on the test EOSs:
  * m = 0: the relation itself;
  * "measured": zeta_e fitted on half of each test EOS's stars (checkerboard in (x, u)) and scored on the other half,
    i.e. the EOS numbers read off from other stars of the same EOS;
  * "from features": zeta_e predicted from the EOS's static features (c_s^2 and log p on a density grid, M_TOV,
    R_1.4, Lambda_1.4, C_TOV) by ridge regression on the train EOSs; R^2 and the most correlated features say what
    each EOS number is;
  * the floor: each test EOS's own polynomial, fitted and scored the same way. Below it the frames cannot go.
Optionally between families: F_j fitted on one family, zeta measured on another (m >= 1), or F_0 alone (m = 0).

Enumeration: every subset of NAMES with 3 to 5 members, every member as the dependent. Subsets whose monomials
are dependent (exact identities, e.g. MOmega = chi / Ibar) are dropped by a rank test on the exponent vectors, and
those that become exact once C_TOV is given (e.g. {M, R, C}: C = (M/R) C_TOV) are dropped as well.

    python -m src.discovery.engine --frames FRAMES.h5 [--u-min 0.45] [--sizes 3 4 5] [--m-max 2] \
        [--pair FIT:EVAL ...] [--workers 20] --out DIR
    python -m src.discovery.engine --report DIR [DIR ...] --out DIR      # one catalog from several runs

Each finished relation is appended to DIR/relations.jsonl at once, and a rerun with the same --out skips the
relations already there, so a run that hits its time limit loses nothing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from src.discovery.baseline import cheb_features, lstsq
from src.discovery.observables import exponents as obs_exponents
from src.discovery.quad_scan import load, robust

NAMES = ("M", "R", "Rp_Re", "chi", "Ibar", "TW", "M0_M", "C", "Qbar", "Rpc")
# quantities that can be measured or inferred for a real star (dimensionless): compactness M/R_e, the spin parameter
# sigma = Omega^2 R_e^3 / M (mass, radius and spin frequency), chi = J/M^2 = Ibar M Omega, the moment of inertia
# (pulsar timing) and the quadrupole (gravitational waves). With --inputs measurable only these may be inputs;
# anything may be the dependent.
MEASURABLE = ("C", "sigma", "chi", "Ibar", "Qbar")
DEG = {2: (10, 6), 3: (8, 4), 4: (6, 3)}        # inputs -> (degree of F_0, degree of each F_j)
THRESHOLDS = (1e-2, 1e-3, 1e-4)


# ---------------------------------------------------------------------------------------------------------------
# subsets
# ---------------------------------------------------------------------------------------------------------------

def exponent_row(name, channel_names):
    if name == "Rpc":
        return [1.0 if c == "Rp_circ_over_Re" else 0.0 for c in channel_names] + [0.0]
    a, b = obs_exponents(name, channel_names)
    return list(a) + [b]


def classify(subset, channel_names):
    """'exact' (monomials dependent), 'exact_given_ctov' (dependent once C_TOV is known) or 'relation'."""
    E = np.array([exponent_row(n, channel_names) for n in subset])
    if np.linalg.matrix_rank(E, tol=1e-9) < len(subset):
        return "exact"
    ct = [i for i, c in enumerate(channel_names) if c == "C_TOV"] + [E.shape[1] - 1]
    keep = [j for j in range(E.shape[1]) if j not in ct]
    if np.linalg.matrix_rank(E[:, keep], tol=1e-9) < len(subset):
        return "exact_given_ctov"
    return "relation"


def subsets(names, sizes, channel_names):
    out = []
    for k in sizes:
        for S in itertools.combinations(names, k):
            c = classify(S, channel_names)
            out.append((S, c))
    return out


# ---------------------------------------------------------------------------------------------------------------
# the hierarchy fit
# ---------------------------------------------------------------------------------------------------------------

def group_solve(G, r, g, n_groups, ridge=1e-9):
    """Per-group least squares: zeta_g = argmin sum_{i in g} (r_i - G_i . zeta_g)^2, for small m = G.shape[1]."""
    m = G.shape[1]
    N = np.zeros((n_groups, m, m))
    b = np.zeros((n_groups, m))
    np.add.at(N, g, G[:, :, None] * G[:, None, :])
    np.add.at(b, g, G * r[:, None])
    scale = np.trace(N, axis1=1, axis2=2) / m
    N += (ridge * np.where(scale > 0, scale, 1.0))[:, None, None] * np.eye(m)
    return np.linalg.solve(N, b[..., None])[..., 0]


class Hierarchy:
    """ln y = F_0(x) + sum_j zeta_{e,j} F_j(x), Chebyshev polynomials on the training range of x."""

    def __init__(self, d0, d1, m, iters=25, tol=1e-7):
        self.d0, self.d1, self.m, self.iters, self.tol = d0, d1, m, iters, tol

    def _map(self, X):
        return 2.0 * (X - self.lo) / self.span - 1.0

    def P0(self, X):
        return cheb_features(self._map(X), self.d0)

    def P1(self, X):
        return cheb_features(self._map(X), self.d1)

    def fit(self, X, y, g, n_groups):
        self.lo, hi = X.min(0), X.max(0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        P0 = self.P0(X)
        self.c0 = lstsq(P0, y)
        self.C = np.zeros((0, 0))
        self.zeta = np.zeros((n_groups, 0))
        self.history = []
        if self.m == 0:
            return self
        P1 = self.P1(X)
        p1 = P1.shape[1]
        r = y - P0 @ self.c0
        A = per_group_lstsq(P1, r, g, n_groups)                      # (n_groups, p1)
        A -= np.nanmean(A, 0)
        A = np.nan_to_num(A)
        _, S, Vt = np.linalg.svd(A, full_matrices=False)
        C = Vt[: self.m]
        Z = group_solve(P1 @ C.T, r, g, n_groups)
        prev = np.inf
        for _ in range(self.iters):
            Zc = Z - Z.mean(0)                                       # the mean is a part of F_0
            D = np.hstack([P0] + [Zc[g, j:j + 1] * P1 for j in range(self.m)])
            coef = normal_solve(D, y)
            c0, C = coef[: P0.shape[1]], coef[P0.shape[1]:].reshape(self.m, p1)
            Z = group_solve(P1 @ C.T, y - P0 @ c0, g, n_groups)
            loss = float(np.mean((y - P0 @ c0 - np.einsum("nj,nj->n", P1 @ C.T, Z[g])) ** 2))
            self.history.append(loss)
            if prev - loss < self.tol * max(prev, 1e-30):
                break
            prev = loss
        self.c0, self.C, self.zeta = c0, C, Z
        return self

    def base(self, X):
        return self.P0(X) @ self.c0

    def G(self, X):
        return self.P1(X) @ self.C.T if self.m else np.zeros((len(X), 0))

    def predict(self, X, zeta_rows):
        return self.base(X) + (np.einsum("nj,nj->n", self.G(X), zeta_rows) if self.m else 0.0)


def normal_solve(D, y):
    """Least squares through the normal equations with unit-norm columns (several times faster than an SVD for
    the ALS steps; the start, m = 0, keeps the SVD solve)."""
    s = np.linalg.norm(D, axis=0)
    s[s == 0] = 1.0
    A = D / s
    N = A.T @ A
    N[np.diag_indices_from(N)] *= 1.0 + 1e-12
    try:
        c = np.linalg.solve(N, A.T @ y)
    except np.linalg.LinAlgError:
        c = lstsq(A, y)
    return c / s


def per_group_lstsq(P, r, g, n_groups, ridge=1e-8):
    """Each group's own least-squares coefficients on the basis P (p unknowns per group, normal equations)."""
    p = P.shape[1]
    N = np.zeros((n_groups, p, p))
    b = np.zeros((n_groups, p))
    for k in range(n_groups):                        # small p: a loop is cheaper in memory than np.add.at
        s = g == k
        if s.sum() >= p:
            Pk = P[s]
            N[k] = Pk.T @ Pk
            b[k] = Pk.T @ r[s]
        else:
            N[k] = np.eye(p)
    scale = np.trace(N, axis1=1, axis2=2) / p
    N += (ridge * np.where(scale > 0, scale, 1.0))[:, None, None] * np.eye(p)
    return np.linalg.solve(N, b[..., None])[..., 0]


def halves(ix, iu):
    return ((ix + iu) % 2).astype(int)


def measured_residuals(H, X, y, eos, half):
    """zeta of each test EOS fitted on one half of its stars, residuals on the other half."""
    if H.m == 0:
        return y - H.base(X)
    ue, inv = np.unique(eos, return_inverse=True)
    grp = 2 * inv + half
    Z = group_solve(H.G(X), y - H.base(X), grp, 2 * len(ue))
    other = 2 * inv + (1 - half)
    return y - H.predict(X, Z[other])


def floor_residuals(X, y, eos, half, deg):
    """Each test EOS's own polynomial (degree deg, capped by its star count), fitted on one half, scored on the other."""
    lo, hi = X.min(0), X.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    r = np.full(len(y), np.nan)
    for e in np.unique(eos):
        for h in (0, 1):
            fit, sc = (eos == e) & (half == h), (eos == e) & (half != h)
            d = deg
            while d > 1 and cheb_features(np.zeros((1, X.shape[1])), d).shape[1] * 3 > fit.sum():
                d -= 1
            if fit.sum() < 4 or not sc.any():
                continue
            Pf = cheb_features(2.0 * (X[fit] - lo) / span - 1.0, d)
            c = lstsq(Pf, y[fit])
            r[sc] = y[sc] - cheb_features(2.0 * (X[sc] - lo) / span - 1.0, d) @ c
    return r


def ridge_predict(F_tr, Z_tr, F_te, lams=(1e-3, 1e-2, 1e-1, 1.0, 10.0), folds=5, seed=0):
    """Linear ridge regression of the train EOSs' zeta on their features; lambda by k-fold CV."""
    mu, sd = F_tr.mean(0), F_tr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    A, B = (F_tr - mu) / sd, (F_te - mu) / sd
    A1, B1 = np.hstack([np.ones((len(A), 1)), A]), np.hstack([np.ones((len(B), 1)), B])
    fold = np.random.default_rng(seed).permutation(len(A)) % folds
    I = np.eye(A1.shape[1])
    I[0, 0] = 0.0

    def solve(M, Y, lam):
        return np.linalg.solve(M.T @ M + lam * len(M) * I, M.T @ Y)
    best = None
    for lam in lams:
        err = 0.0
        for f in range(folds):
            W = solve(A1[fold != f], Z_tr[fold != f], lam)
            err += float(((A1[fold == f] @ W - Z_tr[fold == f]) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, lam)
    W = solve(A1, Z_tr, best[1])
    return B1 @ W, best[1]


def stats(r):
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return None
    a = np.abs(r)
    return {"robust": robust(r - np.median(r)), "bias": float(np.median(r)), "p99": float(np.quantile(a, 0.99)),
            "max": float(a.max()), "n": int(len(r))}


# ---------------------------------------------------------------------------------------------------------------
# one relation
# ---------------------------------------------------------------------------------------------------------------

_CTX = {}


def stars(names, split, family=None, max_rows=0, seed=0):
    data, lny, base = _CTX["data"], _CTX["lny"], _CTX["base"]
    M = base.copy()
    for n in names:
        M &= np.isfinite(lny[n])
    idx = data.indices(split)
    if family:
        idx = idx[np.array([str(data.eos_ids[i]).startswith(family + "_") for i in idx], bool)]
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        sel = np.sort(np.random.default_rng(seed).choice(len(k), max_rows, replace=False))
        k, ix, iu = k[sel], ix[sel], iu[sel]
    return {n: lny[n][idx[k], ix, iu] for n in names}, idx[k], ix, iu


def relation(task):
    S, dep, opt = task
    ins = tuple(n for n in S if n != dep)
    d0, d1 = DEG[len(ins)]
    tr, eos_tr, _, _ = stars(S, "train", None, opt["max_train"])
    te, eos_te, ix_te, iu_te = stars(S, "test", None, opt["max_test"], seed=1)
    if len(eos_tr) < 2000 or len(np.unique(eos_te)) < 10:
        return None
    Xtr, ytr = np.column_stack([tr[n] for n in ins]), tr[dep]
    Xte, yte = np.column_stack([te[n] for n in ins]), te[dep]
    ue_tr, g_tr = np.unique(eos_tr, return_inverse=True)
    half = halves(ix_te, iu_te)
    feats = _CTX["data"].eos_features
    out = {"subset": list(S), "dep": dep, "inputs": list(ins), "deg": [d0, d1], "n_train": int(len(ytr)),
           "n_test": int(len(yte)), "n_train_eos": int(len(ue_tr)), "n_test_eos": int(len(np.unique(eos_te))),
           "levels": []}
    for m in range(opt["m_max"] + 1):
        t0 = time.time()
        H = Hierarchy(d0, d1, m).fit(Xtr, ytr, g_tr, len(ue_tr))
        lev = {"m": m, "train": stats(ytr - H.predict(Xtr, H.zeta[g_tr]) if m else ytr - H.base(Xtr)),
               "measured": stats(measured_residuals(H, Xte, yte, eos_te, half)), "iters": len(H.history)}
        if m == 0:
            lev["test"] = stats(yte - H.base(Xte))
        elif feats is not None:
            Zf, lam = ridge_predict(feats[ue_tr].astype(float), H.zeta, feats[eos_te].astype(float))
            lev["from_features"] = stats(yte - H.predict(Xte, Zf))
            lev["ridge_lambda"] = lam
            # what is each EOS number: correlation of zeta_j (train EOSs) with each feature
            F = feats[ue_tr].astype(float)
            cors = []
            for j in range(m):
                z = H.zeta[:, j]
                c = [float(np.corrcoef(z, F[:, f])[0, 1]) if F[:, f].std() > 0 else 0.0 for f in range(F.shape[1])]
                top = np.argsort(-np.abs(c))[:3]
                cors.append([[_CTX["feature_names"][f], round(c[f], 3)] for f in top])
            lev["zeta_features"] = cors
        lev["seconds"] = round(time.time() - t0, 2)
        out["levels"].append(lev)
    out["floor"] = stats(floor_residuals(Xte, yte, eos_te, half, d0))
    out["transfer"] = []
    best0 = out["levels"][0]["test"]["robust"] if out["levels"][0].get("test") else np.inf
    if opt["pairs"] and best0 < opt["transfer_below"]:
        for pair in opt["pairs"]:
            f, e = (None if x == "ALL" else x for x in pair.split(":"))
            trf, eos_f, _, _ = stars(S, "train", f, opt["max_train"])
            tee, eos_e, ixe, iue = stars(S, "test", e, opt["max_test"], seed=1)
            if len(eos_f) < 2000 or len(np.unique(eos_e)) < 10:
                continue
            Xf, yf = np.column_stack([trf[n] for n in ins]), trf[dep]
            Xe, ye = np.column_stack([tee[n] for n in ins]), tee[dep]
            uf, gf = np.unique(eos_f, return_inverse=True)
            row = {"fit": f or "ALL", "eval": e or "ALL"}
            for m in range(min(opt["m_max"], 1) + 1):
                H = Hierarchy(d0, d1, m).fit(Xf, yf, gf, len(uf))
                lo_ok = ((Xe >= H.lo) & (Xe <= H.lo + H.span)).all(1)          # inside the fitted range
                res = measured_residuals(H, Xe, ye, eos_e, halves(ixe, iue))
                row[f"m{m}"] = stats(np.where(lo_ok, res, np.nan))
                row[f"m{m}_inside"] = float(lo_ok.mean())
            out["transfer"].append(row)
    return out


def best_scatter(r, m):
    lev = r["levels"][m] if m < len(r["levels"]) else None
    if lev is None:
        return np.inf
    s = lev.get("test") if m == 0 else lev.get("measured")
    return s["robust"] if s else np.inf


# ---------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------

def label(r):
    return f"{r['dep']}({', '.join(r['inputs'])})"


def pct(v, f=".3f"):
    return "—" if v is None or not np.isfinite(v) else format(100 * v, f)


def report(res) -> str:
    rows = [r for r in res["relations"] if r]
    m_max = res["m_max"]
    L = [f"# QUR engine: `{Path(res['frames']).name}`, u ≥ {res['u_min']}", "",
         f"{len(rows)} relations (dependent and inputs) from {res['n_subsets']} subsets of {', '.join(res['names'])}; "
         f"{res['n_exact']} exact identities and {res['n_exact_ctov']} subsets that are exact given C_TOV left out. "
         "Robust σ of the relative error of the dependent, test EOSs, %. m = number of EOS numbers; "
         "m ≥ 1 'measured': read off from the other half of the same EOS's stars.", "",
         "## How many relations reach a given scatter (best dependent per subset)", "",
         "| scatter below | " + " | ".join(f"m = {m}" for m in range(m_max + 1)) + " | floor |", "|---" * (m_max + 3) + "|"]
    by_sub = {}
    for r in rows:
        by_sub.setdefault(frozenset(r["subset"]), []).append(r)
    for th in THRESHOLDS:
        cells = []
        for m in range(m_max + 1):
            cells.append(str(sum(1 for rs in by_sub.values() if min(best_scatter(r, m) for r in rs) < th)))
        fl = sum(1 for rs in by_sub.values() if min((r["floor"] or {}).get("robust", np.inf) for r in rs) < th)
        L.append(f"| {100 * th:g} % | " + " | ".join(cells) + f" | {fl} |")
    for m in range(m_max + 1):
        best = sorted(((min(rs, key=lambda r: best_scatter(r, m)), k) for k, rs in by_sub.items()),
                      key=lambda t: best_scatter(t[0], m))
        L += ["", f"## The 25 tightest subsets at m = {m}", "",
              "| relation | members | " + " | ".join(f"m = {j}" for j in range(m_max + 1)) +
              " | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |",
              "|---" * (m_max + 7) + "|"]
        for r, _ in best[:25]:
            lv = r["levels"]
            cells = [pct(best_scatter(r, j)) for j in range(m_max + 1)]
            ff = lv[1].get("from_features") if len(lv) > 1 else None
            zf = ", ".join(f"{n} {c:+.2f}" for n, c in lv[1].get("zeta_features", [[]])[0]) if len(lv) > 1 else ""
            tr = "; ".join(f"{t['fit']}→{t['eval']}: {pct((t.get('m0') or {}).get('robust'))}, "
                           f"{pct((t.get('m1') or {}).get('robust'))}" for t in r["transfer"])
            L.append(f"| {label(r)} | {len(r['subset'])} | " + " | ".join(cells) +
                     f" | {pct((r['floor'] or {}).get('robust'))} | {pct((ff or {}).get('robust'))} | {zf} | {tr} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames")
    ap.add_argument("--report", nargs="+", type=Path, metavar="DIR", help="only write one catalog from these runs")
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--sizes", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--names", nargs="+", default=list(NAMES))
    ap.add_argument("--inputs", nargs="+", default=None, metavar="NAME",
                    help="only these may be inputs ('measurable' = C, sigma, chi, Ibar, Qbar); any member may be the dependent")
    ap.add_argument("--m-max", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=150_000)
    ap.add_argument("--max-test", type=int, default=150_000)
    ap.add_argument("--pair", nargs="*", default=[], metavar="FIT:EVAL", help="family prefixes; ALL = every family")
    ap.add_argument("--transfer-below", type=float, default=1e-2, help="transfer only relations whose m = 0 scatter "
                    "is below this")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N relations (testing)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.report:
        return write_report([json.loads((d / "run.json").read_text()) for d in a.report],
                            [d / "relations.jsonl" for d in a.report], a.out)
    if not a.frames:
        ap.error("--frames is required")
    from src.discovery.shape_relations import add_circ_logs
    data, lny, base = load(a.frames, a.u_min)
    add_circ_logs(lny, data)
    names = [n for n in a.names if n in lny]
    _CTX.update(data=data, lny=lny, base=base, feature_names=list(data.feature_names or []))
    subs = subsets(names, a.sizes, data.channel_names)
    opt = {"m_max": a.m_max, "max_train": a.max_train, "max_test": a.max_test, "pairs": a.pair,
           "transfer_below": a.transfer_below}
    allowed = None
    if a.inputs:
        allowed = set(MEASURABLE) if a.inputs == ["measurable"] else set(a.inputs)
    tasks = [(S, dep, opt) for S, c in subs if c == "relation" for dep in S
             if allowed is None or all(n in allowed for n in S if n != dep)]
    if a.limit:
        tasks = tasks[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"frames": a.frames, "u_min": a.u_min, "names": names, "m_max": a.m_max, "sizes": a.sizes,
            "n_subsets": sum(c == "relation" for _, c in subs), "n_exact": sum(c == "exact" for _, c in subs),
            "n_exact_ctov": sum(c == "exact_given_ctov" for _, c in subs), "deg": {str(k): v for k, v in DEG.items()},
            "pairs": a.pair, "inputs": sorted(allowed) if allowed else None}
    (a.out / "run.json").write_text(json.dumps(meta, indent=1))
    jl = a.out / "relations.jsonl"
    done = set()
    if jl.exists():
        for line in jl.read_text().splitlines():
            r = json.loads(line)
            done.add((tuple(r["subset"]), r["dep"]))
    todo = [t for t in tasks if (tuple(t[0]), t[1]) not in done]
    print(f"{len(tasks)} relations from {meta['n_subsets']} subsets, {len(done)} already done; workers {a.workers}",
          flush=True)
    t0 = time.time()
    with jl.open("a") as fh:
        def keep(i, task, r):
            fh.write(json.dumps(r if r else {"subset": list(task[0]), "dep": task[1], "skipped": True}) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)
        if a.workers > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(a.workers) as pool:
                for i, (task, r) in enumerate(pool.imap_unordered(_run_task, todo, chunksize=1)):
                    keep(i, task, r)
        else:
            for i, task in enumerate(todo):
                keep(i, task, relation(task))
    return write_report([meta], [jl], a.out)


def _run_task(task):
    return task, relation(task)


def write_report(metas, files, out):
    rels = []
    for f in files:
        rels += [r for r in (json.loads(x) for x in f.read_text().splitlines()) if not r.get("skipped")]
    m0 = metas[0]
    res = {**m0, "sizes": sorted({s for m in metas for s in m["sizes"]}),
           "n_subsets": sum(m["n_subsets"] for m in metas), "n_exact": sum(m["n_exact"] for m in metas),
           "n_exact_ctov": sum(m["n_exact_ctov"] for m in metas), "relations": rels}
    out.mkdir(parents=True, exist_ok=True)
    (out / "engine.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (out / "engine.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
