"""The remaining Phase 7 controls (plan 7.4): dependence measures, twin-star EOSs, and the
linear-deviation picture of Hu, Gao & Shao.

    python -m src.discovery.extra_controls dependence RUN_DIR [--search search_deg12_cheb]
    python -m src.discovery.extra_controls twins RUN_DIR
    python -m src.discovery.extra_controls hgs RUN_DIR

dependence  Manoharan & Kokkotas (2024) rank pairs by distance correlation and mutual information.
            Both are computed on the RNS stars of the test EOS (pooled) for every pair on the static
            and the Kepler row, and compared with the model-free scatter and the latent score of the
            same pair (RUN_DIR/<search>/search.json). A dependence measure rewards any tight
            relation, including ones that are tight only because both members follow x; the
            scatter at fixed other member does not, so the two rankings need not agree.
twins       EOS with a branch switch of the critical line (frames' ``crit_line_branch_switch``, two
            static maxima) are the known breaking case. For the top relations: model-free residuals
            (fit on the train EOS without a switch) of the switch EOS against ordinary test EOS, by
            x / x_crit(u); and the latent score at each EOS's own code (learned codes for train EOS,
            fitted codes for test EOS), over the same stars.
hgs         Hu, Gao & Shao (2026) write an EOS-induced deviation from a universal curve as
            delta y_dep - K delta y_other: the change minus its slide along the curve. To first
            order the score predicts each EOS's deviation as r_lin = (n . dy/dz)(z - z_mean) / n_dep,
            n the normal of the stars' surface. It is checked against the model-free residual r of
            every test star (correlation, slope), against the naive prediction without the
            projection (dy_dep/dz)(z - z_mean), for {Ibar, C} on the slow-rotation row u = 0.2
            (Ibar is not defined on the static row) and, as 2-D examples, for chi(Ibar, T/W) and
            Ibar(C, chi).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from src.discovery.baseline import poly_fit_predict
from src.discovery.observables import available, candidate_subsets, static_names, u_min
from src.discovery.score import decoder_log_jacobians, observable_logs, sqrtm_psd, triple_score
from src.discovery.search import N_MIN, _data_logs, _spearman, fit_ctov_head, rotating_rows


# ---------------------------------------------------------------- shared set-up
class World:
    """A decoder run with codes for its train and test EOS, the RNS logs of every observable and the
    C_TOV head, as the search uses them."""

    def __init__(self, run: Path, device: str = "cpu"):
        from src.data.frames import load_frames
        from src.discovery.representations import DecoderRep
        from src.train import load_model
        frames = load_model(Path(run) / "last.pt")[1]["config"]["data"]["path"]
        self.rep = rep = DecoderRep(run, load_frames(frames), device)
        self.frames_path = frames
        d = self.data = rep.data
        with h5py.File(frames, "r") as h:
            self.stable = h["stable_mask"][()].astype(bool)
            self.switch = h["crit_line_branch_switch"][()].astype(bool) if "crit_line_branch_switch" in h else None
            self.x_crit = h["x_crit"][()] if "x_crit" in h else None
        self.names = rep.channel_names
        self.ln_ctov = np.log(d.eos_features[:, d.feature_names.index("C_TOV")].astype(float))
        pos = {e: i for i, e in enumerate(d.eos_ids)}
        self.tr = np.array([pos[e] for e in rep.train_ids])
        self.te = np.array([pos[e] for e in rep.test_ids])
        self.code = {**{i: rep.Z[k] for k, i in enumerate(self.tr)}, **{i: rep.Zte[k] for k, i in enumerate(self.te)}}
        self.z_mean = rep.Z.mean(0)
        self.Sh = sqrtm_psd(np.cov(rep.Z, rowvar=False))
        self.head, self.head_grad, _ = fit_ctov_head(rep.Z, self.ln_ctov[self.tr])
        self.T = _data_logs(d.frames, self.names, np.arange(d.n_eos), self.ln_ctov)

    def stars(self, eos_idx, umask):
        M = self.stable & self.data.valid_mask & umask[None, None, :]
        sel = np.zeros(self.data.n_eos, bool)
        sel[eos_idx] = True
        return np.nonzero(M & sel[:, None, None])

    def latent(self, k, ix, iu, obs):
        Z = np.stack([self.code[i] for i in k])
        vals, J = decoder_log_jacobians(self.rep.model.decoder, self.rep.mean, self.rep.std, Z,
                                        self.data.x[ix], self.data.u[iu], device=self.rep.device)
        return observable_logs(vals, J, self.names, self.head(Z), self.head_grad(Z), obs), Z

    def true(self, n, k, ix, iu):
        return self.T[n][k, ix, iu]


def _robust(r):
    r = r[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) > 10 else float("nan")


# ---------------------------------------------------------------- dependence
def dcor(a, b):
    """Distance correlation of two 1-D samples (Szekely et al. 2007)."""
    def centred(x):
        D = np.abs(x[:, None] - x[None, :])
        return D - D.mean(0) - D.mean(1)[:, None] + D.mean()
    A, B = centred(a), centred(b)
    dc = (A * B).mean()
    return float(np.sqrt(max(dc, 0) / np.sqrt((A * A).mean() * (B * B).mean())))


def ksg_mi(a, b, k: int = 3):
    """Mutual information in nats, Kraskov-Stoegbauer-Grassberger estimator 1 (max-norm)."""
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    P = np.column_stack([a, b])
    eps = cKDTree(P).query(P, k + 1, p=np.inf)[0][:, k]
    na = cKDTree(a[:, None]).query_ball_point(a[:, None], eps - 1e-12, p=np.inf, return_length=True) - 1
    nb = cKDTree(b[:, None]).query_ball_point(b[:, None], eps - 1e-12, p=np.inf, return_length=True) - 1
    return float(digamma(k) + digamma(len(a)) - np.mean(digamma(na + 1) + digamma(nb + 1)))


def run_dependence(w: World, run: Path, search_tag: str, n_dcor: int = 3000, n_mi: int = 8000, seed: int = 0) -> dict:
    sj = json.loads((Path(run) / search_tag / "search.json").read_text())
    rng = np.random.default_rng(seed)
    u = w.data.u
    out = {}
    for reg, umask, obs in (("static", u == 0, static_names(w.names)), ("kepler", u == 1.0, available(w.names))):
        k, ix, iu = w.stars(w.te, umask)
        cand = {tuple(r["subset"]): r for r in sj["regions"][reg]["candidates"]}
        rows = []
        for S in candidate_subsets(obs, 2):
            a, b = w.true(S[0], k, ix, iu), w.true(S[1], k, ix, iu)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            i1 = rng.choice(len(a), min(n_dcor, len(a)), replace=False)
            i2 = rng.choice(len(a), min(n_mi, len(a)), replace=False)
            c = cand.get(S) or cand.get(S[::-1])
            rows.append({"pair": list(S), "dcor": dcor(a[i1], b[i1]), "mi": ksg_mi(a[i2], b[i2]),
                         "model_free": c["data_scatter"] if c else None, "latent": c["latent_scatter"] if c else None})
        ok = [r for r in rows if r["model_free"] is not None]
        out[reg] = {"n_stars": int(len(k)), "pairs": sorted(rows, key=lambda r: -r["mi"]),
                    "spearman_dcor_vs_model_free": _spearman([-r["dcor"] for r in ok], [r["model_free"] for r in ok]),
                    "spearman_mi_vs_model_free": _spearman([-r["mi"] for r in ok], [r["model_free"] for r in ok]),
                    "spearman_mi_vs_latent": _spearman([-r["mi"] for r in ok], [r["latent"] for r in ok]),
                    "top3": {"model_free": [r["pair"] for r in sorted(ok, key=lambda r: r["model_free"])[:3]],
                             "latent": [r["pair"] for r in sorted(ok, key=lambda r: r["latent"])[:3]],
                             "dcor": [r["pair"] for r in sorted(ok, key=lambda r: -r["dcor"])[:3]],
                             "mi": [r["pair"] for r in sorted(ok, key=lambda r: -r["mi"])[:3]]}}
    return out


# ---------------------------------------------------------------- twins
TOP = [(("chi", "Ibar", "TW"), "chi"), (("Ibar", "M0_M", "C"), "M0_M"), (("Rp_Re", "TW", "M0_M"), "Rp_Re"),
       (("Ibar", "C", "chi"), "Ibar")]
REL_BANDS = (0.0, 0.6, 0.8, 0.9, 1.0, 1.5)        # x / x_crit(u)


def run_twins(w: World, deg: int = 12, cap: int = 400_000) -> dict:
    if w.switch is None or w.x_crit is None:
        raise ValueError("frames have no crit_line_branch_switch / x_crit")
    u, x = w.data.u, w.data.x
    rot = rotating_rows(u)
    tw = np.nonzero(w.switch)[0]
    tw = tw[np.isin(tw, np.concatenate([w.tr, w.te]))]             # those with a code
    ordinary_te = w.te[~w.switch[w.te]]
    fit_tr = w.tr[~w.switch[w.tr]]
    res = {"n_switch_with_code": int(len(tw)), "n_switch_total": int(w.switch.sum()),
           "n_ordinary_test": int(len(ordinary_te)), "bands_x_over_xcrit": list(REL_BANDS), "relations": {}}
    for S, dep in TOP:
        if any(n not in available(w.names) for n in S):
            continue
        others = [n for n in S if n != dep]
        umask = rot & (u >= u_min(S) - 1e-9)
        kt, ixt, iut = w.stars(fit_tr, umask)
        st = max(1, len(kt) // cap + 1)
        kt, ixt, iut = kt[::st], ixt[::st], iut[::st]
        Ytr = w.true(dep, kt, ixt, iut)
        Xtr = np.column_stack([w.true(o, kt, ixt, iut) for o in others])
        rel = {}
        for grp, eos in (("switch", tw), ("ordinary_test", ordinary_te)):
            k, ix, iu = w.stars(eos, umask)
            r = w.true(dep, k, ix, iu) - poly_fit_predict(Ytr, Xtr, np.column_stack([w.true(o, k, ix, iu) for o in others]), deg)
            xc = w.x_crit[k, iu]
            q = x[ix] / np.where(np.isfinite(xc) & (xc > 0), xc, np.nan)
            L, _ = w.latent(k, ix, iu, list(S))
            sc = triple_score([L[n][1] for n in S], w.Sh)
            i = S.index(dep)
            lat = np.where(np.isfinite(sc["disp"]) & (sc["sv_ratio"] > 1e-3) & (sc["n_abs"][:, i] >= N_MIN),
                           sc["scatter"][:, i], np.nan)
            floor = L[dep][0] - w.true(dep, k, ix, iu)
            bands = []
            for lo, hi in zip(REL_BANDS[:-1], REL_BANDS[1:]):
                s = (q >= lo) & (q < hi)
                if s.sum() > 10:
                    bands.append({"lo": lo, "hi": hi, "n": int(s.sum()), "model_free_robust": _robust(r[s]),
                                  "model_free_p95": float(np.nanquantile(np.abs(r[s]), 0.95)),
                                  "latent_median": float(np.nanmedian(lat[s])),
                                  "decoder_floor_robust": _robust(floor[s])})
            per_eos = [float(np.nanquantile(np.abs(r[k == e]), 0.95)) for e in np.unique(k)]
            rel[grp] = {"n_stars": int(len(k)), "model_free_robust": _robust(r), "model_free_p95": float(np.nanquantile(np.abs(r), 0.95)),
                        "latent_median": float(np.nanmedian(lat)), "decoder_floor_robust": _robust(floor),
                        "per_eos_p95_median": float(np.median(per_eos)), "bands": bands}
        res["relations"][f"{dep}({', '.join(others)})"] = rel
    return res


# ---------------------------------------------------------------- Hu, Gao & Shao
HGS_CASES = [("slow-rotation row u = 0.2", ("Ibar", "C"), "Ibar", "row1"),
             ("2-D", ("chi", "Ibar", "TW"), "chi", "2d"),
             ("2-D", ("Ibar", "C", "chi"), "Ibar", "2d")]
X_BANDS = (0.3, 0.6, 0.9, 1.31)


def run_hgs(w: World, deg: int = 12, cap: int = 400_000) -> dict:
    u = w.data.u
    out = []
    for where, S, dep, reg in HGS_CASES:
        umask = (np.arange(len(u)) == 1) if reg == "row1" else rotating_rows(u)
        others = [n for n in S if n != dep]
        kt, ixt, iut = w.stars(w.tr, umask)
        st = max(1, len(kt) // cap + 1)
        kt, ixt, iut = kt[::st], ixt[::st], iut[::st]
        k, ix, iu = w.stars(w.te, umask)
        Xte = np.column_stack([w.true(o, k, ix, iu) for o in others])
        r = w.true(dep, k, ix, iu) - poly_fit_predict(w.true(dep, kt, ixt, iut),
                                                      np.column_stack([w.true(o, kt, ixt, iut) for o in others]), Xte, deg)
        L, Z = w.latent(k, ix, iu, list(S))
        J = np.stack([L[n][1] for n in S], 1)                       # (P, k, 2 + d)
        if len(S) == 2:
            t = J[:, :, 0]
            n = np.stack([-t[:, 1], t[:, 0]], 1)
        else:
            n = np.cross(J[:, :, 0], J[:, :, 1])
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        i = S.index(dep)
        dz = Z - w.z_mean
        nB = np.einsum("pi,pid->pd", n, J[:, :, 2:])
        r_lin = (nB * dz).sum(1) / n[:, i]                          # change minus slide along the surface
        r_naive = (J[:, i, 2:] * dz).sum(1)                         # change alone
        ok = np.isfinite(r) & np.isfinite(r_lin) & np.isfinite(r_naive) & (np.abs(n[:, i]) >= N_MIN)

        def fit(a, b):
            a, b = a - np.mean(a), b - np.mean(b)
            return {"corr": float(np.corrcoef(a, b)[0, 1]), "slope": float((a * b).sum() / (a * a).sum()),
                    "explained": float(1 - np.var(b - a * (a * b).sum() / (a * a).sum()) / np.var(b))}

        row = {"where": where, "subset": list(S), "dependent": dep, "n_stars": int(ok.sum()),
               "model_free_robust": _robust(r[ok]), "projected": fit(r_lin[ok], r[ok]), "naive": fit(r_naive[ok], r[ok]),
               "by_x": []}
        xv = w.data.x[ix]
        for lo, hi in zip(X_BANDS[:-1], X_BANDS[1:]):
            s = ok & (xv >= lo) & (xv < hi)
            if s.sum() > 50:
                row["by_x"].append({"lo": lo, "hi": hi, "n": int(s.sum()), "projected": fit(r_lin[s], r[s]),
                                    "naive": fit(r_naive[s], r[s])})
        out.append(row)
    return {"cases": out}


# ---------------------------------------------------------------- reports
def _pct(v):
    return "—" if v is None or not np.isfinite(v) else f"{100 * v:.3f}"


def report(kind, res, run) -> str:
    L = [f"# Phase 7 extra controls ({kind}): `{run}`", ""]
    if kind == "dependence":
        for reg, d in res.items():
            L += [f"## {reg} row ({d['n_stars']} stars, test EOS)", "",
                  f"- Spearman, model-free scatter vs 1 − dCor: {d['spearman_dcor_vs_model_free']:.3f}; vs −MI: "
                  f"{d['spearman_mi_vs_model_free']:.3f}; latent vs −MI: {d['spearman_mi_vs_latent']:.3f}",
                  "- top 3: " + "; ".join(f"{m}: " + ", ".join("–".join(p) for p in v) for m, v in d["top3"].items()), "",
                  "| pair | dCor | MI (nats) | model-free % | latent % |", "|---|---|---|---|---|"]
            for r in d["pairs"]:
                L.append(f"| {'–'.join(r['pair'])} | {r['dcor']:.4f} | {r['mi']:.2f} | {_pct(r['model_free'])} | {_pct(r['latent'])} |")
            L.append("")
    elif kind == "twins":
        L += [f"- EOS with a critical-line branch switch: {res['n_switch_total']} ({res['n_switch_with_code']} with a code); "
              f"ordinary test EOS: {res['n_ordinary_test']}", "",
              "| relation | group | stars | model-free robust % | p95 % | per-EOS p95, median % | latent % | decoder floor % |",
              "|---|---|---|---|---|---|---|---|"]
        for rel, g in res["relations"].items():
            for grp, v in g.items():
                L.append(f"| {rel} | {grp} | {v['n_stars']} | {_pct(v['model_free_robust'])} | {_pct(v['model_free_p95'])} | "
                         f"{_pct(v['per_eos_p95_median'])} | {_pct(v['latent_median'])} | {_pct(v['decoder_floor_robust'])} |")
        L += ["", "By x / x_crit(u) (model-free robust % / latent %):", "",
              "| relation | group | " + " | ".join(f"{a}–{b}" for a, b in zip(REL_BANDS[:-1], REL_BANDS[1:])) + " |",
              "|---|---|" + "---|" * (len(REL_BANDS) - 1)]
        for rel, g in res["relations"].items():
            for grp, v in g.items():
                cells = {(b["lo"], b["hi"]): f"{_pct(b['model_free_robust'])} / {_pct(b['latent_median'])}" for b in v["bands"]}
                L.append(f"| {rel} | {grp} | " + " | ".join(cells.get((a, b), "—") for a, b in zip(REL_BANDS[:-1], REL_BANDS[1:])) + " |")
    else:
        L += ["Per-star model-free residual r against the first-order prediction from the score: projected",
              "(change minus slide along the relation, Hu–Gao–Shao) and naive (change alone). corr / slope / explained variance:", "",
              "| where | relation | stars | model-free robust % | projected | naive |", "|---|---|---|---|---|---|"]
        f = lambda d: f"{d['corr']:.3f} / {d['slope']:.2f} / {d['explained']:.2f}"
        for c in res["cases"]:
            rel = f"{c['dependent']}({', '.join(n for n in c['subset'] if n != c['dependent'])})"
            L.append(f"| {c['where']} | {rel} | {c['n_stars']} | {_pct(c['model_free_robust'])} | {f(c['projected'])} | {f(c['naive'])} |")
        L += ["", "By x (projected corr / naive corr):", ""]
        for c in res["cases"]:
            rel = f"{c['dependent']}({', '.join(n for n in c['subset'] if n != c['dependent'])})"
            L.append(f"- {c['where']}, {rel}: " + "; ".join(
                f"x {b['lo']}–{b['hi']}: {b['projected']['corr']:.3f} / {b['naive']['corr']:.3f}" for b in c["by_x"]))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("dependence", "twins", "hgs"))
    ap.add_argument("run", type=Path)
    ap.add_argument("--search", default="search_deg12_cheb", help="dependence: the search to compare with")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    w = World(a.run, a.device)
    res = run_dependence(w, a.run, a.search) if a.kind == "dependence" else run_twins(w) if a.kind == "twins" else run_hgs(w)
    out = a.out or a.run / f"extra_{a.kind}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.kind}.json").write_text(json.dumps(res, indent=1))
    md = report(a.kind, res, a.run)
    (out / f"{a.kind}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
