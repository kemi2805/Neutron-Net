"""Does the latent predict which sets of four observables are tightest, before anything is fitted? (PHASE7 §20.4)

So far the four-observable relation chi(Ibar, T/W, Qbar) was found by network-free fits and the latent only
confirmed it. This is the test of the method itself: the decoder alone ranks every set of four observables,
that ranking is written to disk, and only then are the same sets fitted on the RNS frames.

Score (codimension 2). Four log-observables on the 2-D domain form a 2-D surface in 4-D; the EOS response
dy/dz has a 2-D normal part. For a dependent member i, the tightest relation y_i = F(others) the decoder
allows at one star is the covector w in the normal plane with w_i = 1 and the smallest population spread:

    scatter_i = 1 / sqrt(c^T C^-1 c),   C = D D^T,   D = N^T (dy/dz) Sigma^(1/2),   c = N^T e_i,

N an orthonormal basis of the normal plane, Sigma the covariance of the training codes. With w* = N C^-1 c /
(c^T C^-1 c), the member is "resolvable" where its share of the covector, 1/|w*|, is >= N_MIN (the triple
score's |n_i| >= N_MIN). Nothing is fitted to the observables: the number comes from the decoder's Jacobians.
Reported per (subset, dependent): the median over resolvable test stars, as in the triple search.

Three steps, kept apart so that the prediction exists before the measurement:
    latent   the decoder's scatter of every quadruple and every triple, for each dependent member
    measure  polynomial fits (degree 8 quadruples, 12 triples) of the same relations on the RNS frames:
             train EOSs fit, test EOSs score, robust sigma (quad_scan.score)
    compare  rank correlations, the gain of each fourth member over the best triple, top lists

Extra fourth members (--extra) are tried only on the FOCUS triples: Omega/Omega_K and eta (left out of the
search: coordinates at mass shedding) and the EOS constant ln C_TOV (from the head on the codes).

Frames with the circumferential-type axis ratio (channel Rp_circ_over_Re) can add it to the enumeration with
--names M R Rp_Re chi Ibar TW M0_M C Qbar Rpc (latent and measure alike; PHASE7 section 26).

    python -m src.discovery.quad_search latent RUN_DIR --frames F.h5 --out DIR [--u-min 0.45]
    python -m src.discovery.quad_search measure --frames F.h5 --out DIR [--u-min 0.45] [--deg 8]
    python -m src.discovery.quad_search compare --measured DIR/measured.json --latent A/latent.json B/latent.json --out DIR
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.observables import CTOV_CHANNEL, EXTRA, OBSERVABLES, exponents

QUAD_NAMES = ("M", "R", "Rp_Re", "chi", "Ibar", "TW", "M0_M", "C", "Qbar")
EXTRAS = ("OmK", "eta", "lnCTOV")
FOCUS = (("chi", ("Ibar", "TW")), ("Ibar", ("chi", "Qbar")), ("Qbar", ("chi", "Ibar")))
N_MIN = 0.1


def quad_score(Jys, sigma_half: np.ndarray, eps: float = 1e-12) -> dict:
    """Codimension-2 score of four observables on the 2-D domain. Jys: four arrays (P, 2 + d).
    Returns scatter (P, 4): each member's tightest scatter at fixed other three; resolv (P, 4): its share of
    the optimal covector; sv_ratio (P,): the tangent's singular-value ratio; lam_ratio (P,): sqrt of the
    eigenvalue ratio of the normal-plane covariance (0: the EOS moves the star along one normal direction)."""
    J = np.stack([np.asarray(j, float) for j in Jys], 1)                 # (P, 4, 2 + d)
    P = len(J)
    out = {"scatter": np.full((P, 4), np.nan), "resolv": np.full((P, 4), np.nan),
           "sv_ratio": np.full(P, np.nan), "lam_ratio": np.full(P, np.nan)}
    fin = np.isfinite(J).all((1, 2))
    if not fin.any():
        return out
    A, B = J[fin][:, :, :2], J[fin][:, :, 2:]
    U, s, _ = np.linalg.svd(A, full_matrices=True)
    Nn = U[:, :, 2:]                                                     # (P, 4, 2) normal plane
    D = np.einsum("pin,pid->pnd", Nn, B) @ sigma_half
    lam, V = np.linalg.eigh(D @ np.transpose(D, (0, 2, 1)))              # ascending
    lam = np.clip(lam, 0.0, None)
    lam_f = np.maximum(lam, eps * lam[:, 1:2]) + 1e-300                  # an exact relation: scatter -> ~0, not 0/0
    cv = np.einsum("pin,pnk->pik", Nn, V)                                # (P, 4, 2): e_i along the eigen-directions
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (cv ** 2 / lam_f[:, None, :]).sum(2)                         # c^T C^-1 c
        a = np.sqrt((cv ** 2 / lam_f[:, None, :] ** 2).sum(2))           # |C^-1 c|
        out["scatter"][fin] = 1.0 / np.sqrt(q)
        out["resolv"][fin] = q / a
        out["sv_ratio"][fin] = s[:, 1] / s[:, 0]
        out["lam_ratio"][fin] = np.sqrt(lam[:, 0] / lam[:, 1])
    return out


def data_logs(frames, channel_names, ln_ctov, names):
    """ln y of the named observables from RNS frames: name -> (K, Nx, Nu). 'lnCTOV' is the EOS constant."""
    lnf = np.log(np.where(frames > 0, frames, np.nan))
    out = {}
    for n in names:
        if n == "lnCTOV":
            out[n] = np.broadcast_to(ln_ctov[:, None, None], lnf[:, 0].shape)
            continue
        a, b = exponents(n, channel_names)
        a = np.asarray(a)
        use = a != 0
        out[n] = np.einsum("c,kcxu->kxu", a[use], lnf[:, use]) + b * ln_ctov[:, None, None]
    return out


def usable(names, channel_names):
    table = {**OBSERVABLES, **EXTRA}
    return [n for n in names if n == "lnCTOV" or set(table[n][0]) <= set(channel_names)]


def subsets(names, extras, focus=FOCUS):
    """All quadruples and triples of `names`, plus the FOCUS triples with each extra as a fourth member."""
    quads = [tuple(S) for S in itertools.combinations(names, 4)]
    tris = [tuple(S) for S in itertools.combinations(names, 3)]
    fq = []
    for dep, ins in focus:
        if all(n in names for n in (dep,) + tuple(ins)):
            fq += [((dep,) + tuple(ins) + (x,), dep) for x in extras]
    return quads, tris, fq


def _stat(v, sel):
    if sel.sum() <= 10:
        return None, None
    return float(np.nanmedian(v[sel])), float(np.nanquantile(v[sel], 0.9))


def latent(rep, frames_path: str, u_min: float = 0.45, names=QUAD_NAMES, extras=EXTRAS, subsample: int = 1) -> dict:
    """The decoder's scatter of every quadruple and triple of `names`, per dependent member (test EOSs)."""
    from src.discovery.score import observable_logs, sqrtm_psd, triple_score
    from src.discovery.search import fit_ctov_head, rotating_rows
    data = rep.data
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()].astype(bool)
    chan = rep.channel_names
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    ln_ctov_true = np.log(data.eos_features[:, data.feature_names.index("C_TOV")].astype(float))
    tr_idx = np.array([pos[e] for e in rep.train_ids])
    te_idx = np.array([pos[e] for e in rep.test_ids])
    Sh = sqrtm_psd(np.cov(rep.Z, rowvar=False))
    head, head_grad, _ = fit_ctov_head(rep.Z, ln_ctov_true[tr_idx])
    ln_c, dln_c = head(rep.Zte), head_grad(rep.Zte)
    names = usable(names, chan)
    extras = usable(extras, chan)
    M = stable & data.valid_mask & rotating_rows(data.u)[None, None, :] & (data.u >= u_min - 1e-9)[None, None, :]
    k_te, ix, iu = np.nonzero(M[te_idx])
    if subsample > 1:
        k_te, ix, iu = k_te[::subsample], ix[::subsample], iu[::subsample]
    vals, J = rep.log_jacobians(k_te, ix, iu)
    obs = [n for n in names + extras if n != "lnCTOV"]
    L = observable_logs(vals, J, chan, ln_c[k_te], dln_c[k_te], obs)
    if "lnCTOV" in extras and CTOV_CHANNEL in chan:       # the decoder's own C_TOV(z)
        L["lnCTOV"] = observable_logs(vals, J, chan, ln_c[k_te], dln_c[k_te], ["CTOV"])["CTOV"]
    elif "lnCTOV" in extras:                              # the head on the codes
        L["lnCTOV"] = (ln_c[k_te], np.concatenate([np.zeros((len(k_te), 2)), dln_c[k_te]], 1))
    true = data_logs(data.frames[te_idx], chan, ln_ctov_true[te_idx], names + extras)
    true = {n: v[k_te, ix, iu] for n, v in true.items()}
    names = [n for n in names if np.isfinite(true[n]).any()]             # e.g. no Q_bar values in EOS/106
    have = {n: np.isfinite(true[n]) & np.isfinite(L[n][1]).all(1) for n in names + extras}
    floor = {n: float(np.sqrt(np.nanmean((L[n][0] - true[n]) ** 2))) for n in names + extras}
    quads, tris, fq = subsets(names, extras)
    res = {"run": rep.label, "frames": str(frames_path), "u_min": u_min, "names": names, "extras": extras,
           "ctov": "decoder channel" if CTOV_CHANNEL in chan else "head on the codes",
           "n_stars": int(len(k_te)), "n_test_eos": int(len(te_idx)), "floor": floor, "triples": [], "quads": [],
           "focus": []}
    for S in tris:
        sc = triple_score([L[n][1] for n in S], Sh)
        good = np.isfinite(sc["disp"]) & (sc["sv_ratio"] > 1e-3) & np.all([have[n] for n in S], 0)
        for i, dep in enumerate(S):
            r = good & (sc["n_abs"][:, i] >= N_MIN)
            med, p90 = _stat(sc["scatter"][:, i], r)
            res["triples"].append({"subset": list(S), "dep": dep, "scatter": med, "p90": p90, "frac": float(r.mean())})

    def quad_rows(S, deps):
        sc = quad_score([L[n][1] for n in S], Sh)
        good = np.isfinite(sc["scatter"]).all(1) & (sc["sv_ratio"] > 1e-3) & np.all([have[n] for n in S], 0)
        rows = []
        for i, dep in enumerate(S):
            if dep not in deps:
                continue
            r = good & (sc["resolv"][:, i] >= N_MIN)
            med, p90 = _stat(sc["scatter"][:, i], r)
            rows.append({"subset": list(S), "dep": dep, "scatter": med, "p90": p90, "frac": float(r.mean()),
                         "lam_ratio": float(np.nanmedian(sc["lam_ratio"][good])) if good.any() else None})
        return rows
    for S in quads:
        res["quads"] += quad_rows(S, S)
    for S, dep in fq:
        res["focus"] += quad_rows(S, (dep,))
    return res


def measure(frames_path: str, u_min: float = 0.45, names=QUAD_NAMES, extras=EXTRAS, deg: int = 8,
            deg_triple: int = 12, max_train: int = 400_000, log=print) -> dict:
    """Network-free: every relation of the same subsets fitted on the train EOSs, scored on the test EOSs."""
    from src.discovery.quad_scan import load, score
    data, lny, base = load(frames_path, u_min)
    chan = list(data.channel_names)
    ln_ctov = np.log(data.eos_features[:, data.feature_names.index("C_TOV")].astype(float))
    names = usable(names, chan)
    lny.update(data_logs(data.frames, chan, ln_ctov, [n for n in names if n not in lny]))    # e.g. Rpc
    names = [n for n in names if np.isfinite(lny[n][base]).any()]
    extras = usable(extras, chan)
    lny.update(data_logs(data.frames, chan, ln_ctov, [n for n in extras if n not in lny]))
    quads, tris, fq = subsets(names, extras)
    keep = ("robust", "bias", "p99", "max", "train_robust", "n_test", "n_test_eos")
    res = {"frames": str(frames_path), "u_min": u_min, "deg": deg, "deg_triple": deg_triple, "names": names,
           "extras": extras, "triples": [], "quads": [], "focus": []}

    def one(S, dep, d):
        r = score(data, lny, base, dep, tuple(n for n in S if n != dep), d, max_train=max_train)
        row = {"subset": list(S), "dep": dep}
        if r is not None:
            row.update({k: r[k] for k in keep})
        return row
    for j, S in enumerate(tris):
        res["triples"] += [one(S, dep, deg_triple) for dep in S]
    log(f"triples done: {len(res['triples'])}")
    for j, S in enumerate(quads):
        res["quads"] += [one(S, dep, deg) for dep in S]
        if j % 10 == 0:
            log(f"quad {j + 1}/{len(quads)} {S} " + " ".join(f"{r.get('robust', float('nan')) * 100:.4f}" for r in res["quads"][-4:]))
    for S, dep in fq:
        res["focus"].append(one(S, dep, deg))
    return res


def _key(row):
    return (frozenset(row["subset"]), row["dep"])


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def best_triple(tri: dict, S, dep, field):
    """The tightest sub-triple of S with the same dependent member: (scatter, the member left out)."""
    best = (None, None)
    for x in S:
        if x == dep:
            continue
        r = tri.get((frozenset(n for n in S if n != x), dep))
        v = None if r is None else r.get(field)
        if v is not None and np.isfinite(v) and (best[0] is None or v < best[0]):
            best = (v, x)
    return best


def compare(lat: dict, mea: dict, min_frac: float = 0.5) -> dict:
    """One decoder's prediction against the measurement."""
    mt = {_key(r): r for r in mea["triples"]}
    mq = {_key(r): r for r in mea["quads"] + mea["focus"]}
    lt = {_key(r): r for r in lat["triples"]}
    rows = []
    for r in lat["quads"] + lat["focus"]:
        m = mq.get(_key(r))
        if m is None or m.get("robust") is None or r["scatter"] is None or r["frac"] < min_frac:
            continue
        S, dep = r["subset"], r["dep"]
        lb, lx = best_triple(lt, S, dep, "scatter")
        mb, mx = best_triple(mt, S, dep, "robust")
        rows.append({"subset": S, "dep": dep, "focus": r in lat["focus"], "latent": r["scatter"], "measured": m["robust"],
                     "measured_p99": m["p99"], "frac": r["frac"], "lam_ratio": r["lam_ratio"],
                     "floor": lat["floor"].get(dep), "latent_triple": lb, "latent_added": lx,
                     "measured_triple": mb, "measured_added": mx,
                     "latent_gain": lb / r["scatter"] if lb else None,
                     "measured_gain": mb / m["robust"] if mb else None})
    enum = [r for r in rows if not r["focus"]]
    by_subset = {}
    for r in enum:                                                       # the latent's own choice of dependent
        k = frozenset(r["subset"])
        if k not in by_subset or r["latent"] < by_subset[k]["latent"]:
            by_subset[k] = r
    best = sorted(by_subset.values(), key=lambda r: r["latent"])
    m_best = {}
    for r in enum:                                                       # the measurement's tightest dependent
        k = frozenset(r["subset"])
        if k not in m_best or r["measured"] < m_best[k]["measured"]:
            m_best[k] = r
    m_order = sorted(m_best, key=lambda k: m_best[k]["measured"])
    for i, r in enumerate(best):
        r["latent_rank"] = i + 1
        r["measured_rank"] = m_order.index(frozenset(r["subset"])) + 1
        r["measured_best"] = m_best[frozenset(r["subset"])]["measured"]
        r["measured_best_dep"] = m_best[frozenset(r["subset"])]["dep"]
    g = [r for r in enum if r["latent_gain"] and r["measured_gain"]]
    return {"run": lat["run"], "n_pairs": len(enum), "n_subsets": len(best),
            "spearman_all": _spearman([r["latent"] for r in enum], [r["measured"] for r in enum]),
            "spearman_best_dep": _spearman([r["latent"] for r in best], [r["measured"] for r in best]),
            "spearman_subsets": _spearman([r["latent"] for r in best], [r["measured_best"] for r in best]),
            "spearman_gain": _spearman([r["latent_gain"] for r in g], [r["measured_gain"] for r in g]),
            "ratio_median": float(np.median([r["latent"] / r["measured"] for r in enum])),
            "top_by_latent": best[:15], "rows": rows,
            "measured_top": [{"subset": sorted(k), "dep": m_best[k]["dep"], "measured": m_best[k]["measured"],
                              "latent": by_subset[k]["latent"], "latent_rank": by_subset[k]["latent_rank"]}
                             for k in m_order[:15] if k in by_subset]}


def pct(v, f=".3f"):
    return "—" if v is None or not np.isfinite(v) else format(100 * v, f)


def lab(S, dep):
    return f"{dep}({', '.join(n for n in S if n != dep)})"


def report(cmps: list, mea: dict) -> str:
    L = [f"# Latent prediction against measurement: sets of four observables, `{Path(mea['frames']).name}`, u ≥ {mea['u_min']}", "",
         f"Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a "
         f"degree-{mea['deg']} polynomial (triples: {mea['deg_triple']}) fitted on the train EOSs, on the test EOSs. In %.", "",
         "| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | "
         "Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |",
         "|---" * 7 + "|"]
    for c in cmps:
        L.append(f"| {c['run']} | {c['n_pairs']} ({c['n_subsets']} subsets) | {c['spearman_all']:.3f} | {c['spearman_best_dep']:.3f} | "
                 f"{c['spearman_subsets']:.3f} | {c['spearman_gain']:.3f} | {c['ratio_median']:.2f} |")
    for c in cmps:
        L += ["", f"## {c['run']}: the latent's 15 tightest quadruples", "",
              "| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | "
              "decoder error of the dependent | best triple → gain: latent | measured |", "|---" * 9 + "|"]
        for r in c["top_by_latent"]:
            L.append(f"| {r['latent_rank']} | {lab(r['subset'], r['dep'])} | {pct(r['latent'])} | {pct(r['measured'])} | "
                     f"{r['measured_rank']} | {r['lam_ratio']:.2f} | {pct(r['floor'])} | "
                     f"{pct(r['latent_triple'])} → {r['latent_gain']:.1f}× | {pct(r['measured_triple'])} → {r['measured_gain']:.1f}× |")
        L += ["", "The measurement's 15 tightest quadruples:", "", "| measured rank | relation | measured | latent | latent rank |",
              "|---" * 5 + "|"]
        for i, r in enumerate(c["measured_top"]):
            L.append(f"| {i + 1} | {lab(r['subset'], r['dep'])} | {pct(r['measured'])} | {pct(r['latent'])} | {r['latent_rank']} |")
        for dep, ins in FOCUS:
            rows = [r for r in c["rows"] if r["dep"] == dep and set(ins) < set(r["subset"]) and len(r["subset"]) == 4]
            if not rows:
                continue
            rows.sort(key=lambda r: r["latent"])
            b = c.get("focus_base", {}).get(lab((dep,) + tuple(ins), dep), {})
            L += ["", f"Which fourth member tightens {lab((dep,) + tuple(ins), dep)} (latent {pct(b.get('latent'))}, "
                      f"measured {pct(b.get('measured'))})? In the latent's order:", "",
                  "| fourth member | latent | measured | gain over the triple: latent | measured |", "|---" * 5 + "|"]
            for r in rows:
                x = next(n for n in r["subset"] if n != dep and n not in ins)
                L.append(f"| {x} | {pct(r['latent'])} | {pct(r['measured'])} | "
                         f"{'—' if not r.get('gain_l') else format(r['gain_l'], '.1f') + '×'} | "
                         f"{'—' if not r.get('gain_m') else format(r['gain_m'], '.1f') + '×'} |")
    return "\n".join(L) + "\n"


def add_focus_gains(c: dict, lat: dict, mea: dict) -> None:
    """Gain of each fourth member over the FOCUS triple itself (not the best sub-triple)."""
    lt = {_key(r): r for r in lat["triples"]}
    mt = {_key(r): r for r in mea["triples"]}
    for dep, ins in FOCUS:
        k = (frozenset((dep,) + tuple(ins)), dep)
        bl, bm = lt.get(k, {}).get("scatter"), mt.get(k, {}).get("robust")
        for r in c["rows"]:
            if r["dep"] == dep and set(ins) < set(r["subset"]) and len(r["subset"]) == 4:
                r["gain_l"] = bl / r["latent"] if bl else None
                r["gain_m"] = bm / r["measured"] if bm else None
        c.setdefault("focus_base", {})[lab((dep,) + tuple(ins), dep)] = {"latent": bl, "measured": bm}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("latent")
    a1.add_argument("run", type=Path)
    a1.add_argument("--device", default="cpu")
    a1.add_argument("--subsample", type=int, default=1)
    a2 = sub.add_parser("measure")
    a2.add_argument("--deg", type=int, default=8)
    a2.add_argument("--deg-triple", type=int, default=12)
    for a in (a1, a2):
        a.add_argument("--frames", required=True)
        a.add_argument("--u-min", type=float, default=0.45)
        a.add_argument("--names", nargs="+", default=list(QUAD_NAMES), help="observables to enumerate")
        a.add_argument("--out", type=Path, required=True)
    a3 = sub.add_parser("compare")
    a3.add_argument("--measured", type=Path, required=True)
    a3.add_argument("--latent", type=Path, nargs="+", required=True)
    a3.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "latent":
        from src.data.frames import load_frames
        from src.discovery.representations import DecoderRep
        res = latent(DecoderRep(a.run, load_frames(a.frames), a.device), a.frames, a.u_min, names=tuple(a.names), subsample=a.subsample)
        (a.out / "latent.json").write_text(json.dumps(res, indent=1))
        top = sorted([r for r in res["quads"] if r["scatter"] is not None and r["frac"] >= 0.5], key=lambda r: r["scatter"])[:12]
        print(f"{res['run']}: {res['n_stars']} stars, {len(res['quads'])} (quadruple, dependent) pairs; tightest by the latent:")
        for r in top:
            print(f"  {lab(r['subset'], r['dep']):40s} {pct(r['scatter'])} %  resolvable {r['frac']:.2f}  plane ratio {r['lam_ratio']:.2f}")
    elif a.cmd == "measure":
        res = measure(a.frames, a.u_min, names=tuple(a.names), deg=a.deg, deg_triple=a.deg_triple, log=lambda s: print(s, flush=True))
        (a.out / "measured.json").write_text(json.dumps(res, indent=1))
    else:
        mea = json.loads(a.measured.read_text())
        cmps = []
        for p in a.latent:
            lat = json.loads(p.read_text())
            c = compare(lat, mea)
            add_focus_gains(c, lat, mea)
            cmps.append(c)
        (a.out / "compare.json").write_text(json.dumps(cmps, indent=1))
        md = report(cmps, mea)
        (a.out / "compare.md").write_text(md)
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
