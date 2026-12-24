"""Can a decoder's scores be used? Its spread over the EOSs at fixed (x, u) against the RNS stars' (PHASE7 §21.7).

A decoder's reconstruction error does not certify its z-derivatives, and the latent score is built from them: one
earlier decoder had a normal error and a sensitivity to z that was 30 % too steep. The naive spread of one observable,
|d ln y / dz Sigma^(1/2)|, has a counterpart in the RNS models that needs no fit: the spread of ln y over the EOSs at
the same grid node. Per observable, over nodes with at least MIN_EOS stable test stars and u >= u_min:

    decoder  root mean square over the node's test stars of |d ln y / dz Sigma^(1/2)|
    RNS      standard deviation of ln y over the training EOSs at the node (the population Sigma is taken from)
    ratio    median over nodes of decoder / RNS, and its 10th and 90th percentiles

A linear decoder with a representative Sigma gives 1. Decoders are compared with each other as well: one whose ratio
is off the median of its population's decoders by more than TOL is flagged. That flag points at the wrong decoder when
most of them are off, so ratios further than TOL_RNS from 1 are listed too (PHASE7 §26). The error columns are of the
reconstructed test stars (robust sigma and 99th percentile of the relative error, %).

    python -m src.discovery.decoder_check RUN_DIR [RUN_DIR ...] --frames F.h5 --out DIR [--names Rpc C Ibar chi]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.quad_search import data_logs, usable

NAMES = ("Rpc", "C", "Ibar", "chi", "Qbar", "TW", "M0_M", "Rp_Re", "M", "R")
MIN_EOS = 20
TOL = 0.10
TOL_RNS = 0.20


def check(rep, frames_path: str, names=NAMES, u_min: float = 0.45) -> dict:
    from src.discovery.score import observable_logs, sqrtm_psd
    from src.discovery.search import rotating_rows
    data, chan = rep.data, rep.channel_names
    names = usable(names, chan)
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()].astype(bool)
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    tr, te = (np.array([pos[e] for e in ids]) for ids in (rep.train_ids, rep.test_ids))
    ln_c = np.log(data.eos_features[:, data.feature_names.index("C_TOV")].astype(float))
    M = stable & data.valid_mask & (rotating_rows(data.u) & (data.u >= u_min - 1e-9))[None, None, :]
    k, ix, iu = np.nonzero(M[te])
    vals, J = rep.log_jacobians(k, ix, iu)
    L = observable_logs(vals, J, chan, ln_c[te][k], np.zeros(J.shape[2] - 2), names)
    Sh = sqrtm_psd(np.cov(rep.Z, rowvar=False))
    true = data_logs(data.frames, chan, ln_c, names)
    nx, nu = M.shape[1:]
    node = ix * nu + iu
    n_node = np.bincount(node, minlength=nx * nu)
    out = {"run": rep.label, "n_stars": int(len(k)), "u_min": u_min, "names": {}}
    for n in names:
        naive2 = ((L[n][1][:, 2:] @ Sh) ** 2).sum(1)
        good = np.isfinite(naive2)
        cnt = np.bincount(node[good], minlength=nx * nu)
        with np.errstate(divide="ignore", invalid="ignore"):
            dec = np.sqrt(np.bincount(node[good], weights=naive2[good], minlength=nx * nu) / cnt)
        T = np.where(M[tr], true[n][tr], np.nan).reshape(len(tr), -1)
        use = (n_node >= MIN_EOS) & (cnt >= MIN_EOS) & (np.isfinite(T).sum(0) >= MIN_EOS)
        if not use.any():
            continue
        rns = np.nanstd(T[:, use], 0)
        r = dec[use] / rns
        err = np.exp(L[n][0] - true[n][te][k, ix, iu]) - 1
        err = err[np.isfinite(err)]
        out["names"][n] = {"nodes": int(use.sum()), "decoder": float(np.median(dec[use])), "rns": float(np.median(rns)),
                           "ratio": float(np.median(r)), "ratio_p10": float(np.quantile(r, 0.1)),
                           "ratio_p90": float(np.quantile(r, 0.9)),
                           "err_robust": float(1.4826 * np.median(np.abs(err))), "err_p99": float(np.quantile(np.abs(err), 0.99))}
    return out


def flag(results: list) -> list:
    """(run, observable, ratio, median ratio of the runs) where a decoder is off its companions by more than TOL."""
    bad = []
    for n in results[0]["names"]:
        r = np.array([x["names"][n]["ratio"] for x in results])
        m = float(np.median(r))
        bad += [(x["run"], n, float(v), m) for x, v in zip(results, r) if abs(v / m - 1) > TOL]
    return bad


def off_rns(results: list) -> list:
    """(run, observable, ratio) where a decoder's spread is off the RNS stars' by more than TOL_RNS."""
    return [(x["run"], n, v["ratio"]) for x in results for n, v in x["names"].items() if abs(v["ratio"] - 1) > TOL_RNS]


def report(results: list, frames: str) -> str:
    md = [f"# Decoder spread over the EOSs against RNS, `{Path(frames).name}`, u ≥ {results[0]['u_min']}", "",
          "| run | observable | spread at fixed (x, u): decoder % | RNS % | ratio, median (10–90 % of nodes) | "
          "error of the test stars: robust σ % | 99 % |", "|---" * 7 + "|"]
    for x in results:
        for n, v in x["names"].items():
            md.append(f"| {x['run']} | {n} | {100 * v['decoder']:.3f} | {100 * v['rns']:.3f} | {v['ratio']:.3f} "
                      f"({v['ratio_p10']:.2f}–{v['ratio_p90']:.2f}) | {100 * v['err_robust']:.4f} | {100 * v['err_p99']:.4f} |")
    bad = flag(results)
    md += ["", f"Off the median of the runs by more than {100 * TOL:.0f} %: " +
           ("none" if not bad else "; ".join(f"{r} {n} {v:.3f} against {m:.3f}" for r, n, v, m in bad))]
    off = off_rns(results)
    md += ["", f"Off the RNS spread by more than {100 * TOL_RNS:.0f} %: " +
           ("none" if not off else "; ".join(f"{r} {n} {v:.3f}" for r, n, v in off))]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names", nargs="+", default=list(NAMES))
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    from src.data.frames import load_frames
    from src.discovery.representations import DecoderRep
    data = load_frames(a.frames)
    res = [check(DecoderRep(r, data, a.device), a.frames, a.names, a.u_min) for r in a.runs]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "decoder_check.json").write_text(json.dumps({"runs": res, "flagged": flag(res), "off_rns": off_rns(res)}, indent=1))
    md = report(res, a.frames)
    (a.out / "decoder_check.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
