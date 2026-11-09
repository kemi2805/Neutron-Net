"""Out of family: a trained auto-decoder on another EOS family (plan, Phase 7.7).

    python -m src.eval.out_of_family RUN_DIR --frames OTHER.h5 --out OUT [--device auto]

Every EOS of OTHER (a frames file built with --all-test) is unseen. With the decoder frozen and the
run's own normalisation, each EOS's code is fitted exactly as for the run's in-family test EOS
(src.eval.capacity_sweep): from z = 0, full-batch Adam with the run's inference steps, learning rate
and latent prior, 100 EOS per batch (the size of the in-family test set, so the prior has the same
weight per star).

  * unseen   code from all stars of an EOS, scored on the same stars;
  * heldout  code from a random half of each EOS's stars, scored on the other half (the honest measure);
  * PCA-k (k = dim z) fitted on the run's train frames, scored the same way.

The run's in-family numbers (results.json) are reported alongside, and where the codes sit relative to
the training codes: the squared Mahalanobis distance in the training-code covariance, for the
in-family test codes and for the new family, and the new family's mean offset along the training
codes' principal directions.

Writes OUT/out_of_family.json, OUT/out_of_family.md and OUT/codes.npz (eos_ids, z_unseen, z_heldout,
heldout_score_sel). codes.npz is what src.discovery.search --oof-codes scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.pca import MaskedPCA
from src.data.frames import ChannelNormalizer, load_frames, make_pixel_set
from src.eval.capacity_sweep import _decode, _nmse, _rel_stats
from src.eval.latent_dim import heldout_split
from src.models.neural_field import infer_latents
from src.train import load_model, pick_device

BATCH = 100


def infer_codes(model, data, norm, idx, select, steps, lr, reg, device, batch=BATCH) -> np.ndarray:
    """Codes of the EOS idx, in batches of `batch` EOS; select: optional bool (len(idx), Nx, Nu)."""
    zs = []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        px = make_pixel_set(data, norm, b, None if select is None else select[s:s + batch]).to(device)
        z, _ = infer_latents(model.decoder, px, steps, lr, reg)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs)


def mahalanobis2(Z_ref: np.ndarray, Z: np.ndarray) -> np.ndarray:
    mu = Z_ref.mean(0)
    P = np.linalg.pinv(np.cov(Z_ref, rowvar=False))
    D = Z - mu
    return np.einsum("ni,ij,nj->n", D, P, D)


def _q(a) -> dict:
    a = np.asarray(a, float)
    return {"median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "p99": float(np.quantile(a, 0.99)),
            "max": float(a.max())}


def per_eos_nmse(pred_n, truth_n, mask) -> np.ndarray:
    d = np.where(mask, pred_n - np.nan_to_num(truth_n), 0.0) ** 2
    return d.reshape(len(d), -1).sum(1) / np.maximum(mask.reshape(len(mask), -1).sum(1), 1)


def breakdown(nmse_k, groups: dict) -> dict:
    """NMSE pooled over the EOS of each group (bool masks over EOS): mean of the per-EOS values."""
    return {g: {"n_eos": int(m.sum()), "nmse_mean": float(nmse_k[m].mean()) if m.any() else None,
                "nmse_median": float(np.median(nmse_k[m])) if m.any() else None} for g, m in groups.items()}


def run(run_dir: Path, frames: Path, device: str = "auto", seed: int = 0, codes: Path | None = None) -> tuple[dict, dict]:
    """codes: a codes.npz of an earlier run of this module for the same run and frames, reused instead of
    inferring the codes again (the scores are recomputed from it)."""
    model, ck = load_model(Path(run_dir) / "last.pt")
    cfg = ck["config"]
    summary = json.loads((Path(run_dir) / "results.json").read_text())
    steps = int(summary["infer_steps"])
    lr, reg = float(cfg["train"]["val_infer_lr"]), float(cfg["train"]["latent_reg"])
    norm = ChannelNormalizer.from_state_dict(ck["normalizer"])
    names = list(ck["channel_names"])
    dev = pick_device(device)
    model = model.to(dev).eval()

    oof = load_frames(frames, require_train=False)
    ref = load_frames(cfg["data"]["path"])
    if list(oof.channel_names) != names:
        raise ValueError(f"channels differ: {oof.channel_names} vs {names}")
    if not (np.allclose(oof.x, ref.x) and np.allclose(oof.u, ref.u)):
        raise ValueError("the other family is not on the run's (x, u) grid")

    idx = np.arange(oof.n_eos)
    fit_sel, score_sel = heldout_split(oof, idx, 0.5, seed)
    te_n, te_m = norm.transform(oof.frames), oof.mask
    res = {"run": str(run_dir), "frames": str(frames), "n_eos": int(oof.n_eos), "infer": {"steps": steps, "lr": lr,
           "latent_reg": reg, "batch": BATCH}, "in_family": {k: summary["results"][k] for k in
           ("unseen", "heldout", "pca_unseen", "pca_heldout") if k in summary["results"]}}
    keep = {"eos_ids": np.asarray([str(e) for e in oof.eos_ids]), "heldout_score_sel": score_sel}
    old = np.load(codes) if codes is not None else None
    if old is not None and ([str(e) for e in old["eos_ids"]] != list(keep["eos_ids"])
                            or not np.array_equal(old["heldout_score_sel"], score_sel)):
        raise ValueError(f"{codes} was made for other EOS or another held-out split")
    nmse_k = {}
    for tag, sel in (("unseen", None), ("heldout", fit_sel)):
        z = old[f"z_{tag}"] if old is not None else infer_codes(model, oof, norm, idx, sel, steps, lr, reg, dev)
        pred_n = _decode(model, torch.as_tensor(z, dtype=torch.float32, device=dev), oof, dev)
        m = te_m if sel is None else te_m & score_sel[:, None]
        res[tag] = {"nmse": _nmse(pred_n, np.nan_to_num(te_n), m),
                    "rel": _rel_stats(norm.inverse(pred_n), oof.frames, m, names, oof.u)}
        nmse_k[tag] = per_eos_nmse(pred_n, te_n, m)
        keep[f"z_{tag}"] = z

    # PCA-k from the run's train EOS, scored on the other family the same way
    pos = {e: i for i, e in enumerate(ref.eos_ids)}
    tr = np.array([pos[e] for e in ck["train_eos_ids"]])
    k = int(cfg["model"]["latent_dim"])
    tr_n, tr_m = norm.transform(ref.frames[tr]), ref.mask[tr]
    pca = MaskedPCA(k).fit(np.nan_to_num(tr_n).reshape(len(tr), -1), tr_m.reshape(len(tr), -1))
    x_te = np.nan_to_num(te_n).reshape(len(idx), -1)
    for tag, fit in (("pca_unseen", None), ("pca_heldout", fit_sel)):
        m_fit = te_m if fit is None else te_m & fit[:, None]
        xr = pca.decode(pca.encode(x_te, m_fit.reshape(len(idx), -1))).reshape(te_n.shape)
        m = te_m if fit is None else te_m & score_sel[:, None]
        res[tag] = {"nmse": _nmse(xr, np.nan_to_num(te_n), m),
                    "rel": _rel_stats(norm.inverse(xr), oof.frames, m, names, oof.u)}

    # where the codes sit
    Z = model.codes.weight.detach().cpu().numpy().astype(float)
    z_in = np.load(Path(run_dir) / "test_predictions.npz")["z_unseen"].astype(float)
    z_oof = keep["z_unseen"].astype(float)
    d_tr, d_in, d_oof = mahalanobis2(Z, Z), mahalanobis2(Z, z_in), mahalanobis2(Z, z_oof)
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    w, V = w[::-1], V[:, ::-1]
    shift = (z_oof.mean(0) - Z.mean(0)) @ V / np.sqrt(np.maximum(w, 1e-30))
    spread = np.std((z_oof - Z.mean(0)) @ V, axis=0) / np.sqrt(np.maximum(w, 1e-30))
    res["codes"] = {"dim": int(Z.shape[1]), "mahalanobis2": {"train": _q(d_tr), "in_family_test": _q(d_in),
                    "out_of_family": _q(d_oof)},
                    "frac_beyond_train_max": float(np.mean(d_oof > d_tr.max())),
                    "frac_beyond_train_p99": float(np.mean(d_oof > np.quantile(d_tr, 0.99))),
                    "mean_shift_in_train_sd_by_pc": shift.tolist(), "sd_ratio_by_pc": spread.tolist()}

    # which EOS carry the error: by code distance and by the EOS's place relative to the training EOS
    p99 = np.quantile(d_tr, 0.99)
    groups = {"code within train p99": d_oof <= p99, "code beyond train p99": d_oof > p99}
    fn_o, fn_r = list(oof.feature_names or []), list(ref.feature_names or [])
    inside = np.ones(oof.n_eos, bool)
    for f in ("M_TOV", "R_1p4", "C_TOV", "log10_Lambda_1p4"):
        if f in fn_o and f in fn_r:
            a, b = oof.eos_features[:, fn_o.index(f)], ref.eos_features[tr, fn_r.index(f)]
            ok = (a >= b.min()) & (a <= b.max())
            groups[f"{f} within train range"], groups[f"{f} outside"] = ok, ~ok
            inside &= ok
    groups["all four features within train range"], groups["any feature outside"] = inside, ~inside
    order = np.argsort(np.argsort(d_oof))
    rk = np.argsort(np.argsort(nmse_k["heldout"]))
    res["per_eos"] = {"heldout": breakdown(nmse_k["heldout"], groups),
                      "spearman_code_distance_vs_nmse": float(np.corrcoef(order, rk)[0, 1]),
                      "in_family_heldout_nmse": res["in_family"].get("heldout", {}).get("nmse")}
    keep["nmse_heldout_per_eos"], keep["mahalanobis2"] = nmse_k["heldout"], d_oof
    return res, keep


def _row(tag, r, names):
    worst = max(names, key=lambda n: r["rel"].get(n, {}).get("rot_p99", r["rel"].get(n, {}).get("p99", 0)))
    s = r["rel"][worst]
    med = np.median([r["rel"][n]["median"] for n in names if n in r["rel"]])
    return f"| {tag} | {r['nmse']:.2e} | {med:.1e} | {worst}: {s.get('rot_p99', s['p99']):.1e} |"


def report(res: dict, names) -> str:
    L = [f"# Out of family: `{Path(res['frames']).name}` with the decoder of `{Path(res['run']).name}`\n",
         f"- {res['n_eos']} EOS, all unseen; codes inferred like the run's test EOS ({res['infer']})\n",
         "| score | NMSE (normalised) | median rel. error (median over channels) | worst channel p99 (rotating) |",
         "|---|---|---|---|"]
    for tag in ("unseen", "heldout", "pca_unseen", "pca_heldout"):
        if tag in res["in_family"]:
            L.append(_row(f"in family: {tag}", res["in_family"][tag], names))
        L.append(_row(f"**out of family: {tag}**", res[tag], names))
    c = res["codes"]
    L += ["", "Codes, squared Mahalanobis distance in the training-code covariance (median / p90 / p99 / max; "
          f"its mean is dim z = {c['dim']} for the training codes):\n",
          "| codes | median | p90 | p99 | max |", "|---|---|---|---|---|"]
    for k, q in c["mahalanobis2"].items():
        L.append(f"| {k} | {q['median']:.1f} | {q['p90']:.1f} | {q['p99']:.1f} | {q['max']:.1f} |")
    L += ["", f"- beyond the training maximum: {100 * c['frac_beyond_train_max']:.1f} %; beyond its p99: "
          f"{100 * c['frac_beyond_train_p99']:.1f} %",
          "- mean offset along the training codes' principal directions (in training s.d.): "
          + ", ".join(f"{v:+.2f}" for v in c["mean_shift_in_train_sd_by_pc"][:8]),
          "- spread along them (ratio to training s.d.): " + ", ".join(f"{v:.2f}" for v in c["sd_ratio_by_pc"][:8]), ""]
    pe = res.get("per_eos")
    if pe:
        L += [f"Which EOS carry the error (held-out NMSE pooled per group; in family {pe['in_family_heldout_nmse']:.2e}; "
              f"Spearman of code distance vs per-EOS NMSE {pe['spearman_code_distance_vs_nmse']:.2f}):\n",
              "| group | EOS | mean NMSE | median NMSE |", "|---|---|---|---|"]
        for g, v in pe["heldout"].items():
            if v["n_eos"]:
                L.append(f"| {g} | {v['n_eos']} | {v['nmse_mean']:.2e} | {v['nmse_median']:.2e} |")
        L.append("")
    L += ["Per channel, out of family heldout (median / rotating p99 relative error):\n",
          ", ".join(f"{n} {s['median']:.1e}/{s.get('rot_p99', s['p99']):.1e}" for n, s in res["heldout"]["rel"].items()), ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-codes", action="store_true", help="score again with OUT/codes.npz instead of inferring")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res, keep = run(a.run, a.frames, a.device, a.seed, a.out / "codes.npz" if a.reuse_codes else None)
    np.savez_compressed(a.out / "codes.npz", **keep)
    (a.out / "out_of_family.json").write_text(json.dumps(res, indent=1))
    names = list(res["unseen"]["rel"])
    text = report(res, names)
    (a.out / "out_of_family.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
