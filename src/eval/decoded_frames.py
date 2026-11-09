"""A trained decoder's predictions for its test EOS, written as frames files for the RNS-data tools.

    python -m src.eval.decoded_frames RUN_DIR --out-dir DIR [--codes heldout|unseen]

RUN_DIR holds test_predictions.npz from src.eval.capacity_sweep. Two files are written, with the
same EOS, the same stars and the layout of ``frames.h5`` (all EOS in the test split):

    DIR/decoded_<codes>.h5   the decoder's frames (pred_<codes>)
    DIR/rns_<codes>.h5       the RNS frames of the same EOS

``heldout`` (default): each test EOS's code was fitted on half of its stars; only the other half
(``heldout_score_sel``) is kept valid in both files, so every decoded star is a prediction for a
star the code never saw. ``unseen``: codes fitted on all stars; every valid star is kept.

Any tool that scores RNS frames (e.g. ``src.discovery.closed_forms --eval-frames``) can then be
run on both files: a difference between the two is the decoder's, on identical stars.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

COPY_PER_EOS = ("eos_features", "stable_mask", "x_crit", "crit_line_branch_switch", "family")


def _s(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(values).ravel().tolist()]


def write(run_dir: Path, out_dir: Path, codes: str = "heldout", frames_path: str | None = None,
          family: str | None = None) -> dict:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if codes not in ("heldout", "unseen"):
        raise ValueError(f"codes must be heldout or unseen, got {codes!r}")
    pred = np.load(run_dir / "test_predictions.npz")
    if frames_path is None:
        from src.train import load_model
        frames_path = load_model(run_dir / "last.pt")[1]["config"]["data"]["path"]
    ids = [str(e) for e in pred["test_eos_ids"]]
    P = pred[f"pred_{codes}"]
    keep_eos = np.array([family is None or e.startswith(family + "_") for e in ids])
    if not keep_eos.any():
        raise ValueError(f"no test EOS of family {family!r}")
    ids, P = [e for e, k in zip(ids, keep_eos) if k], P[keep_eos]
    sel_heldout = pred["heldout_score_sel"][keep_eos] if "heldout_score_sel" in pred else None
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(frames_path, "r") as h:
        pos = {e: i for i, e in enumerate(_s(h["eos_ids"][()]))}
        idx = np.array([pos[e] for e in ids])
        order = np.argsort(idx)                         # h5py fancy indexing needs increasing indices
        idx_sorted = idx[order]
        inv = np.argsort(order)
        take = lambda k: h[k][idx_sorted][inv]
        valid = take("valid_mask").astype(bool)
        if codes == "heldout":
            valid &= sel_heldout.astype(bool)
        rns = take("frames")
        names = _s(h.attrs["channel_names"])
        if P.shape != rns.shape:
            raise ValueError(f"pred_{codes} has shape {P.shape}, frames of the same EOS {rns.shape}")
        extra = {k: take(k) for k in COPY_PER_EOS if k in h}
        ds_attrs = {k: dict(h[k].attrs) for k in COPY_PER_EOS if k in h}
        grid = {k: h[k][()] for k in ("x", "u")}
        root = dict(h.attrs)
    outs = {}
    for tag, F in (("decoded", P.astype(np.float32)), ("rns", rns.astype(np.float32))):
        path = out_dir / f"{tag}_{codes}{'_' + family if family else ''}.h5"
        with h5py.File(path, "w") as o:
            o.create_dataset("frames", data=np.where(valid[:, None], F, np.nan).astype(np.float32),
                             compression="gzip", compression_opts=4, shuffle=True)
            o["valid_mask"] = valid
            o["x"], o["u"] = grid["x"], grid["u"]
            o["eos_ids"] = np.array(ids, dtype="S")
            o["split"] = np.array(["test"] * len(ids), dtype="S")
            for k, v in extra.items():
                o[k] = v
                for a, av in ds_attrs[k].items():
                    o[k].attrs[a] = av[idx] if (k == "crit_line_branch_switch" and a == "max_step_ln_x") else av
            for a in ("channel_names", "channel_descriptions", "flag_names", "reject_mask", "schema_version"):
                if a in root:
                    o.attrs[a] = root[a]
            o.attrs["notes"] = [f"{tag} frames of the {len(ids)} test EOS of {run_dir} (codes: {codes}); "
                                f"valid = {'held-out half of the stars' if codes == 'heldout' else 'all stars'}"]
            o.attrs["provenance"] = json.dumps({"run_dir": str(run_dir.resolve()), "frames": str(frames_path),
                                                "codes": codes, "kind": tag, "n_eos": len(ids)})
        outs[tag] = str(path)
    return {"n_eos": len(ids), "valid_stars": int(valid.sum()), "channels": names, **outs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--codes", default="heldout", choices=("heldout", "unseen"))
    ap.add_argument("--frames", help="the run's frames file (default: from its checkpoint config)")
    ap.add_argument("--family", help="only the test EOS of one family (ids FAMILY_...); files get the suffix _FAMILY")
    a = ap.parse_args(argv)
    print(json.dumps(write(a.run, a.out_dir, a.codes, a.frames, a.family), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
