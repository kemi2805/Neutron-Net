"""Per-EOS tail of the code-inference error: zero start against multi-start (PHASE7 §21.6).

For each pair of run directories (RUN, RUN_ms<k>) it reads ``test_predictions.npz`` and the frames,
and reports per test EOS the largest relative error on rotating stars (u > 0) of each channel, for
codes fitted on all pixels ("unseen") and on half of them, scored on the other half ("heldout").

    python scripts/multistart_tail.py FRAMES.h5 RUN RUN_ms4 [RUN2 RUN2_ms4 ...] [--family PREFIX] [--json OUT]

--family keeps the test EOSs whose id starts with PREFIX + "_" (a multi-family decoder).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.frames import load_frames

THRESHOLDS = (1e-2, 5e-3)


def per_eos_max(pred, truth, mask, u, sel=None):
    """(N, C) largest |pred - truth| / |truth| over masked rotating pixels (NaN where none)."""
    m = mask & (u[None, None, None, :] > 0)
    if sel is not None:
        m = m & sel[:, None]
    rel = np.abs(pred - truth) / np.maximum(np.abs(truth), 1e-12)
    rel = np.where(m, rel, -np.inf).reshape(*rel.shape[:2], -1).max(-1)
    return np.where(np.isfinite(rel), rel, np.nan)


def tail(frames, run: Path, family: str | None = None):
    d = np.load(run / "test_predictions.npz")
    ids = list(d["test_eos_ids"])
    keep = np.array([family is None or str(e).startswith(family + "_") for e in ids])
    ids = [e for e, k in zip(ids, keep) if k]
    pos = {e: i for i, e in enumerate(frames.eos_ids)}
    idx = np.array([pos[e] for e in ids])
    truth, mask = frames.frames[idx], frames.mask[idx]
    return {
        "unseen": per_eos_max(d["pred_unseen"][keep], truth, mask, frames.u),
        "heldout": per_eos_max(d["pred_heldout"][keep], truth, mask, frames.u, d["heldout_score_sel"][keep]),
    }, ids


def summarise(mx, names):
    out = {}
    for c, n in enumerate(names):
        v = mx[:, c]
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        out[n] = {"median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)), "max": float(v.max()),
                  **{f"n_gt_{t:g}": int((v > t).sum()) for t in THRESHOLDS}, "n": int(len(v))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("runs", nargs="+", help="pairs: RUN RUN_ms<k>")
    ap.add_argument("--family")
    ap.add_argument("--json")
    a = ap.parse_args()
    if len(a.runs) % 2:
        ap.error("runs must come in pairs (zero start, multi-start)")
    frames = load_frames(a.frames, require_train=False)
    names = frames.channel_names
    res = {}
    for r0, r1 in zip(a.runs[::2], a.runs[1::2]):
        (t0, ids0), (t1, ids1) = tail(frames, Path(r0), a.family), tail(frames, Path(r1), a.family)
        assert ids0 == ids1, "the two runs must score the same test EOSs"
        res[Path(r0).name] = {}
        for tag in ("unseen", "heldout"):
            s0, s1 = summarise(t0[tag], names), summarise(t1[tag], names)
            res[Path(r0).name][tag] = {"zero_start": s0, "multi_start": s1}
            print(f"== {r0} [{tag}]  per-EOS max rel error on u > 0: median, p90, max, #EOS > 1% / > 0.5%")
            for n in s0:
                a0, a1 = s0[n], s1[n]
                print(f"  {n:18s} {a0['median']:.1e} {a0['p90']:.1e} {a0['max']:.1e} "
                      f"{a0['n_gt_0.01']:3d}/{a0['n_gt_0.005']:3d}  ->  {a1['median']:.1e} {a1['p90']:.1e} "
                      f"{a1['max']:.1e} {a1['n_gt_0.01']:3d}/{a1['n_gt_0.005']:3d}  (of {a0['n']})")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
