"""Pack Phase 5 critical lines (Something_with_rns ``critical_lines.parquet``) into the npz that
``src.discovery.critical_pairs --rns-lines`` reads: eos (N,), and u, x, M, chi, Rp_Re, r_ratio (N, n_u).

Several families can be packed together; each is given as PARQUET[:PREFIX], and the EOS ids get
PREFIX + "_" as in ``rns_driver.dataset.merge`` (e.g. pqcd_v1_SMP00001).

    python scripts/critical_lines_npz.py OUT.npz phase5/pqcd_v1_qbar_64x32/critical_lines.parquet:pqcd_v1 \
        phase5/pqcd_v2_64x32/critical_lines.parquet:pqcd_v2
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

KEYS = ("u", "x", "M", "chi", "Rp_Re", "r_ratio")


def pack(specs):
    eos, cols = [], {k: [] for k in KEYS}
    n_u = None
    for spec in specs:
        path, _, prefix = spec.partition(":")
        d = pd.read_parquet(path)
        for e, g in d.groupby("eos", sort=True):
            g = g.sort_values("u")
            if n_u is None:
                n_u = len(g)
            if len(g) != n_u:
                raise ValueError(f"{path}: {e} has {len(g)} points on its line, expected {n_u}")
            eos.append(f"{prefix}_{e}" if prefix else str(e))
            for k in KEYS:
                cols[k].append(g[k].to_numpy(float))
    if len(set(eos)) != len(eos):
        raise ValueError("EOS ids are not unique; give each family a prefix")
    return {"eos": np.array(eos), **{k: np.stack(v) for k, v in cols.items()}}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    out = pack(argv[1:])
    np.savez(argv[0], **out)
    print(f"{argv[0]}: {len(out['eos'])} EOS, {out['u'].shape[1]} points per line")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
