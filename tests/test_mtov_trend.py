import numpy as np

import src.discovery.mtov_groups as G
import src.discovery.mtov_trend as T


def test_drift_is_found_in_every_family_and_continues_to_low_mtov(monkeypatch):
    """y drifts by 1 % per 0.1 Msun in every family: slopes and the continued line recover it, M_TOV is the best feature."""
    rng = np.random.default_rng(0)
    n = 80
    ids = [f"pqcd_v1_S{i}" for i in range(n)] + [f"pqcd_low1_S{i}" for i in range(n)] + [f"eos106_E{i}" for i in range(n)]
    mtov = np.r_[rng.uniform(2.2, 2.8, n), rng.uniform(2.0, 2.19, n), rng.uniform(2.2, 2.8, n)]
    C, s = rng.uniform(-2, -1, (3 * n, 6, 10)), rng.uniform(-3, -1, (3 * n, 6, 10))
    y = 0.3 * C + 0.1 * s - 0.1 * (mtov - 2.4)[:, None, None]
    split = np.where(np.arange(3 * n) % 2 == 0, "test", "train")
    monkeypatch.setattr(G, "_CTX", {"lny": {"C": C, "sigma": s, "M0_M": y}, "base": np.ones(C.shape, bool), "mtov": mtov, "split": split,
                                    "groups": G.groups(ids, mtov, "pqcd", (2.0, 2.2, 2.3)),
                                    "features": np.column_stack([rng.normal(size=3 * n), mtov]), "feature_names": ["noise", "M_TOV"]})
    opt = {"old_min": 2.199, "max_train": 0, "max_eval": 0, "edges": (2.0, 2.2, 2.3), "windows": ["all", "2-2.2", "2.2-2.3", "2-2.3", ">=2.3"]}
    r = T.one(("M0_M", ("C", "sigma"), opt))
    for t in ("pqcd_v1", "pqcd_low1", "eos106"):
        assert abs(r["families"][t]["slope"] - 0.1) < 0.02, (t, r["families"][t])
    o = r["offset"]
    assert o["measured"] < -0.02 and abs(o["measured"] - o["predicted"]) < 0.004
    assert next(iter(r["r2"])) == "M_TOV" and r["r2"]["M_TOV"] > 0.95 and r["r2"]["noise"] < 0.2
    assert abs(r["window"]["2-2.3"]["bias"]) < 0.004 and ">=2.3" not in r["window"]
