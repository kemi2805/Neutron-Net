import numpy as np

import src.discovery.mtov_groups as G


def test_groups_and_errors_by_mtov(monkeypatch):
    """Windows and families are disjoint where they must be, and an EOS-dependent error shows up in its group only."""
    rng = np.random.default_rng(0)
    ids = [f"pqcd_v1_S{i}" for i in range(60)] + [f"pqcd_low1_S{i}" for i in range(60)] + [f"eos106_E{i}" for i in range(30)]
    mtov = np.r_[rng.uniform(2.2, 2.8, 60), rng.uniform(2.0, 2.19, 60), rng.uniform(2.2, 2.8, 30)]
    g = G.groups(ids, mtov, "pqcd", (2.0, 2.2, 2.3))
    assert g["all"].sum() == 120 and g["2-2.2"].sum() == 60 and g["eos106"].sum() == 30
    assert (g["2-2.2"] == g["pqcd_low1"]).all() and not (g["pqcd_v1"] & g["pqcd_low1"]).any()
    assert (g["2-2.3"] == (g["2-2.2"] | g["2.2-2.3"])).all() and (g["all"] == (g["2-2.3"] | g[">=2.3"])).all()

    C, s = rng.uniform(-2, -1, (150, 6, 20)), rng.uniform(-3, -1, (150, 6, 20))
    y = 0.3 * C + 0.1 * s + np.where(mtov < 2.2, 0.01, 0.0)[:, None, None]          # +1 % for M_TOV < 2.2
    split = np.where(np.arange(150) % 5 == 0, "test", "train")
    monkeypatch.setattr(G, "_CTX", {"lny": {"C": C, "sigma": s, "M0_M": y}, "base": np.ones(C.shape, bool), "mtov": mtov, "split": split, "groups": g})
    old = {"inputs": ["C", "sigma"], "charts": ["log", "log"], "dep_chart": "log", "x0": {"C": 1.0, "sigma": 1.0}, "y0": 1.0,
           "terms": [[1, 0], [0, 1]], "coef": [0.3, 0.1], "n_terms": 2}
    r = G.one(("M0_M", ("C", "sigma"), old, None, {"old_min": 2.199, "max_train": 0}))["groups"]
    for k in ("old best", "old formula"):
        assert abs(r["2-2.2"][k]["bias"] - np.expm1(-0.01)) < 1e-6 and abs(r[">=2.3"][k]["bias"]) < 1e-6
    assert 0.002 < abs(r["2-2.2"]["new best"]["bias"]) < 0.008                      # the common fit splits the difference
