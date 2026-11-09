"""Phase 6 tools: CKA, the decoder critical line, the physics-latent baseline."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.optimize import brentq

from src.baselines.physics_latent import run as run_physics
from src.eval.cka import linear_cka, linear_r2
from src.eval.critical_decoder import line_metrics


def test_linear_cka_invariances():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    assert linear_cka(X, 3.0 * X @ Q + 5.0) == pytest.approx(1.0, abs=1e-12)   # rotation, scale, shift
    assert linear_cka(X, rng.normal(size=(200, 6))) < 0.15
    assert linear_r2(X, 2 * X[:, 0] - X[:, 3] + 1) == pytest.approx(1.0, abs=1e-12)


def _J(s, u):
    return 0.3 * u * (1 + 0.5 * np.exp(s))


def _field(s, u):
    """Analytic M and chi with turning points exactly where s = 0.3 J(s, u) (as in Something_with_rns'
    tests): M = 2 + 0.3 J^2 - 2 (s - 0.3 J)^2 is maximal over s at fixed J there."""
    J = 0.3 * u * (1 + 0.5 * torch.exp(s))
    M = 2 + 0.3 * J**2 - 2 * (s - 0.3 * J) ** 2
    return M, J / M**2


def test_decoder_critical_line_on_an_analytic_field():
    r = line_metrics(_field, np.log(0.3), np.log(1.3))
    s1 = brentq(lambda s: s - 0.3 * _J(s, 1.0), -0.5, 0.5, xtol=1e-14)
    J1 = _J(s1, 1.0)
    M1 = 2 + 0.3 * J1**2
    assert r["line_complete"] and r["y_monotone"]
    assert abs(np.log(r["x_static"])) < 1e-4                       # TOV star at x = 1
    assert np.log(r["x_kepler"]) == pytest.approx(s1, abs=1e-4)
    assert r["R"] == pytest.approx(M1, rel=1e-6) and r["j_Kep"] == pytest.approx(J1 / M1**2, rel=1e-5)
    assert np.isfinite(r["a2"])


def test_latent_atlas_on_a_tiny_run(make_cfg, tmp_path):
    from src.eval.latent_atlas import compute, plot
    from src.train import train
    cfg = make_cfg(epochs=3)
    train(cfg)
    res = compute(Path(cfg["out_dir"]), k=2, n_eos=4, device="cpu")
    A = res["_arrays"]
    assert A["sens"].shape[:2] == (2, len(A["names"])) and np.all(np.nan_to_num(A["sens"]) >= 0)
    assert A["trav"].shape[:2] == (2, 5) and sum(res["variance_fractions"]) == pytest.approx(1.0)
    assert res["directions"][0]["top_features"]                 # synthetic file has C_TOV, a, b
    plot(res, tmp_path)
    assert (tmp_path / "atlas_sensitivity.png").stat().st_size > 0 and (tmp_path / "atlas_traversals.png").exists()


def test_physics_latent_baseline_runs_and_scores(make_cfg, tmp_path):
    cfg = make_cfg()
    s = run_physics(cfg, "all", tmp_path / "phys", epochs=3)
    assert s["features"] == ["C_TOV", "a", "b"] and s["model"]["latent_dim"] == 3
    for k in ("capacity", "unseen", "heldout"):
        assert np.isfinite(s["results"][k]["nmse"])
    again = run_physics(cfg, "all", tmp_path / "phys", epochs=3)            # re-scores, no retraining
    assert again["results"]["unseen"]["nmse"] == pytest.approx(s["results"]["unseen"]["nmse"], rel=1e-6)
    assert json.loads((tmp_path / "phys" / "results.json").read_text())["kind"] == "physics latent (all)"


def test_phase5_csv_empty_fields_are_missing():
    import math
    from src.eval.critical_decoder import _num
    assert _num("1.25") == 1.25 and math.isnan(_num("")) and math.isnan(_num(None))
