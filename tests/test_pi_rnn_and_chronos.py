"""Pruebas de la PI-GRU (si PyTorch está instalado) y del adaptador de Chronos-2 (con pipeline simulado)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.walk_forward import WalkForwardConfig, run_walk_forward
from src.models.chronos_adapter import Chronos2Model

MOCK = pd.read_parquet("data/processed/mock_quincenal.parquet")
FEATS = ["reservoir_useful_pct", "inflows_pct_mean", "oni", "gas_price_real"]


# ---------------------------------------------------------------- Chronos-2 (sin descargar pesos)
class _FakeChronos:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        import torch

        self.calls.append(inputs[0])
        last = float(inputs[0]["target"][-1])
        base = torch.full((1, prediction_length, len(quantile_levels)), last)
        q = base + torch.tensor(quantile_levels) - 0.5
        return [q], [base[..., 0]]


def test_chronos_adapter_builds_causal_inputs() -> None:
    pytest.importorskip("torch")
    fake = _FakeChronos()
    model = Chronos2Model(use_covariates=True, pipeline=fake)
    cfg = WalkForwardConfig(features=FEATS + ["sin_season"], initial_train=400, step=30)
    res = run_walk_forward(MOCK, [model], cfg, copy_models=False)
    first = fake.calls[0]
    n_hist = 400
    assert len(first["target"]) == n_hist
    assert all(len(v) == n_hist for v in first["past_covariates"].values())
    assert set(first["future_covariates"]) == {"sin_season", "cos_season"}
    assert all(len(v) == 12 for v in first["future_covariates"].values())
    q = res[["q0.10", "q0.50", "q0.90"]].to_numpy()
    assert (np.diff(q, axis=1) > 0).all()


# ---------------------------------------------------------------- PI-GRU
torch = pytest.importorskip("torch")
from src.models.pi_rnn import PIConfig, PhysicsInformedRNNModel, monotonicity_penalty  # noqa: E402

FAST = dict(window=12, hidden=8, max_epochs=4, patience=2, num_threads=1)


def test_monotonicity_penalty_matches_hand_computation() -> None:
    x = torch.ones(5, 3, 2, requires_grad=True)
    pred_bad = 2.0 * x[:, -1, 0] - 3.0 * x[:, -1, 1]  # ∂/∂V = +2 (viola), ∂/∂F = −3 (viola)
    pen = monotonicity_penalty(pred_bad, x, idx_negative=[0], idx_positive=[1])
    assert float(pen) == pytest.approx(4.0 + 9.0)
    pred_ok = -2.0 * x[:, -1, 0] + 3.0 * x[:, -1, 1]
    assert float(monotonicity_penalty(pred_ok, x, [0], [1])) == pytest.approx(0.0)


@pytest.mark.parametrize("physics", [True, False])
def test_pi_rnn_walk_forward_quantiles_valid(physics: bool) -> None:
    model = PhysicsInformedRNNModel(PIConfig(physics=physics, **FAST))
    cfg = WalkForwardConfig(features=FEATS, initial_train=300, step=60, refit_every=2)
    res = run_walk_forward(MOCK, [model], cfg)
    q = res[["q0.10", "q0.50", "q0.75", "q0.90", "q0.95"]].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all() and (q > 0).all()
    assert res["model"].iloc[0] == ("PI-GRU" if physics else "GRU")


def test_pi_rnn_no_future_leakage() -> None:
    cfg = WalkForwardConfig(features=FEATS, initial_train=300, step=45)
    cutoff = "2020-01-Q1"
    pert = MOCK.copy()
    fut = pert["period_id"] >= cutoff
    pert.loc[fut, FEATS] = pert.loc[fut, FEATS] * 10
    pert.loc[fut, "spot_price_mean_real"] *= 4
    a = run_walk_forward(MOCK, [PhysicsInformedRNNModel(PIConfig(**FAST))], cfg)
    b = run_walk_forward(pert, [PhysicsInformedRNNModel(PIConfig(**FAST))], cfg)
    past = a["origin_id"] < cutoff
    assert past.any()
    np.testing.assert_allclose(a.loc[past, "y_pred"], b.loc[past, "y_pred"], rtol=1e-5)
