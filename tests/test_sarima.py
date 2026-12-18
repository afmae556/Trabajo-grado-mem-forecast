"""Pruebas de los benchmarks SARIMA / SARIMAX (Prioridad 4)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.evaluation.walk_forward import WalkForwardConfig, run_walk_forward
from src.models.sarima import SarimaxModel, choose_d

warnings.simplefilter("ignore")
MOCK = pd.read_parquet("data/processed/mock_quincenal.parquet")
FEATS = ["reservoir_useful_pct", "inflows_pct_mean", "oni"]
FIXED = dict(order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), maxiter=30)


def test_choose_d_distinguishes_random_walk_from_stationary() -> None:
    rng = np.random.default_rng(0)
    assert choose_d(pd.Series(np.cumsum(rng.normal(size=400)))) == 1
    assert choose_d(pd.Series(rng.normal(size=400))) == 0


@pytest.mark.parametrize("model", [
    SarimaxModel(**FIXED),
    SarimaxModel(use_exog=True, exog_mode="lagged", **FIXED),
    SarimaxModel(use_exog=True, exog_mode="persistence", **FIXED),
])
def test_quantiles_are_ordered_and_positive(model: SarimaxModel) -> None:
    cfg = WalkForwardConfig(features=FEATS, initial_train=300, step=40, refit_every=2)
    res = run_walk_forward(MOCK, [model], cfg)
    q = res[["q0.10", "q0.50", "q0.75", "q0.90", "q0.95"]].to_numpy()
    assert (np.diff(q, axis=1) >= -1e-9).all()
    assert (q > 0).all()
    np.testing.assert_allclose(res["y_pred"], res["q0.50"], rtol=1e-9)  # punto = mediana en log
    assert set(res["h"]) == {1, 2, 4, 6, 12}


def test_lagged_sarimax_has_no_future_leakage() -> None:
    cfg = WalkForwardConfig(features=FEATS, initial_train=300, step=25)
    cutoff = "2020-01-Q1"
    pert = MOCK.copy()
    fut = pert["period_id"] >= cutoff
    pert.loc[fut, FEATS] = pert.loc[fut, FEATS] * 20 + 5
    pert.loc[fut, "spot_price_mean_real"] *= 3
    a = run_walk_forward(MOCK, [SarimaxModel(use_exog=True, **FIXED)], cfg)
    b = run_walk_forward(pert, [SarimaxModel(use_exog=True, **FIXED)], cfg)
    past = a["origin_id"] < cutoff
    assert past.any() and (~past).any()
    np.testing.assert_allclose(a.loc[past, "y_pred"], b.loc[past, "y_pred"], rtol=1e-8)


def test_blind_stress_runs_with_masked_training_window() -> None:
    cfg = WalkForwardConfig(
        features=FEATS, initial_train=280, step=30, refit_every=2,
        blind_windows=[("2015-04-01", "2016-06-30")],
    )
    res = run_walk_forward(MOCK, [SarimaxModel(use_exog=True, **FIXED)], cfg)
    assert res["y_pred"].notna().all()
