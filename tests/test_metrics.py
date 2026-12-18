"""Pruebas de las métricas y de la prueba de Diebold–Mariano."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    diebold_mariano,
    interval_coverage,
    mae,
    mape,
    pinball_loss,
    rmse,
    winkler_score,
)


def test_point_metrics_known_values() -> None:
    y = np.array([100.0, 200.0, 300.0])
    p = np.array([110.0, 190.0, 330.0])
    assert rmse(y, p) == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert mae(y, p) == pytest.approx(50 / 3)
    assert mape(y, p) == pytest.approx(100 * (0.1 + 0.05 + 0.1) / 3)


def test_metrics_ignore_nans() -> None:
    assert rmse([1.0, np.nan, 3.0], [1.0, 5.0, 5.0]) == pytest.approx(np.sqrt(2.0))


def test_pinball_loss_asymmetry() -> None:
    # tau = 0.9: sub-pronosticar cuesta 9 veces más que sobre-pronosticar
    assert pinball_loss([10.0], [0.0], 0.9) == pytest.approx(9.0)
    assert pinball_loss([0.0], [10.0], 0.9) == pytest.approx(1.0)
    # tau = 0.5 es la mitad del MAE
    assert pinball_loss([1.0, 3.0], [2.0, 2.0], 0.5) == pytest.approx(0.5)


def test_interval_coverage_and_winkler() -> None:
    y = np.array([1.0, 5.0, 10.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([2.0, 6.0, 8.0])
    assert interval_coverage(y, lo, hi) == pytest.approx(2 / 3)
    # anchos 2, 6, 8 ; tercera obs. fuera por 2 → penalización 2/0.2*2 = 20
    assert winkler_score(y, lo, hi, alpha=0.2) == pytest.approx((2 + 6 + 8 + 20) / 3)


def test_diebold_mariano_detects_better_model_and_is_antisymmetric() -> None:
    rng = np.random.default_rng(0)
    e_good = rng.normal(0, 1.0, 300)
    e_bad = rng.normal(0, 2.0, 300)
    res = diebold_mariano(e_good, e_bad, h=2)
    assert res.statistic < 0 and res.p_value < 0.01 and res.better == "model_1"
    res_rev = diebold_mariano(e_bad, e_good, h=2)
    assert res_rev.statistic == pytest.approx(-res.statistic)
    assert res_rev.p_value == pytest.approx(res.p_value)


def test_diebold_mariano_size_is_close_to_nominal() -> None:
    """Con dos modelos igual de buenos, DM rechaza al 5% aproximadamente el 5% de las veces."""
    rng = np.random.default_rng(1)
    rejections = [
        diebold_mariano(rng.normal(size=200), rng.normal(size=200), h=1).p_value < 0.05
        for _ in range(400)
    ]
    assert 0.02 <= np.mean(rejections) <= 0.09
