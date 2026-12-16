"""Pruebas del módulo de selección de variables por horizonte (Pilar 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.horizon_selection import (
    ccf_by_horizon,
    mutual_info_by_horizon,
    run_horizon_selection,
    select_by_horizon,
    vif_table,
)
from src.utils.calendar_utils import build_quincenal_calendar


def _synthetic(n_years: int = 16, seed: int = 0) -> pd.DataFrame:
    """y(t) = x_lead(t-4) + ruido : x_lead anticipa el precio exactamente 4 quincenas (2 meses)."""
    cal = build_quincenal_calendar(2000, 2000 + n_years - 1)
    rng = np.random.default_rng(seed)
    n = len(cal)
    x_lead = rng.normal(size=n)
    y = np.r_[np.zeros(4), x_lead[:-4]] + 0.1 * rng.normal(size=n)
    return cal.assign(
        spot_price_mean_real=y,
        x_lead=x_lead,
        x_noise=rng.normal(size=n),
        x_dup=x_lead + 0.01 * rng.normal(size=n),
    )


def test_ccf_and_mi_peak_at_the_true_horizon() -> None:
    df = _synthetic()
    ccf = ccf_by_horizon(df, ["x_lead", "x_noise"], "spot_price_mean_real", horizons=(1, 4), max_lag=0)
    r = ccf.set_index(["variable", "h"])["ccf_lag0"]
    assert r[("x_lead", 4)] > 0.9
    assert abs(r[("x_lead", 1)]) < 0.25
    assert abs(r[("x_noise", 4)]) < 0.25
    mi = mutual_info_by_horizon(df, ["x_lead", "x_noise"], "spot_price_mean_real", horizons=(4,))
    m = mi.set_index("variable")["mi"]
    assert m["x_lead"] > 5 * max(m["x_noise"], 0.01)


def test_selection_uses_only_training_rows() -> None:
    df = _synthetic()
    train_end = "2010-12-Q2"
    perturbed = df.copy()
    future = perturbed["period_id"] > train_end
    perturbed.loc[future, ["spot_price_mean_real", "x_lead", "x_noise"]] = 1e6
    kw = dict(target="spot_price_mean_real", train_end=train_end, horizons=(1, 4),
              features=["x_lead", "x_noise"], run_contract_test=False)
    a = run_horizon_selection(df, **kw)
    b = run_horizon_selection(perturbed, **kw)
    pd.testing.assert_frame_equal(a.ccf, b.ccf)
    pd.testing.assert_frame_equal(a.mi, b.mi)
    pd.testing.assert_frame_equal(a.stationarity, b.stationarity)
    assert a.selected == b.selected


def test_vif_flags_collinearity_and_selection_drops_redundant() -> None:
    df = _synthetic()
    vif = vif_table(df, ["x_lead", "x_dup", "x_noise"]).set_index("variable")["vif"]
    assert vif["x_dup"] > 100 and vif["x_noise"] < 2
    mi = mutual_info_by_horizon(df, ["x_lead", "x_dup", "x_noise"], "spot_price_mean_real", horizons=(4,))
    rho = df[["x_lead", "x_dup", "x_noise"]].corr(method="spearman")
    chosen = select_by_horizon(mi, rho, top_k=3, rho_max=0.85)[4]
    assert ("x_lead" in chosen) != ("x_dup" in chosen)  # solo uno de los dos gemelos


def test_diff_transform_removes_spurious_trend_correlation() -> None:
    cal = build_quincenal_calendar(2000, 2015)
    rng = np.random.default_rng(3)
    n = len(cal)
    trend = np.linspace(0, 10, n)
    df = cal.assign(spot_price_mean_real=trend + rng.normal(size=n), x_trend=trend + rng.normal(size=n))
    lvl = ccf_by_horizon(df, ["x_trend"], "spot_price_mean_real", horizons=(4,), max_lag=0)
    dif = ccf_by_horizon(df, ["x_trend"], "spot_price_mean_real", horizons=(4,), max_lag=0, transform="diff")
    assert lvl["ccf_lag0"].iloc[0] > 0.8
    assert abs(dif["ccf_lag0"].iloc[0]) < 0.3
