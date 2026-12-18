"""Pruebas de la integración del Día 11 (maestro quincenal y mensual)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.merge_master_dataset import (
    add_xm_derived,
    build_master,
    build_monthly,
    expanding_seasonal_median,
    reconcile_with_daily,
)
from src.utils.data_contract import MASTER_QUINCENAL_BASE_COLS

XM_Q = Path("data/interim/xm_quincenal.parquet")
XM_D = Path("data/interim/xm_diario.parquet")
EXT = Path("data/interim/ext_quincenal.parquet")
pytestmark = pytest.mark.skipif(not (XM_Q.exists() and EXT.exists()), reason="Faltan insumos reales")


@pytest.fixture(scope="module")
def master() -> pd.DataFrame:
    return build_master(pd.read_parquet(XM_Q), pd.read_parquet(EXT))


def test_master_contract_window_and_no_nulls(master: pd.DataFrame) -> None:
    assert list(master.columns[: len(MASTER_QUINCENAL_BASE_COLS)]) == MASTER_QUINCENAL_BASE_COLS
    assert master["period_id"].iloc[0] == "2006-12-Q1"
    assert master["period_id"].iloc[-1] == "2025-12-Q2"
    assert len(master) == 458
    assert master["period_id"].is_monotonic_increasing and master["period_id"].is_unique
    assert master[MASTER_QUINCENAL_BASE_COLS].isna().sum().sum() == 0


def test_deflation_base_is_last_month(master: pd.DataFrame) -> None:
    assert master["ipp_factor"].iloc[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(
        master["spot_price_mean_real"], master["spot_price_mean"] * master["ipp_factor"], rtol=1e-12
    )


def test_derived_variables_are_causal() -> None:
    xm = pd.read_parquet(XM_Q)
    cutoff = "2015-01-Q1"
    pert = xm.copy()
    fut = pert["period_id"] >= cutoff
    pert.loc[fut, ["reservoir_useful_pct", "demand_sin_gwh", "inflows_pct_mean"]] *= 3
    a, b = add_xm_derived(xm), add_xm_derived(pert)
    past = a["period_id"] < cutoff
    pd.testing.assert_series_equal(a.loc[past, "reservoir_deficit"], b.loc[past, "reservoir_deficit"])
    pd.testing.assert_series_equal(a.loc[past, "inflows_to_demand"], b.loc[past, "inflows_to_demand"])


def test_expanding_seasonal_median_uses_only_previous_years() -> None:
    vals = pd.Series([1.0, 10.0, 3.0, 20.0, 5.0, 30.0])
    key = pd.Series([1, 2, 1, 2, 1, 2])
    med = expanding_seasonal_median(vals, key)
    assert np.isnan(med.iloc[0]) and np.isnan(med.iloc[1])
    assert med.iloc[2] == 1.0 and med.iloc[4] == 2.0  # mediana de [1, 3]


@pytest.mark.skipif(not XM_D.exists(), reason="Falta xm_diario")
def test_monthly_reconciles_with_xm_daily(master: pd.DataFrame) -> None:
    monthly = build_monthly(master)
    assert len(monthly) == 229
    assert reconcile_with_daily(monthly, pd.read_parquet(XM_D)) < 1e-6
