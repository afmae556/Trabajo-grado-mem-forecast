"""Pruebas del cruce XM + externas que produce master_quincenal (Día 11)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.merge_master_dataset import DEFAULT_START, build_master_quincenal
from src.utils.data_contract import MASTER_QUINCENAL_BASE_COLS

XM_Q_PATH = Path("data/interim/xm_quincenal.parquet")
EXT_Q_PATH = Path("data/interim/ext_quincenal.parquet")

pytestmark = pytest.mark.skipif(
    not (XM_Q_PATH.exists() and EXT_Q_PATH.exists()), reason="Faltan tablas intermedias"
)


@pytest.fixture(scope="module")
def inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(XM_Q_PATH), pd.read_parquet(EXT_Q_PATH)


@pytest.fixture(scope="module")
def master(inputs) -> pd.DataFrame:
    return build_master_quincenal(*inputs)


def test_master_follows_contract_and_window(master: pd.DataFrame) -> None:
    assert list(master.columns) == MASTER_QUINCENAL_BASE_COLS
    assert master["period_id"].iloc[0] == DEFAULT_START
    assert master["period_id"].iloc[-1] == "2025-12-Q2"


def test_master_has_no_nulls_in_default_window(master: pd.DataFrame) -> None:
    assert master.isna().sum().sum() == 0


def test_real_prices_equal_nominal_at_base_period(master: pd.DataFrame) -> None:
    last = master.iloc[-1]
    for col in ["spot_price_mean", "scarcity_price", "contract_unreg_price", "gas_price"]:
        assert np.isclose(last[col], last[f"{col}_real"])


def test_deflation_uses_contemporaneous_ipp(master: pd.DataFrame) -> None:
    ratio = master["spot_price_mean_real"] / master["spot_price_mean"]
    expected = master["ipp_index"].iloc[-1] / master["ipp_index"]
    assert np.allclose(ratio, expected)


def test_spread_is_lagged_one_period(master: pd.DataFrame) -> None:
    spread = master["spot_price_mean_real"] - master["contract_unreg_price_real"]
    assert np.allclose(master["spread_spot_unreg_lag1"].iloc[1:], spread.shift(1).iloc[1:])


def test_reservoir_deficit_is_causal(inputs) -> None:
    """Cambiar el futuro no puede alterar el déficit de periodos pasados."""
    xm, ext = inputs
    base = build_master_quincenal(xm, ext)
    xm_mod = xm.copy()
    xm_mod.loc[xm_mod["period_id"] >= "2020-01-Q1", "reservoir_useful_pct"] = 5.0
    mod = build_master_quincenal(xm_mod, ext)
    past = base["period_id"] < "2020-01-Q1"
    assert np.allclose(base.loc[past, "reservoir_deficit"], mod.loc[past, "reservoir_deficit"])
