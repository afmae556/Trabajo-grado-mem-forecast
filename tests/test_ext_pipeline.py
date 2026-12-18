"""Pruebas de integridad de la tabla externa (Persona B) frente al Contrato de Datos."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.utils.data_contract import EXT_QUINCENAL_COLS, validate_dataframe

EXT_PATH = Path("data/interim/ext_quincenal.parquet")
EXTRAS_PATH = Path("data/interim/ext_quincenal_extras.parquet")
XM_Q_PATH = Path("data/interim/xm_quincenal.parquet")

pytestmark = pytest.mark.skipif(not EXT_PATH.exists(), reason="ext_quincenal.parquet aún no generado")


def test_ext_quincenal_follows_contract_exactly() -> None:
    df = pd.read_parquet(EXT_PATH)
    assert list(df.columns) == EXT_QUINCENAL_COLS
    validate_dataframe(df, "ext_quincenal")


def test_ext_quincenal_has_no_nulls_and_covers_xm_window() -> None:
    df = pd.read_parquet(EXT_PATH)
    assert df.isna().sum().sum() == 0
    assert df["period_id"].iloc[0] <= "2006-12-Q1"
    assert df["period_id"].iloc[-1] >= "2025-12-Q2"


def test_ext_joins_with_xm_without_gaps() -> None:
    if not XM_Q_PATH.exists():
        pytest.skip("Faltan datos XM de Persona A")
    ext = pd.read_parquet(EXT_PATH)
    xm = pd.read_parquet(XM_Q_PATH)
    window = xm[xm["period_id"] >= "2006-12-Q1"]["period_id"].astype(str)
    missing = set(window) - set(ext["period_id"].astype(str))
    assert not missing, f"Quincenas XM sin datos externos: {sorted(missing)[:5]}"


def test_extras_aligned_with_ext() -> None:
    ext = pd.read_parquet(EXT_PATH)
    extras = pd.read_parquet(EXTRAS_PATH)
    assert extras["period_id"].tolist() == ext["period_id"].tolist()
    # gas_price (COP) = gas_price_usd x TRM con el mismo rezago
    recon = extras["gas_price_usd"] * extras["trm_cop_usd"]
    assert (recon - ext["gas_price"]).abs().max() < 1e-6


def test_calendar_encoding_is_consistent() -> None:
    df = pd.read_parquet(EXT_PATH)
    assert df["quincena_num"].between(1, 24).all()
    assert ((df["sin_season"] ** 2 + df["cos_season"] ** 2 - 1).abs() < 1e-12).all()
    expected_q = (df["month"] - 1) * 2 + df["period_id"].str.endswith("Q2").astype(int) + 1
    assert (df["quincena_num"] == expected_q).all()
