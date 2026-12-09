"""Pruebas unitarias y de integridad sobre el pipeline completo de Parte A (XM)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.eda.jumps_extractor import compute_jump_metrics
from src.utils.calendar_utils import aggregate_quincenal_to_monthly
from src.utils.data_contract import XM_DIARIO_COLS, XM_QUINCENAL_COLS, validate_dataframe

XM_DIARIO_PATH = Path("data/interim/xm_diario.parquet")
XM_QUINCENAL_PATH = Path("data/interim/xm_quincenal.parquet")


def test_compute_jump_metrics_no_lookahead_leakage() -> None:
    dates = pd.date_range("2020-01-01", periods=260, freq="D")
    rng = np.random.default_rng(7)
    base_prices = 180.0 + rng.normal(0, 15.0, size=len(dates))
    scarcity = np.full(len(dates), 500.0)

    df_orig = pd.DataFrame(
        {
            "date": dates,
            "spot_price_daily": base_prices,
            "scarcity_price_daily": scarcity,
        }
    )
    df_perturbed = df_orig.copy()
    # Alterar drásticamente los últimos 40 días futuros
    df_perturbed.loc[220:, "spot_price_daily"] = 2500.0

    res_orig = compute_jump_metrics(df_orig)
    res_pert = compute_jump_metrics(df_perturbed)

    # Los primeros 220 días no pueden cambiar ni en umbral ni en saltos
    pd.testing.assert_series_equal(
        res_orig.loc[:219, "threshold_p90_daily"],
        res_pert.loc[:219, "threshold_p90_daily"],
    )
    pd.testing.assert_series_equal(
        res_orig.loc[:219, "jump_p90_daily"],
        res_pert.loc[:219, "jump_p90_daily"],
    )


def test_xm_interim_datasets_exist_and_follow_contract() -> None:
    assert XM_DIARIO_PATH.exists(), "Falta data/interim/xm_diario.parquet"
    assert XM_QUINCENAL_PATH.exists(), "Falta data/interim/xm_quincenal.parquet"

    df_d = pd.read_parquet(XM_DIARIO_PATH)
    df_q = pd.read_parquet(XM_QUINCENAL_PATH)

    assert list(df_d.columns) == XM_DIARIO_COLS
    assert list(df_q.columns) == XM_QUINCENAL_COLS
    validate_dataframe(df_d, "xm_diario")
    validate_dataframe(df_q, "xm_quincenal")

    assert len(df_q) == 624  # 26 años (2000-2025) * 24 quincenas


def test_xm_physical_ranges_and_zero_nulls_post_2006_12() -> None:
    df_d = pd.read_parquet(XM_DIARIO_PATH)
    df_q = pd.read_parquet(XM_QUINCENAL_PATH)

    d_post = df_d[df_d["date"] >= pd.Timestamp("2006-12-01")]
    q_post = df_q[df_q["period_id"] >= "2006-12-Q1"]

    assert not d_post.isna().any().any(), f"Nulos diarios post 2006-12: {d_post.isna().sum().to_dict()}"
    assert not q_post.isna().any().any(), f"Nulos quincenales post 2006-12: {q_post.isna().sum().to_dict()}"

    # Validación de rangos físicos razonables
    assert (df_q["reservoir_useful_pct"] > 0).all() and (df_q["reservoir_useful_pct"] <= 100.0).all()
    assert (df_q["inflows_pct_mean"] > 0).all()
    assert (df_q["spot_price_mean"] > 0).all()
    assert (df_q["thermal_gen_gwh"] >= 0).all()
    assert (df_q["avail_capacity_mw"] > 5000.0).all() and (df_q["avail_capacity_mw"] < 35000.0).all()
    assert (df_q["demand_sin_gwh"] > 1000.0).all()


def test_xm_quincenal_reconciles_to_monthly() -> None:
    df_d = pd.read_parquet(XM_DIARIO_PATH)
    df_q = pd.read_parquet(XM_QUINCENAL_PATH)

    monthly_from_q = aggregate_quincenal_to_monthly(
        df_q,
        mean_cols=["spot_price_mean", "reservoir_useful_pct"],
        sum_cols=["demand_sin_gwh", "jump_days_p90"],
    )
    df_d["month_id"] = df_d["date"].dt.strftime("%Y-%m")
    monthly_from_d = df_d.groupby("month_id", as_index=False).agg(
        spot_price_mean=("spot_price_daily", "mean"),
        demand_sin_gwh=("demand_sin_gwh", "sum"),
    )

    merged = monthly_from_q.merge(monthly_from_d, on="month_id", suffixes=("_q", "_d"))
    max_diff_spot = (merged["spot_price_mean_q"] - merged["spot_price_mean_d"]).abs().max()
    max_diff_dem = (merged["demand_sin_gwh_q"] - merged["demand_sin_gwh_d"]).abs().max()

    assert max_diff_spot < 1e-6
    assert max_diff_dem < 1e-6
