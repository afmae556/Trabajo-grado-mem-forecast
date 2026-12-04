"""Pruebas unitarias para el calendario quincenal, conciliación mensual y Contrato de Datos."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.utils.calendar_utils import aggregate_quincenal_to_monthly, assign_quincena_period
from src.utils.data_contract import MASTER_QUINCENAL_BASE_COLS, validate_dataframe
from src.utils.mock_generator import generate_mock_quincenal


def test_assign_quincena_period_handles_leap_and_non_leap_february() -> None:
    dates = pd.Series(
        [
            "2023-02-15",
            "2023-02-28",
            "2024-02-16",
            "2024-02-29",
            "2024-01-31",
        ]
    )
    res = assign_quincena_period(dates)

    assert res["period_id"].tolist() == [
        "2023-02-Q1",
        "2023-02-Q2",
        "2024-02-Q2",
        "2024-02-Q2",
        "2024-01-Q2",
    ]
    assert res["days_in_period"].tolist() == [15, 13, 14, 14, 16]


def test_quincenal_to_monthly_exact_weighted_reconciliation() -> None:
    # Mes de 31 días: Q1 (15 días a 100) y Q2 (16 días a 200)
    df_q = pd.DataFrame(
        {
            "period_id": ["2024-01-Q1", "2024-01-Q2"],
            "date_start": pd.to_datetime(["2024-01-01", "2024-01-16"]),
            "date_end": pd.to_datetime(["2024-01-15", "2024-01-31"]),
            "days_in_period": [15, 16],
            "spot_price_mean": [100.0, 200.0],
            "jump_days_p90": [2, 5],
            "spot_price_max": [140.0, 320.0],
        }
    )
    monthly = aggregate_quincenal_to_monthly(
        df_q,
        mean_cols=["spot_price_mean"],
        sum_cols=["jump_days_p90"],
        max_cols=["spot_price_max"],
    )

    expected_weighted = (15 * 100.0 + 16 * 200.0) / 31.0
    assert monthly.loc[0, "month_id"] == "2024-01"
    assert monthly.loc[0, "days_in_month"] == 31
    assert monthly.loc[0, "spot_price_mean"] == pytest.approx(expected_weighted, rel=1e-9)
    assert monthly.loc[0, "jump_days_p90"] == 7.0
    assert monthly.loc[0, "spot_price_max"] == 320.0


def test_mock_quincenal_matches_contract(tmp_path: Path) -> None:
    mock_file = tmp_path / "mock_quincenal.parquet"
    df = generate_mock_quincenal(start_year=2006, end_year=2025, output_path=mock_file)

    assert mock_file.exists()
    assert len(df) == 480
    assert list(df.columns) == MASTER_QUINCENAL_BASE_COLS
    assert not df.isna().any().any()
    validate_dataframe(df, "master_quincenal")
