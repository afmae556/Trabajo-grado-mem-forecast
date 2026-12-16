"""Pruebas anti-leakage (Persona B).

Bloque 1 (Prioridad 1): rezagos de publicación de las variables externas (ONI, ISE, combustibles).
Los bloques de escalado por ventana y walk-forward se agregan con ``src/evaluation`` (Prioridad 2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.ext_downloader import (
    FUEL_LAG,
    ISE_LAG,
    ONI_LAG,
    build_ext_quincenal,
    monthly_to_quincenal_causal,
)
from src.utils.calendar_utils import build_quincenal_calendar

EXT_PATH = Path("data/interim/ext_quincenal.parquet")


def _monthly(start: str, end: str, seed: int) -> pd.Series:
    idx = pd.period_range(start, end, freq="M")
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(100, 10, len(idx)), index=idx)


def _synthetic_inputs() -> dict[str, pd.Series]:
    return {
        "oni_center": _monthly("2003-01", "2026-12", 1),
        "ise_sa": _monthly("2003-01", "2026-12", 2),
        "ipp": _monthly("2003-01", "2026-12", 3),
        "gas_usd": _monthly("2003-01", "2026-12", 4),
        "coal_usd": _monthly("2003-01", "2026-12", 5),
        "trm": _monthly("2003-01", "2026-12", 6),
    }


def test_publication_lags_are_at_least_two_months_for_oni_and_ise() -> None:
    for lag in (ONI_LAG, ISE_LAG):
        assert lag.q1_months >= 2 and lag.q2_months >= 2
        # En Q1 el dato de M-2 aún no está publicado: el rezago debe ser mayor que en Q2.
        assert lag.q1_months > lag.q2_months
    assert FUEL_LAG.q1_months >= 1 and FUEL_LAG.q2_months >= 1


def test_monthly_to_quincenal_maps_exact_source_month() -> None:
    cal = build_quincenal_calendar(2020, 2020)
    monthly = pd.Series(
        np.arange(1, 25, dtype=float), index=pd.period_range("2019-01", "2020-12", freq="M")
    )
    res = monthly_to_quincenal_causal(monthly, cal, ISE_LAG).set_axis(cal["period_id"])
    # 2020-06-Q2 -> ISE de 2020-04 ; 2020-06-Q1 -> ISE de 2020-03
    assert res["2020-06-Q2"] == monthly[pd.Period("2020-04", "M")]
    assert res["2020-06-Q1"] == monthly[pd.Period("2020-03", "M")]


@pytest.mark.parametrize("col, key", [
    ("oni", "oni_center"),
    ("oni_delta_3m", "oni_center"),
    ("ise_lag2m", "ise_sa"),
    ("gas_price", "gas_usd"),
    ("coal_price", "coal_usd"),
])
def test_future_perturbation_does_not_change_past_features(col: str, key: str) -> None:
    """Alterar los datos de un mes T no puede cambiar ninguna quincena con fecha < T."""
    base = _synthetic_inputs()
    cutoff = pd.Period("2015-06", "M")
    perturbed = {k: v.copy() for k, v in base.items()}
    perturbed[key].loc[perturbed[key].index >= cutoff] = 1e6
    if key in ("gas_usd", "coal_usd"):
        perturbed["trm"] = base["trm"].copy()

    ext_a, _ = build_ext_quincenal(**base, start_year=2006, end_year=2020)
    ext_b, _ = build_ext_quincenal(**perturbed, start_year=2006, end_year=2020)

    # Todas las quincenas que terminan antes de que el mes T termine no pueden verse afectadas
    past = ext_a["period_id"] < "2015-07-Q1"
    pd.testing.assert_series_equal(ext_a.loc[past, col], ext_b.loc[past, col])
    # Y el efecto sí debe aparecer después (la prueba no es trivial)
    assert not ext_a.loc[~past, col].equals(ext_b.loc[~past, col])


@pytest.mark.skipif(not EXT_PATH.exists(), reason="ext_quincenal.parquet aún no generado")
def test_real_ext_ise_lag_matches_publication_calendar() -> None:
    ext = pd.read_parquet(EXT_PATH).set_index("period_id")
    # ise_raw es contemporáneo: ise_lag2m en M-Q2 debe ser el ise_raw de M-2
    assert ext.loc["2024-06-Q2", "ise_lag2m"] == pytest.approx(ext.loc["2024-04-Q1", "ise_raw"])
    assert ext.loc["2024-06-Q1", "ise_lag2m"] == pytest.approx(ext.loc["2024-03-Q1", "ise_raw"])
