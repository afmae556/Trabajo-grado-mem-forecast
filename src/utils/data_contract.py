"""Contrato de Datos estándar para el trabajo paralelo (Persona A y Persona B)."""

from __future__ import annotations

import re
import pandas as pd

PERIOD_ID_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-Q[12]$")

XM_DIARIO_COLS: list[str] = [
    "date",
    "period_id",
    "spot_price_daily",
    "spot_price_p90_h",
    "spot_price_std_h",
    "reservoir_useful_pct",
    "inflows_pct_mean",
    "thermal_gen_gwh",
    "avail_capacity_mw",
    "demand_sin_gwh",
    "scarcity_price_daily",
    "contract_unreg_price_daily",
]

XM_QUINCENAL_COLS: list[str] = [
    "period_id",
    "date_start",
    "date_end",
    "days_in_period",
    "spot_price_mean",
    "spot_price_std",
    "spot_price_p90",
    "spot_price_max",
    "jump_days_scarcity",
    "jump_days_p90",
    "jump_excess_mean",
    "jump_excess_max",
    "reservoir_useful_pct",
    "inflows_pct_mean",
    "thermal_gen_gwh",
    "avail_capacity_mw",
    "demand_sin_gwh",
    "scarcity_price",
    "contract_unreg_price",
    "contract_reg_price",
]

EXT_QUINCENAL_COLS: list[str] = [
    "period_id",
    "oni",
    "oni_delta_3m",
    "ise_raw",
    "ise_lag2m",
    "ipp_index",
    "gas_price",
    "coal_price",
    "year",
    "month",
    "quincena_num",
    "sin_season",
    "cos_season",
]

MASTER_DERIVED_COLS: list[str] = [
    "spot_price_mean_real",
    "scarcity_price_real",
    "contract_unreg_price_real",
    "contract_reg_price_real",
    "gas_price_real",
    "coal_price_real",
    "reservoir_deficit",
    "inflows_to_demand",
    "spread_spot_unreg_lag1",
    "ratio_spot_scarcity",
]

MASTER_QUINCENAL_BASE_COLS: list[str] = (
    XM_QUINCENAL_COLS
    + [col for col in EXT_QUINCENAL_COLS if col != "period_id"]
    + MASTER_DERIVED_COLS
)

SCHEMAS: dict[str, list[str]] = {
    "xm_diario": XM_DIARIO_COLS,
    "xm_quincenal": XM_QUINCENAL_COLS,
    "ext_quincenal": EXT_QUINCENAL_COLS,
    "master_quincenal": MASTER_QUINCENAL_BASE_COLS,
}


def validate_dataframe(
    df: pd.DataFrame,
    schema_name: str,
    check_no_duplicates: bool = True,
) -> None:
    """Valida que un DataFrame cumpla el Contrato de Datos acordado.

    Raises
    ------
    ValueError
        Si faltan columnas, existen duplicados, hay formato inválido de ``period_id``
        o los registros no están ordenados cronológicamente.
    """
    if schema_name not in SCHEMAS:
        raise ValueError(
            f"Esquema desconocido '{schema_name}'. Válidos: {sorted(SCHEMAS.keys())}"
        )

    expected_cols = SCHEMAS[schema_name]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{schema_name}] Faltan columnas obligatorias del contrato: {missing}"
        )

    if df.empty:
        raise ValueError(f"[{schema_name}] El DataFrame está vacío.")

    invalid_periods = ~df["period_id"].astype(str).str.match(PERIOD_ID_PATTERN)
    if invalid_periods.any():
        examples = df.loc[invalid_periods, "period_id"].head(5).tolist()
        raise ValueError(
            f"[{schema_name}] Formato inválido en 'period_id' (esperado YYYY-MM-Q1/Q2): {examples}"
        )

    key_col = "date" if schema_name == "xm_diario" else "period_id"
    if check_no_duplicates and df[key_col].duplicated().any():
        dups = df.loc[df[key_col].duplicated(), key_col].head(5).tolist()
        raise ValueError(f"[{schema_name}] Existen claves duplicadas en '{key_col}': {dups}")

    if not df[key_col].is_monotonic_increasing:
        raise ValueError(
            f"[{schema_name}] La columna '{key_col}' debe estar ordenada ascendentemente."
        )
