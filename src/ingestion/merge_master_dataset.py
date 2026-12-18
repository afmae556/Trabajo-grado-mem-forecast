"""Integración del Día 11: une XM (Persona A) con fuentes externas (Persona B) y deflacta por IPP.

Pasos (Sección 5 del PLAN_PRIMER_AVANCE_15_DIAS.md):

1. **Unión** estricta por ``period_id`` (inner join) de ``xm_quincenal`` y ``ext_quincenal``, recortada a
   la ventana donde todas las variables del contrato están completas (2006-12-Q1 en adelante, porque
   el Precio de Escasez de XM inicia en diciembre de 2006).
2. **Deflación por IPP**: ``ipp_factor = ipp_base / ipp_index``, con base = último mes de la ventana
   (pesos constantes de ese mes). Genera ``*_real`` para bolsa (media, P90, máximo), escasez, contratos
   No Regulado / Regulado y combustibles. La base es una constante de escala: no introduce
   información futura en la dinámica.
3. **Variables físicas derivadas, todas causales**:

   * ``reservoir_deficit``: embalse − mediana histórica de la misma quincena del año, calculada solo con
     años **anteriores** (mediana expansiva, sobre la serie XM completa desde 2000).
   * ``inflows_to_demand``: índice de aportes (% de la media histórica) / índice de demanda (demanda
     de la quincena / su media móvil de las 24 quincenas previas × 100). Adimensional: > 1 significa
     que el agua llega más holgada que la demanda.
   * ``spread_spot_unreg_lag1``: (bolsa real − contrato No Regulado real) de la quincena anterior.
   * ``ratio_spot_scarcity``: bolsa / escasez de la misma quincena (acuerdo con Persona A: es
     información observada en ``t``; al pronosticar ``t+h`` con ``h ≥ 1`` no hay fuga).
4. **Conciliación mensual**: ``master_mensual.parquet`` ponderando por ``days_in_period`` (promedios) o
   sumando (energías, días de salto). Se verifica que el precio mensual reconstruido coincide con el
   promedio de los precios diarios de XM: max|Δ| < 1e-6.

Uso::

    python -m src.ingestion.merge_master_dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.data_contract import MASTER_QUINCENAL_BASE_COLS, validate_dataframe

XM_Q_PATH = Path("data/interim/xm_quincenal.parquet")
XM_D_PATH = Path("data/interim/xm_diario.parquet")
EXT_PATH = Path("data/interim/ext_quincenal.parquet")
MASTER_Q_PATH = Path("data/processed/master_quincenal.parquet")
MASTER_M_PATH = Path("data/processed/master_mensual.parquet")
WINDOW_START = "2006-12-Q1"

NOMINAL_TO_REAL: dict[str, str] = {
    "spot_price_mean": "spot_price_mean_real",
    "spot_price_p90": "spot_price_p90_real",
    "spot_price_max": "spot_price_max_real",
    "scarcity_price": "scarcity_price_real",
    "contract_unreg_price": "contract_unreg_price_real",
    "contract_reg_price": "contract_reg_price_real",
    "gas_price": "gas_price_real",
    "coal_price": "coal_price_real",
}


def expanding_seasonal_median(values: pd.Series, season_key: pd.Series) -> pd.Series:
    """Mediana de la misma posición estacional usando SOLO años anteriores (sin la observación actual)."""
    out = pd.Series(np.nan, index=values.index, dtype=float)
    for _, idx in values.groupby(season_key).groups.items():
        s = values.loc[idx]
        out.loc[idx] = s.expanding().median().shift(1).to_numpy()
    return out


def add_xm_derived(xm: pd.DataFrame) -> pd.DataFrame:
    """Derivadas que necesitan historia larga (se calculan sobre XM completo, 2000 en adelante)."""
    out = xm.sort_values("period_id").reset_index(drop=True).copy()
    qnum = out["period_id"].str.slice(5, 7).astype(int).sub(1).mul(2) + out["period_id"].str.endswith("Q2").astype(int) + 1
    out["reservoir_deficit"] = out["reservoir_useful_pct"] - expanding_seasonal_median(out["reservoir_useful_pct"], qnum)
    demand_ref = out["demand_sin_gwh"].rolling(24, min_periods=24).mean().shift(1)
    demand_index = 100.0 * out["demand_sin_gwh"] / demand_ref
    out["inflows_to_demand"] = out["inflows_pct_mean"] / demand_index
    return out


def build_master(xm: pd.DataFrame, ext: pd.DataFrame, window_start: str = WINDOW_START) -> pd.DataFrame:
    xm_d = add_xm_derived(xm)
    master = xm_d.merge(ext, on="period_id", how="inner", validate="one_to_one")
    master = master[master["period_id"] >= window_start].sort_values("period_id").reset_index(drop=True)

    ipp_base = float(master["ipp_index"].iloc[-1])
    master["ipp_factor"] = ipp_base / master["ipp_index"]
    for nominal, real in NOMINAL_TO_REAL.items():
        master[real] = master[nominal] * master["ipp_factor"]

    master["spread_spot_unreg_lag1"] = (
        master["spot_price_mean_real"] - master["contract_unreg_price_real"]
    ).shift(1)
    master["ratio_spot_scarcity"] = master["spot_price_mean"] / master["scarcity_price"]

    # La primera quincena pierde el rezago del diferencial: se toma de la quincena previa de XM/ext
    if pd.isna(master.at[0, "spread_spot_unreg_lag1"]):
        prev = xm_d.merge(ext, on="period_id", how="inner")
        prev = prev[prev["period_id"] < window_start].tail(1)
        if len(prev):
            factor = ipp_base / float(prev["ipp_index"].iloc[0])
            master.at[0, "spread_spot_unreg_lag1"] = float(
                (prev["spot_price_mean"].iloc[0] - prev["contract_unreg_price"].iloc[0]) * factor
            )

    ordered = MASTER_QUINCENAL_BASE_COLS + [c for c in master.columns if c not in MASTER_QUINCENAL_BASE_COLS]
    master = master[ordered]
    validate_dataframe(master, "master_quincenal")
    return master


MEAN_COLS_WEIGHTED = [
    "spot_price_mean", "spot_price_mean_real", "reservoir_useful_pct", "inflows_pct_mean",
    "avail_capacity_mw", "scarcity_price", "scarcity_price_real", "contract_unreg_price",
    "contract_unreg_price_real", "contract_reg_price", "contract_reg_price_real", "reservoir_deficit",
    "inflows_to_demand", "ratio_spot_scarcity",
]
SUM_COLS = ["thermal_gen_gwh", "demand_sin_gwh", "jump_days_scarcity", "jump_days_p90", "days_in_period"]
MAX_COLS = ["spot_price_max", "spot_price_max_real", "jump_excess_max"]
LAST_COLS = [  # variables externas causales: lo conocido al cierre del mes (Q2)
    "oni", "oni_delta_3m", "ise_lag2m", "ipp_index", "ipp_factor", "gas_price", "gas_price_real",
    "coal_price", "coal_price_real", "spread_spot_unreg_lag1",
]


def build_monthly(master: pd.DataFrame) -> pd.DataFrame:
    df = master.copy()
    df["year_month"] = df["period_id"].str.slice(0, 7)
    w = df["days_in_period"].astype(float)
    g = df.groupby("year_month", sort=True)
    out = pd.DataFrame(index=g.size().index)
    for col in MEAN_COLS_WEIGHTED:
        if col in df.columns:
            out[col] = (df[col] * w).groupby(df["year_month"]).sum() / w.groupby(df["year_month"]).sum()
    for col in SUM_COLS:
        if col in df.columns:
            out[col] = g[col].sum()
    for col in MAX_COLS:
        if col in df.columns:
            out[col] = g[col].max()
    for col in LAST_COLS:
        if col in df.columns:
            out[col] = g[col].last()
    out["month"] = g["month"].first()
    out["year"] = g["year"].first()
    phase = 2.0 * np.pi * (out["month"] - 1) / 12.0
    out["sin_season"], out["cos_season"] = np.sin(phase), np.cos(phase)
    out["date_start"] = pd.to_datetime(out.index + "-01")
    return out.reset_index()


def reconcile_with_daily(monthly: pd.DataFrame, daily: pd.DataFrame) -> float:
    d = daily.copy()
    d["year_month"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m")
    xm_month = d.groupby("year_month")["spot_price_daily"].mean()
    rec = monthly.set_index("year_month")["spot_price_mean"]
    common = rec.index.intersection(xm_month.index)
    return float((rec.loc[common] - xm_month.loc[common]).abs().max())


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    xm = pd.read_parquet(XM_Q_PATH)
    ext = pd.read_parquet(EXT_PATH)
    master = build_master(xm, ext)
    monthly = build_monthly(master)
    max_diff = reconcile_with_daily(monthly, pd.read_parquet(XM_D_PATH))
    if max_diff >= 1e-6:
        raise ValueError(f"Conciliación mensual falló: max|Δ| = {max_diff:.3e}")
    nulls = master[MASTER_QUINCENAL_BASE_COLS].isna().sum()
    if nulls.any():
        raise ValueError(f"Nulos en el maestro:\n{nulls[nulls > 0]}")
    MASTER_Q_PATH.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(MASTER_Q_PATH, index=False)
    monthly.to_parquet(MASTER_M_PATH, index=False)
    print(
        f"OK master_quincenal: {len(master)} quincenas ({master['period_id'].iloc[0]} → "
        f"{master['period_id'].iloc[-1]}), {master.shape[1]} columnas, 0 nulos en el contrato.\n"
        f"OK master_mensual: {len(monthly)} meses. Conciliación con XM diario: max|Δ| = {max_diff:.2e} COP/kWh.\n"
        f"Base de deflación: IPP de {master['period_id'].iloc[-1][:7]} (pesos constantes de ese mes)."
    )
    return master, monthly


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    run()


if __name__ == "__main__":
    main()
