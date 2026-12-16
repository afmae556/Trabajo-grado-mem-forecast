"""Integración del Día 11: construye ``data/processed/master_quincenal.parquet``.

Une ``xm_quincenal`` (Persona A) con ``ext_quincenal`` (Persona B) por ``period_id``,
deflacta por IPP las variables monetarias y calcula las variables físicas derivadas
del Contrato de Datos (``MASTER_DERIVED_COLS``).

Convenciones
------------
* Deflactor: ``ipp_index`` contemporáneo (IPP Oferta Interna, dic-2014=100). Los precios
  ``*_real`` quedan en pesos constantes del último periodo de la muestra:
  ``x_real_t = x_t * ipp_base / ipp_t``. Reescalar por una constante no introduce fuga.
* Ventana: por defecto desde ``2006-12-Q1``, primera quincena con Precio de Escasez
  publicado (cargo por confiabilidad). Antes de esa fecha ``scarcity_price`` es nulo.
  Las derivadas se calculan sobre toda la historia disponible y luego se recorta, para que
  la mediana histórica del embalse y el rezago del spread no arranquen vacíos.
* ``reservoir_deficit``: volumen útil menos su mediana expansiva (sólo pasado y presente),
  calculada sobre toda la historia XM desde 2000.
* ``spread_spot_unreg_lag1``: (bolsa real - contrato no regulado real) del periodo anterior.

Uso::

    python -m src.features.merge_master_dataset
    python -m src.features.merge_master_dataset --start 2005-04-Q1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.data_contract import MASTER_QUINCENAL_BASE_COLS, validate_dataframe

XM_Q_PATH = Path("data/interim/xm_quincenal.parquet")
EXT_Q_PATH = Path("data/interim/ext_quincenal.parquet")
MASTER_Q_PATH = Path("data/processed/master_quincenal.parquet")
DEFAULT_START = "2006-12-Q1"

# Variables monetarias nominales -> columna real del contrato
REAL_MAP: dict[str, str] = {
    "spot_price_mean": "spot_price_mean_real",
    "scarcity_price": "scarcity_price_real",
    "contract_unreg_price": "contract_unreg_price_real",
    "contract_reg_price": "contract_reg_price_real",
    "gas_price": "gas_price_real",
    "coal_price": "coal_price_real",
}


def _reservoir_deficit(xm: pd.DataFrame) -> pd.Series:
    """Volumen útil menos su mediana expansiva causal, sobre toda la historia XM."""
    med = xm["reservoir_useful_pct"].expanding(min_periods=1).median()
    return pd.Series(
        (xm["reservoir_useful_pct"] - med).to_numpy(), index=xm["period_id"].astype(str)
    )


def build_master_quincenal(
    xm: pd.DataFrame,
    ext: pd.DataFrame,
    start: str | None = DEFAULT_START,
) -> pd.DataFrame:
    """Cruza XM y externas, deflacta y agrega las derivadas del contrato."""
    xm = xm.sort_values("period_id").reset_index(drop=True)
    ext = ext.sort_values("period_id").reset_index(drop=True)
    xm["period_id"] = xm["period_id"].astype(str)
    ext["period_id"] = ext["period_id"].astype(str)

    deficit = _reservoir_deficit(xm)

    df = xm.merge(ext, on="period_id", how="inner", validate="one_to_one")
    if df.empty:
        raise ValueError("XM y externas no comparten ningún period_id.")

    ipp_base = df["ipp_index"].iloc[-1]
    factor = ipp_base / df["ipp_index"]
    for nominal, real in REAL_MAP.items():
        df[real] = df[nominal] * factor

    df["reservoir_deficit"] = df["period_id"].map(deficit).to_numpy()
    df["inflows_to_demand"] = df["inflows_pct_mean"] / (df["demand_sin_gwh"] / 1000.0)
    df["spread_spot_unreg_lag1"] = (
        df["spot_price_mean_real"] - df["contract_unreg_price_real"]
    ).shift(1)
    df["ratio_spot_scarcity"] = df["spot_price_mean_real"] / df["scarcity_price_real"]

    if start is not None:
        df = df[df["period_id"] >= start].reset_index(drop=True)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[MASTER_QUINCENAL_BASE_COLS]
    validate_dataframe(df, "master_quincenal")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xm", default=str(XM_Q_PATH))
    parser.add_argument("--ext", default=str(EXT_Q_PATH))
    parser.add_argument("--out", default=str(MASTER_Q_PATH))
    parser.add_argument("--start", default=DEFAULT_START, help="Primer period_id (o 'none').")
    args = parser.parse_args()

    start = None if str(args.start).lower() == "none" else args.start
    master = build_master_quincenal(pd.read_parquet(args.xm), pd.read_parquet(args.ext), start=start)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(out, index=False)

    nulls = master.isna().sum()
    nulls = nulls[nulls > 0]
    print(
        f"{out}: {len(master)} quincenas ({master['period_id'].iloc[0]} -> "
        f"{master['period_id'].iloc[-1]}), {master.shape[1]} columnas."
    )
    print("Nulos:", "ninguno" if nulls.empty else nulls.to_dict())


if __name__ == "__main__":
    main()
