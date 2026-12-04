"""Generador del dataset sintético (mock) para desarrollo paralelo sin bloqueos."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.calendar_utils import build_quincenal_calendar
from src.utils.data_contract import MASTER_QUINCENAL_BASE_COLS, validate_dataframe

DEFAULT_MOCK_PATH = Path("data/processed/mock_quincenal.parquet")


def generate_mock_quincenal(
    start_year: int = 2006,
    end_year: int = 2025,
    seed: int = 42,
    output_path: Path = DEFAULT_MOCK_PATH,
) -> pd.DataFrame:
    """Genera un dataset quincenal sintético con física estilizada del MEM colombiano.

    Incluye estacionalidad bimodal, tres episodios simulados de El Niño (2009-10,
    2015-16 y 2023-24), precios de contratos no regulados/regulados, IPP creciente,
    ISE con rezago de 2 meses y métricas de saltos consistentes.
    """
    rng = np.random.default_rng(seed)
    cal = build_quincenal_calendar(start_year=start_year, end_year=end_year)
    n = len(cal)

    # Ciclo bimodal colombiano (2 temporadas secas y 2 húmedas por año)
    phase = 2.0 * np.pi * (cal["quincena_num"].to_numpy() - 1) / 24.0
    sin_season = np.sin(phase)
    cos_season = np.cos(phase)
    bimodal = 0.65 * np.cos(2.0 * phase) - 0.35 * np.sin(phase)

    # ONI sintético con 3 picos El Niño: 2009-2010, 2015-2016, 2023-2024
    t_years = cal["year"].to_numpy() + (cal["month"].to_numpy() - 0.5) / 12.0
    nino_signal = (
        1.4 * np.exp(-0.5 * ((t_years - 2009.9) / 0.40) ** 2)
        + 2.3 * np.exp(-0.5 * ((t_years - 2015.9) / 0.45) ** 2)
        + 1.9 * np.exp(-0.5 * ((t_years - 2023.9) / 0.42) ** 2)
        - 1.1 * np.exp(-0.5 * ((t_years - 2011.1) / 0.45) ** 2)
        - 1.0 * np.exp(-0.5 * ((t_years - 2021.8) / 0.55) ** 2)
    )
    oni = np.clip(nino_signal + rng.normal(0, 0.18, size=n), -2.2, 2.7)
    oni_delta_3m = pd.Series(oni).diff(6).fillna(0.0).to_numpy()

    # Aportes hídricos (% de la media histórica) reaccionan al ONI con rezago de 2-3 quincenas
    oni_lag = pd.Series(oni).shift(2).fillna(0.0).to_numpy()
    inflows_pct_mean = np.clip(
        100.0 - 18.0 * oni_lag + 16.0 * bimodal + rng.normal(0, 8.5, size=n),
        32.0,
        175.0,
    )

    # Volumen útil (%) integra aportes con inercia de embalses
    reservoir = np.zeros(n)
    reservoir[0] = 68.0
    for i in range(1, n):
        target_res = 65.0 + 0.32 * (inflows_pct_mean[i] - 100.0) + 6.0 * bimodal[i]
        reservoir[i] = np.clip(0.82 * reservoir[i - 1] + 0.18 * target_res + rng.normal(0, 1.5), 24.0, 92.0)

    # Demanda SIN e ISE con tendencia de crecimiento + control macro rezagado 2 meses (4 quincenas)
    trend = np.linspace(0.0, 1.0, n)
    demand_sin_gwh = (
        2150.0 + 1150.0 * trend + 65.0 * sin_season + rng.normal(0, 35.0, size=n)
    )
    ise_raw = 75.0 + 48.0 * trend + 2.5 * sin_season + rng.normal(0, 1.4, size=n)
    ise_lag2m = pd.Series(ise_raw).shift(4).bfill().to_numpy()

    # IPP creciente (base = 100 al final de 2025)
    ipp_raw = 50.0 * np.exp(0.052 * (t_years - start_year)) + rng.normal(0, 0.4, size=n)
    ipp_index = 100.0 * ipp_raw / ipp_raw[-1]
    ipp_factor = 100.0 / ipp_index

    # Generación térmica y capacidad declarada
    scarcity_stress = np.maximum(0.0, (52.0 - reservoir) / 22.0)
    thermal_gen_gwh = np.clip(
        420.0 + 950.0 * scarcity_stress + 220.0 * trend + rng.normal(0, 45.0, size=n),
        180.0,
        1950.0,
    )
    avail_capacity_mw = 13200.0 + 5200.0 * trend - 450.0 * scarcity_stress + rng.normal(0, 120.0, size=n)

    # Combustibles en pesos nominales (crecen con IPP + ciclos)
    gas_price_real = 18.0 + 4.0 * np.sin(0.5 * trend * np.pi) + rng.normal(0, 0.7, size=n)
    coal_price_real = 11.5 + 3.0 * np.cos(0.4 * trend * np.pi) + rng.normal(0, 0.5, size=n)
    gas_price = gas_price_real / ipp_factor
    coal_price = coal_price_real / ipp_factor

    # Precio real de bolsa, escasez y contratos (no regulado y regulado)
    scarcity_price_real = 560.0 + 80.0 * (gas_price_real - 18.0) / 4.0 + rng.normal(0, 12.0, size=n)
    spot_price_mean_real = np.clip(
        145.0
        + 420.0 * (scarcity_stress ** 1.7)
        + 35.0 * np.maximum(0.0, 85.0 - inflows_pct_mean) / 30.0
        + 14.0 * (gas_price_real - 18.0)
        + rng.normal(0, 18.0, size=n),
        65.0,
        1450.0,
    )

    spot_price_std_real = np.clip(18.0 + 0.34 * (spot_price_mean_real - 120.0), 10.0, 480.0)
    spot_price_p90_real = spot_price_mean_real + 1.25 * spot_price_std_real
    spot_price_max_real = spot_price_mean_real + 2.35 * spot_price_std_real

    # Contratos no regulados reaccionan más rápido que regulados
    expected_stress = pd.Series(scarcity_stress).rolling(3, min_periods=1).mean().to_numpy()
    contract_unreg_real = np.clip(
        210.0 + 210.0 * expected_stress + 8.0 * (gas_price_real - 18.0) + rng.normal(0, 8.0, size=n),
        150.0,
        620.0,
    )
    contract_reg_real = np.clip(
        225.0 + 95.0 * pd.Series(expected_stress).rolling(12, min_periods=1).mean().to_numpy() + rng.normal(0, 4.0, size=n),
        175.0,
        420.0,
    )

    # Conversión a nominal para columnas brutas XM
    spot_price_mean = spot_price_mean_real / ipp_factor
    spot_price_std = spot_price_std_real / ipp_factor
    spot_price_p90 = spot_price_p90_real / ipp_factor
    spot_price_max = spot_price_max_real / ipp_factor
    scarcity_price = scarcity_price_real / ipp_factor
    contract_unreg_price = contract_unreg_real / ipp_factor
    contract_reg_price = contract_reg_real / ipp_factor

    # Conteos y severidad de saltos diarios coherentes con estrés físico
    days = cal["days_in_period"].to_numpy()
    prob_jump_scarcity = np.clip(1.0 / (1.0 + np.exp(-(spot_price_mean_real - 460.0) / 85.0)), 0.0, 0.98)
    prob_jump_p90 = np.clip(1.0 / (1.0 + np.exp(-(spot_price_mean_real - 360.0) / 75.0)), 0.0, 0.98)
    jump_days_scarcity = np.array([rng.binomial(d, p) for d, p in zip(days, prob_jump_scarcity)], dtype=int)
    jump_days_p90 = np.maximum(
        jump_days_scarcity,
        np.array([rng.binomial(d, p) for d, p in zip(days, prob_jump_p90)], dtype=int),
    )
    jump_excess_mean = np.where(
        jump_days_p90 > 0,
        np.maximum(15.0, (spot_price_p90_real - 360.0) * 0.7 + rng.normal(20.0, 8.0, size=n)) / ipp_factor,
        0.0,
    )
    jump_excess_max = np.where(jump_days_p90 > 0, jump_excess_mean * 1.65, 0.0)

    # Derivadas físicas
    reservoir_hist_median = pd.Series(reservoir).expanding().median().to_numpy()
    reservoir_deficit = reservoir - reservoir_hist_median
    inflows_to_demand = inflows_pct_mean / (demand_sin_gwh / 1000.0)
    spread_spot_unreg_lag1 = (
        pd.Series(spot_price_mean_real - contract_unreg_real).shift(1).fillna(0.0).to_numpy()
    )
    ratio_spot_scarcity = spot_price_mean_real / scarcity_price_real

    df = pd.DataFrame(
        {
            "period_id": cal["period_id"],
            "date_start": cal["date_start"],
            "date_end": cal["date_end"],
            "days_in_period": cal["days_in_period"],
            "spot_price_mean": spot_price_mean,
            "spot_price_std": spot_price_std,
            "spot_price_p90": spot_price_p90,
            "spot_price_max": spot_price_max,
            "jump_days_scarcity": jump_days_scarcity,
            "jump_days_p90": jump_days_p90,
            "jump_excess_mean": jump_excess_mean,
            "jump_excess_max": jump_excess_max,
            "reservoir_useful_pct": reservoir,
            "inflows_pct_mean": inflows_pct_mean,
            "thermal_gen_gwh": thermal_gen_gwh,
            "avail_capacity_mw": avail_capacity_mw,
            "demand_sin_gwh": demand_sin_gwh,
            "scarcity_price": scarcity_price,
            "contract_unreg_price": contract_unreg_price,
            "contract_reg_price": contract_reg_price,
            "oni": oni,
            "oni_delta_3m": oni_delta_3m,
            "ise_raw": ise_raw,
            "ise_lag2m": ise_lag2m,
            "ipp_index": ipp_index,
            "gas_price": gas_price,
            "coal_price": coal_price,
            "year": cal["year"],
            "month": cal["month"],
            "quincena_num": cal["quincena_num"],
            "sin_season": sin_season,
            "cos_season": cos_season,
            "spot_price_mean_real": spot_price_mean_real,
            "scarcity_price_real": scarcity_price_real,
            "contract_unreg_price_real": contract_unreg_real,
            "contract_reg_price_real": contract_reg_real,
            "gas_price_real": gas_price_real,
            "coal_price_real": coal_price_real,
            "reservoir_deficit": reservoir_deficit,
            "inflows_to_demand": inflows_to_demand,
            "spread_spot_unreg_lag1": spread_spot_unreg_lag1,
            "ratio_spot_scarcity": ratio_spot_scarcity,
        }
    )

    df = df[MASTER_QUINCENAL_BASE_COLS]
    validate_dataframe(df, "master_quincenal")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return df


if __name__ == "__main__":
    mock_df = generate_mock_quincenal()
    print(f"Mock generado en {DEFAULT_MOCK_PATH}: {mock_df.shape[0]} filas, {mock_df.shape[1]} columnas.")
