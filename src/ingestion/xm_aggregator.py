"""Agregador de series XM (Sinergox) a tablas diarias y quincenales según el Contrato de Datos."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.eda.jumps_extractor import (
    aggregate_jumps_quincenal,
    analyze_jump_streaks_and_overdispersion,
    compute_jump_metrics,
)
from src.utils.calendar_utils import assign_quincena_period
from src.utils.data_contract import XM_DIARIO_COLS, XM_QUINCENAL_COLS, validate_dataframe

RAW_XM_DIR = Path("data/raw/xm")
INTERIM_DIR = Path("data/interim")
REPORTS_DIR = Path("reports")

DATE_START = "2000-01-01"
DATE_END = "2025-12-31"


def _load_metric_dir(subdir: str) -> pd.DataFrame:
    folder = RAW_XM_DIR / subdir
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos Parquet en {folder}")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def _hourly_system_to_daily(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    hour_cols = sorted([c for c in df.columns if c.startswith("Values_Hour")])
    clean = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").copy()
    vals = clean[hour_cols].apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame({"date": clean["Date"]})
    out[f"{prefix}_mean"] = vals.mean(axis=1).to_numpy()
    out[f"{prefix}_std_h"] = vals.std(axis=1, ddof=1).to_numpy()
    out[f"{prefix}_p90_h"] = vals.quantile(0.90, axis=1).to_numpy()
    return out


def _hourly_system_long(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    hour_cols = sorted([c for c in df.columns if c.startswith("Values_Hour")])
    clean = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").copy()
    melted = clean[["Date"] + hour_cols].melt(
        id_vars="Date", value_vars=hour_cols, var_name="hour", value_name=col_name
    )
    melted[col_name] = pd.to_numeric(melted[col_name], errors="coerce")
    melted = melted.rename(columns={"Date": "date"}).dropna(subset=[col_name])
    return melted


def _daily_system_series(subdir: str, col_name: str, scale: float = 1.0) -> pd.DataFrame:
    df = _load_metric_dir(subdir)
    clean = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").copy()
    vals = pd.to_numeric(clean["Value"], errors="coerce") * scale
    return pd.DataFrame({"date": clean["Date"], col_name: vals.to_numpy()})


def build_xm_datasets(
    ipp_daily: pd.Series | None = None,
    export_reports: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consolida los datos cacheados de XM en ``xm_diario.parquet`` y ``xm_quincenal.parquet``."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Grilla diaria continua 2000-01-01 .. 2025-12-31
    dates = pd.date_range(DATE_START, DATE_END, freq="D")
    cal_df = assign_quincena_period(dates)
    daily = cal_df[["date", "period_id", "date_start", "date_end", "days_in_period"]].copy()

    # 1. Precio de bolsa horario (para stats diarios y estadísticos horarios exactos por quincena)
    raw_spot = _load_metric_dir("PrecBolsNaci_Sistema")
    spot_daily = _hourly_system_to_daily(raw_spot, "spot").rename(
        columns={
            "spot_mean": "spot_price_daily",
            "spot_std_h": "spot_price_std_h",
            "spot_p90_h": "spot_price_p90_h",
        }
    )
    spot_hourly = _hourly_system_long(raw_spot, "spot_hour")
    spot_hourly = spot_hourly.merge(cal_df[["date", "period_id"]], on="date", how="inner")

    # 2. Contratos No Regulado y Regulado
    raw_unreg = _load_metric_dir("PrecPromContNoRegu_Sistema")
    unreg_daily = _hourly_system_to_daily(raw_unreg, "unreg")[["date", "unreg_mean"]].rename(
        columns={"unreg_mean": "contract_unreg_price_daily"}
    )
    raw_reg = _load_metric_dir("PrecPromContRegu_Sistema")
    reg_daily = _hourly_system_to_daily(raw_reg, "reg")[["date", "reg_mean"]].rename(
        columns={"reg_mean": "contract_reg_price_daily"}
    )

    # 3. Embalses (% volumen útil) y respaldos físicos
    res_pct = _daily_system_series("PorcVoluUtilDiar_Sistema", "reservoir_useful_pct", scale=100.0)
    res_ener = _daily_system_series("VoluUtilDiarEner_Sistema", "volu_ener")
    cap_ener = _daily_system_series("CapaUtilDiarEner_Sistema", "capa_ener")
    res_df = res_pct.merge(res_ener, on="date", how="outer").merge(cap_ener, on="date", how="outer").sort_values("date")
    fallback_res = (res_df["volu_ener"] / res_df["capa_ener"]) * 100.0
    res_df["reservoir_useful_pct"] = res_df["reservoir_useful_pct"].fillna(fallback_res)
    # Corrección de error manifiesto de registro en enero 2000 (CapaUtilDiarEner subestimada a ~7.25 TWh vs 13.75 TWh)
    over_100 = res_df["reservoir_useful_pct"] > 100.0
    if over_100.any():
        valid_cap = res_df.loc[~over_100 & res_df["capa_ener"].notna(), "capa_ener"]
        ref_cap = float(valid_cap.iloc[0]) if not valid_cap.empty else np.nan
        if np.isfinite(ref_cap) and ref_cap > 0:
            res_df.loc[over_100, "reservoir_useful_pct"] = (
                res_df.loc[over_100, "volu_ener"] / ref_cap
            ) * 100.0
    res_df = res_df[["date", "reservoir_useful_pct"]]

    # 4. Aportes hídricos (% media histórica) y respaldo físico
    apor_pct = _daily_system_series("PorcApor_Sistema", "inflows_pct_mean", scale=100.0)
    apor_ener = _daily_system_series("AporEner_Sistema", "apor_ener")
    apor_hist = _daily_system_series("AporEnerMediHist_Sistema", "apor_hist")
    apor_df = apor_pct.merge(apor_ener, on="date", how="outer").merge(apor_hist, on="date", how="outer")
    fallback_apor = (apor_df["apor_ener"] / apor_df["apor_hist"]) * 100.0
    apor_df["inflows_pct_mean"] = apor_df["inflows_pct_mean"].fillna(fallback_apor)
    apor_df = apor_df[["date", "inflows_pct_mean"]]

    # 5. Demanda SIN (kWh -> GWh)
    dema_df = _daily_system_series("DemaSIN_Sistema", "demand_sin_gwh", scale=1e-6)

    # 6. Empalme regulatorio de Precio de Escasez
    pe = _daily_system_series("PrecEsca_Sistema", "prec_esca")
    pa = _daily_system_series("PrecEscaAct_Sistema", "prec_esca_act")
    pm = _daily_system_series("PrecEscaMarg_Sistema", "prec_esca_marg")
    scar_df = pe.merge(pa, on="date", how="outer").merge(pm, on="date", how="outer").sort_values("date")
    # Prioridad regulatoria: PrecEscaAct (dic-2017..feb-2025) -> PrecEscaMarg (>=mar-2025) -> PrecEsca (dic-2006..nov-2017)
    scar_val = scar_df["prec_esca_act"].copy()
    post_act_mask = scar_df["date"] >= pd.Timestamp("2025-03-01")
    scar_val.loc[post_act_mask] = scar_val.loc[post_act_mask].fillna(
        scar_df.loc[post_act_mask, "prec_esca_marg"]
    )
    scar_val = scar_val.fillna(scar_df["prec_esca"])
    scar_df["scarcity_price_daily"] = scar_val
    scar_df = scar_df[["date", "scarcity_price_daily"]]

    # 7. Generación térmica (GWh) y Capacidad disponible declarada (MW) por Recurso
    tech_map = pd.read_csv(RAW_XM_DIR / "resource_technology_map.csv", encoding="utf-8")
    thermal_codes = set(
        tech_map.loc[tech_map["Values_Type"] == "TERMICA", "Values_code"].astype(str).str.strip()
    )

    gene_rec = _load_metric_dir("Gene_Recurso_daily")
    gene_rec["Values_code"] = gene_rec["Values_code"].astype(str).str.strip()
    gene_total_daily = (
        gene_rec.groupby("Date", as_index=False)["DailyValue"]
        .sum()
        .rename(columns={"Date": "date", "DailyValue": "total_gen_kwh"})
    )
    gene_therm_daily = (
        gene_rec[gene_rec["Values_code"].isin(thermal_codes)]
        .groupby("Date", as_index=False)["DailyValue"]
        .sum()
        .rename(columns={"Date": "date", "DailyValue": "thermal_gen_kwh"})
    )
    gene_therm_daily["thermal_gen_gwh"] = gene_therm_daily["thermal_gen_kwh"] * 1e-6
    gene_total_daily["total_gen_gwh"] = gene_total_daily["total_gen_kwh"] * 1e-6

    dispo_rec = _load_metric_dir("DispoDeclarada_Recurso_daily")
    dispo_daily = (
        dispo_rec.groupby("Date", as_index=False)["DailyValue"]
        .sum()
        .rename(columns={"Date": "date", "DailyValue": "avail_capacity_kw"})
    )
    dispo_daily["avail_capacity_mw"] = dispo_daily["avail_capacity_kw"] * 1e-3

    # Merge maestro diario
    for part in [
        spot_daily,
        unreg_daily,
        reg_daily,
        res_df,
        apor_df,
        dema_df,
        scar_df,
        gene_therm_daily[["date", "thermal_gen_gwh"]],
        gene_total_daily[["date", "total_gen_gwh"]],
        dispo_daily[["date", "avail_capacity_mw"]],
    ]:
        daily = daily.merge(part, on="date", how="left")

    daily = daily.sort_values("date").reset_index(drop=True)

    # Guardar conteo de nulos crudos antes de relleno menor de huecos aislados (max 3 días)
    raw_nulls_2000 = daily.isna().sum()
    post2006_mask = daily["date"] >= pd.Timestamp("2006-12-01")
    raw_nulls_2006 = daily.loc[post2006_mask].isna().sum()

    fill_cols = [
        "spot_price_daily",
        "spot_price_p90_h",
        "spot_price_std_h",
        "reservoir_useful_pct",
        "inflows_pct_mean",
        "thermal_gen_gwh",
        "avail_capacity_mw",
        "demand_sin_gwh",
        "contract_unreg_price_daily",
        "contract_reg_price_daily",
    ]
    for col in fill_cols:
        daily[col] = daily[col].ffill(limit=3).bfill(limit=3)

    # Precio de escasez solo se rellena en huecos aislados a partir de 2006-12-01
    daily.loc[post2006_mask, "scarcity_price_daily"] = (
        daily.loc[post2006_mask, "scarcity_price_daily"].ffill(limit=3).bfill(limit=3)
    )

    # 8. Cálculo de saltos diarios (sin leakage)
    daily_with_jumps = compute_jump_metrics(daily, ipp_daily=ipp_daily)

    # Exportar xm_diario.parquet validado
    xm_diario = daily_with_jumps[XM_DIARIO_COLS].copy()
    validate_dataframe(xm_diario, "xm_diario")
    xm_diario.to_parquet(INTERIM_DIR / "xm_diario.parquet", index=False)

    # 9. Agregación quincenal exacta
    spot_q_stats = (
        spot_hourly.groupby("period_id", as_index=False)["spot_hour"]
        .agg(
            spot_price_mean="mean",
            spot_price_std=lambda s: float(np.std(s, ddof=1)),
            spot_price_p90=lambda s: float(np.quantile(s, 0.90)),
            spot_price_max="max",
        )
    )

    jumps_q = aggregate_jumps_quincenal(daily_with_jumps)

    other_q = (
        daily_with_jumps.groupby("period_id", as_index=False)
        .agg(
            date_start=("date_start", "first"),
            date_end=("date_end", "first"),
            days_in_period=("days_in_period", "first"),
            reservoir_useful_pct=("reservoir_useful_pct", "mean"),
            inflows_pct_mean=("inflows_pct_mean", "mean"),
            thermal_gen_gwh=("thermal_gen_gwh", "sum"),
            avail_capacity_mw=("avail_capacity_mw", "mean"),
            demand_sin_gwh=("demand_sin_gwh", "sum"),
            scarcity_price=("scarcity_price_daily", "mean"),
            contract_unreg_price=("contract_unreg_price_daily", "mean"),
            contract_reg_price=("contract_reg_price_daily", "mean"),
        )
    )

    xm_quincenal = (
        other_q.merge(spot_q_stats, on="period_id", how="left")
        .merge(jumps_q, on="period_id", how="left")
        .sort_values("period_id")
        .reset_index(drop=True)
    )
    xm_quincenal = xm_quincenal[XM_QUINCENAL_COLS].copy()
    validate_dataframe(xm_quincenal, "xm_quincenal")
    xm_quincenal.to_parquet(INTERIM_DIR / "xm_quincenal.parquet", index=False)

    if export_reports:
        _export_coverage_table(daily_with_jumps, raw_nulls_2000, raw_nulls_2006)
        analyze_jump_streaks_and_overdispersion(
            daily_with_jumps, xm_quincenal, output_dir=REPORTS_DIR
        )

    print(
        f"Agregación XM lista: xm_diario={xm_diario.shape}, xm_quincenal={xm_quincenal.shape}",
        flush=True,
    )
    return xm_diario, xm_quincenal


def _export_coverage_table(
    daily: pd.DataFrame,
    raw_nulls_2000: pd.Series,
    raw_nulls_2006: pd.Series,
) -> None:
    post2006 = daily[daily["date"] >= pd.Timestamp("2006-12-01")]
    audit_cols = [
        ("spot_price_daily", "COP/kWh"),
        ("spot_price_std_h", "COP/kWh"),
        ("spot_price_p90_h", "COP/kWh"),
        ("reservoir_useful_pct", "%"),
        ("inflows_pct_mean", "%"),
        ("thermal_gen_gwh", "GWh/día"),
        ("avail_capacity_mw", "MW"),
        ("demand_sin_gwh", "GWh/día"),
        ("scarcity_price_daily", "COP/kWh"),
        ("contract_unreg_price_daily", "COP/kWh"),
        ("contract_reg_price_daily", "COP/kWh"),
    ]
    rows: list[dict[str, object]] = []
    for col, unit in audit_cols:
        s = daily[col]
        valid = daily.loc[s.notna(), "date"]
        s06 = post2006[col]
        rows.append(
            {
                "variable": col,
                "unit": unit,
                "first_valid_date": str(valid.min())[:10] if not valid.empty else None,
                "last_valid_date": str(valid.max())[:10] if not valid.empty else None,
                "raw_nulls_2000_2025": int(raw_nulls_2000.get(col, 0)),
                "raw_null_pct_2000_2025": round(float(raw_nulls_2000.get(col, 0)) / len(daily) * 100.0, 3),
                "raw_nulls_2006_12_2025": int(raw_nulls_2006.get(col, 0)),
                "final_nulls_2006_12_2025": int(s06.isna().sum()),
                "min_val": round(float(s.min()), 2),
                "median_val": round(float(s.median()), 2),
                "p90_val": round(float(s.quantile(0.90)), 2),
                "max_val": round(float(s.max()), 2),
            }
        )
    cov_df = pd.DataFrame(rows)
    cov_df.to_csv(REPORTS_DIR / "xm_coverage_quality_table.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    build_xm_datasets()
