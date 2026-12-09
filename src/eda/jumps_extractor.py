"""Extractor parametrizado de saltos diarios, rachas y transiciones de Markov (TVTP-MRS)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

EL_NINO_WINDOWS: list[tuple[str, str, str]] = [
    ("El Niño 2009-10", "2009-07-01", "2010-05-31"),
    ("El Niño 2015-16", "2015-04-01", "2016-06-30"),
    ("El Niño 2023-24", "2023-06-01", "2024-06-30"),
]

RESERVOIR_BINS = [0.0, 35.0, 45.0, 55.0, 65.0, 100.01]
RESERVOIR_LABELS = ["<35%", "35-45%", "45-55%", "55-65%", ">=65%"]


def label_el_nino_episode(dates: pd.Series) -> pd.Series:
    """Etiqueta cada fecha según episodio oficial de El Niño u 'Otro'."""
    dt = pd.to_datetime(dates)
    labels = pd.Series("Otro", index=dt.index, dtype="object")
    for name, start_s, end_s in EL_NINO_WINDOWS:
        mask = (dt >= pd.Timestamp(start_s)) & (dt <= pd.Timestamp(end_s))
        labels.loc[mask] = name
    return labels


def compute_jump_metrics(
    df_daily: pd.DataFrame,
    ipp_daily: pd.Series | None = None,
    rolling_days: int = 1095,
    min_periods_rolling: int = 180,
) -> pd.DataFrame:
    """Calcula indicadores y severidad de saltos diarios sin fuga temporal (anti-leakage).

    Parameters
    ----------
    df_daily:
        DataFrame diario ordenado ascendentemente con columnas ``date``, ``spot_price_daily``
        y ``scarcity_price_daily``.
    ipp_daily:
        Serie opcional del índice IPP alineada al índice o fechas de ``df_daily``.
        Cuando se suministra (Día 11), el umbral estadístico P90 se calcula sobre precios
        reales deflactados en ventana expansiva estricta. Cuando es ``None``, se usa
        ventana móvil retrospectiva de 3 años (1095 días) sobre el precio nominal.
    """
    work = df_daily.sort_values("date").reset_index(drop=True).copy()
    spot = pd.to_numeric(work["spot_price_daily"], errors="coerce")
    scarcity = pd.to_numeric(work["scarcity_price_daily"], errors="coerce")

    # 1. Salto regulatorio (invariante a inflación porque ambos términos están en COP/kWh del mismo día)
    ratio_scarcity = spot / scarcity
    work["ratio_spot_scarcity_daily"] = ratio_scarcity
    has_scar = scarcity.notna() & (scarcity > 0) & spot.notna()
    jump_scar = pd.Series(np.nan, index=work.index, dtype="float64")
    jump_scar.loc[has_scar] = (spot.loc[has_scar] >= scarcity.loc[has_scar]).astype(float)
    work["jump_scarcity_daily"] = jump_scar

    jump_scar_85 = pd.Series(np.nan, index=work.index, dtype="float64")
    jump_scar_85.loc[has_scar] = (spot.loc[has_scar] >= 0.85 * scarcity.loc[has_scar]).astype(float)
    work["jump_scarcity85_daily"] = jump_scar_85

    # 2. Salto estadístico P90 estrictamente causal (shift(1))
    if ipp_daily is not None:
        ipp_vals = pd.to_numeric(pd.Series(ipp_daily).reset_index(drop=True), errors="coerce")
        ipp_base = float(ipp_vals.dropna().iloc[-1])
        factor = ipp_base / ipp_vals
        price_eval = spot * factor
        threshold_eval = price_eval.expanding(min_periods=30).quantile(0.90).shift(1)
        work["spot_price_real_daily"] = price_eval
        work["threshold_p90_real_daily"] = threshold_eval
        threshold_nominal = threshold_eval / factor
    else:
        price_eval = spot
        roll_q = price_eval.rolling(rolling_days, min_periods=min_periods_rolling).quantile(0.90).shift(1)
        exp_q = price_eval.expanding(min_periods=30).quantile(0.90).shift(1)
        threshold_eval = roll_q.fillna(exp_q)
        threshold_nominal = threshold_eval

    work["threshold_p90_daily"] = threshold_nominal
    valid_p90 = threshold_eval.notna() & price_eval.notna()
    jump_p90 = ((price_eval > threshold_eval) & valid_p90).astype(int)
    work["jump_p90_daily"] = jump_p90

    excess_eval = np.where(jump_p90 == 1, np.maximum(0.0, price_eval - threshold_eval), 0.0)
    if ipp_daily is not None:
        ipp_vals = pd.to_numeric(pd.Series(ipp_daily).reset_index(drop=True), errors="coerce")
        ipp_base = float(ipp_vals.dropna().iloc[-1])
        factor = ipp_base / ipp_vals
        work["jump_excess_real_daily"] = excess_eval
        work["jump_excess_daily"] = excess_eval / factor
    else:
        work["jump_excess_daily"] = excess_eval

    return work


def aggregate_jumps_quincenal(df_daily_jumps: pd.DataFrame) -> pd.DataFrame:
    """Agrega las métricas diarias de salto a nivel de quincena calendario (`period_id`)."""
    records: list[dict[str, object]] = []
    for period_id, grp in df_daily_jumps.groupby("period_id", sort=True):
        scar_valid = grp["jump_scarcity_daily"].dropna()
        jump_days_scarcity = float(scar_valid.sum()) if not scar_valid.empty else np.nan
        jump_days_p90 = int(grp["jump_p90_daily"].sum())

        p90_hits = grp.loc[grp["jump_p90_daily"] == 1, "jump_excess_daily"]
        if len(p90_hits) > 0:
            excess_mean = float(p90_hits.mean())
            excess_max = float(p90_hits.max())
        else:
            excess_mean = 0.0
            excess_max = 0.0

        records.append(
            {
                "period_id": period_id,
                "jump_days_scarcity": jump_days_scarcity,
                "jump_days_p90": jump_days_p90,
                "jump_excess_mean": excess_mean,
                "jump_excess_max": excess_max,
            }
        )
    return pd.DataFrame(records).sort_values("period_id").reset_index(drop=True)


def _extract_streaks(
    df: pd.DataFrame,
    flag_col: str,
    threshold_label: str,
) -> pd.DataFrame:
    work = df.dropna(subset=[flag_col]).copy()
    work["flag"] = (work[flag_col] >= 1).astype(int)
    work["block"] = (work["flag"] != work["flag"].shift(1)).cumsum()
    hits = work[work["flag"] == 1]

    rows: list[dict[str, object]] = []
    for _, grp in hits.groupby("block", sort=True):
        start_d = pd.to_datetime(grp["date"].min())
        end_d = pd.to_datetime(grp["date"].max())
        mid_d = start_d + (end_d - start_d) / 2
        ep = str(label_el_nino_episode(pd.Series([mid_d])).iloc[0])
        rows.append(
            {
                "threshold_type": threshold_label,
                "start_date": start_d.strftime("%Y-%m-%d"),
                "end_date": end_d.strftime("%Y-%m-%d"),
                "duration_days": int(len(grp)),
                "episode_label": ep,
                "min_reservoir_pct": float(grp["reservoir_useful_pct"].min()),
                "mean_inflows_pct": float(grp["inflows_pct_mean"].mean()),
                "mean_spot_price": float(grp["spot_price_daily"].mean()),
                "max_spot_price": float(grp["spot_price_daily"].max()),
                "max_ratio_scarcity": float(grp["ratio_spot_scarcity_daily"].max())
                if grp["ratio_spot_scarcity_daily"].notna().any()
                else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["duration_days", "max_spot_price"], ascending=[False, False]).reset_index(drop=True)
    return out


def _estimate_markov_transitions(
    df: pd.DataFrame,
    flag_col: str,
    threshold_label: str,
) -> pd.DataFrame:
    work = df.dropna(subset=[flag_col, "reservoir_useful_pct"]).sort_values("date").copy()
    work["z_curr"] = (work[flag_col] >= 1).astype(int)
    work["z_prev"] = work["z_curr"].shift(1)
    work["date_diff"] = work["date"].diff().dt.days
    work = work[(work["date_diff"] == 1) & work["z_prev"].notna()].copy()
    work["res_bin"] = pd.cut(
        work["reservoir_useful_pct"],
        bins=RESERVOIR_BINS,
        labels=RESERVOIR_LABELS,
        right=False,
    )

    rows: list[dict[str, object]] = []
    for bin_label in RESERVOIR_LABELS:
        sub = work[work["res_bin"] == bin_label]
        from_0 = sub[sub["z_prev"] == 0]
        from_1 = sub[sub["z_prev"] == 1]
        p01 = float((from_0["z_curr"] == 1).mean()) if len(from_0) > 0 else np.nan
        p11 = float((from_1["z_curr"] == 1).mean()) if len(from_1) > 0 else np.nan
        occ_prob = float(sub["z_curr"].mean()) if len(sub) > 0 else np.nan
        rows.append(
            {
                "threshold_type": threshold_label,
                "reservoir_bin": bin_label,
                "total_transitions": int(len(sub)),
                "n_from_normal": int(len(from_0)),
                "n_from_jump": int(len(from_1)),
                "p01_normal_to_jump": p01,
                "p11_stay_in_jump": p11,
                "empirical_jump_share": occ_prob,
            }
        )
    return pd.DataFrame(rows)


def analyze_jump_streaks_and_overdispersion(
    df_daily_jumps: pd.DataFrame,
    df_quincenal: pd.DataFrame,
    output_dir: Path = Path("reports"),
) -> dict[str, pd.DataFrame]:
    """Genera diagnósticos estadísticos de sobredispersión, rachas y transiciones TVTP-MRS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    work_q = df_quincenal.copy()
    work_q["episode_label"] = label_el_nino_episode(work_q["date_start"])

    summary_rows: list[dict[str, object]] = []
    for col, label in [
        ("jump_days_p90", "P90_estadistico"),
        ("jump_days_scarcity", "Precio_Escasez_100pct"),
    ]:
        s_all = work_q[col].dropna()
        mean_v = float(s_all.mean())
        var_v = float(s_all.var(ddof=1))
        disp_idx = var_v / mean_v if mean_v > 0 else np.nan
        summary_rows.append(
            {
                "metric": col,
                "label": label,
                "scope": "Global",
                "n_quincenas": int(len(s_all)),
                "total_jump_days": int(s_all.sum()),
                "mean_days_per_quincena": mean_v,
                "var_days_per_quincena": var_v,
                "overdispersion_index_var_div_mean": disp_idx,
                "pct_zero_jump_quincenas": float((s_all == 0).mean() * 100.0),
                "max_jump_days_in_quincena": int(s_all.max()),
            }
        )
        for ep_name, _, _ in EL_NINO_WINDOWS:
            s_ep = work_q.loc[work_q["episode_label"] == ep_name, col].dropna()
            if s_ep.empty:
                continue
            m_ep = float(s_ep.mean())
            v_ep = float(s_ep.var(ddof=1)) if len(s_ep) > 1 else 0.0
            summary_rows.append(
                {
                    "metric": col,
                    "label": label,
                    "scope": ep_name,
                    "n_quincenas": int(len(s_ep)),
                    "total_jump_days": int(s_ep.sum()),
                    "mean_days_per_quincena": m_ep,
                    "var_days_per_quincena": v_ep,
                    "overdispersion_index_var_div_mean": (v_ep / m_ep) if m_ep > 0 else np.nan,
                    "pct_zero_jump_quincenas": float((s_ep == 0).mean() * 100.0),
                    "max_jump_days_in_quincena": int(s_ep.max()),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "xm_jumps_summary.csv", index=False, encoding="utf-8")

    streaks_p90 = _extract_streaks(df_daily_jumps, "jump_p90_daily", "P90_estadistico")
    streaks_scar = _extract_streaks(df_daily_jumps, "jump_scarcity_daily", "Precio_Escasez_100pct")
    streaks_df = pd.concat([streaks_p90, streaks_scar], ignore_index=True)
    streaks_df.to_csv(output_dir / "xm_el_nino_streaks.csv", index=False, encoding="utf-8")

    trans_p90 = _estimate_markov_transitions(df_daily_jumps, "jump_p90_daily", "P90_estadistico")
    trans_scar = _estimate_markov_transitions(
        df_daily_jumps, "jump_scarcity_daily", "Precio_Escasez_100pct"
    )
    trans_df = pd.concat([trans_p90, trans_scar], ignore_index=True)
    trans_df.to_csv(output_dir / "xm_markov_transitions_by_reservoir.csv", index=False, encoding="utf-8")

    return {
        "summary": summary_df,
        "streaks": streaks_df,
        "transitions": trans_df,
    }
