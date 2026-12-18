"""EDA físico y análisis de saltos en precios reales deflactados por IPP (base dic-2025)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.eda.jumps_extractor import (
    EL_NINO_WINDOWS,
    _estimate_markov_transitions,
    compute_jump_metrics,
    label_el_nino_episode,
)

MASTER_Q_PATH = Path("data/processed/master_quincenal.parquet")
XM_D_PATH = Path("data/interim/xm_diario.parquet")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

LATE_2024_WINDOW = ("Sequía tardía 2024 (sep-nov)", "2024-09-01", "2024-11-30")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _label_extended_episode(dates: pd.Series) -> pd.Series:
    labels = label_el_nino_episode(dates)
    dt = pd.to_datetime(dates)
    name, start_s, end_s = LATE_2024_WINDOW
    mask = (dt >= pd.Timestamp(start_s)) & (dt <= pd.Timestamp(end_s))
    labels.loc[mask] = name
    return labels


def _shade_el_nino(ax: plt.Axes, add_label: bool = False) -> None:
    for idx, (_, start_s, end_s) in enumerate(EL_NINO_WINDOWS):
        ax.axvspan(
            pd.Timestamp(start_s),
            pd.Timestamp(end_s),
            color="#FEE2E2",
            alpha=0.55,
            zorder=0,
            label="Episodios El Niño (2009-10, 2015-16, 2023-24)" if (add_label and idx == 0) else None,
        )


def build_real_jump_tables_and_figures() -> None:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    master_q = pd.read_parquet(MASTER_Q_PATH).sort_values("period_id").reset_index(drop=True)
    xm_d = pd.read_parquet(XM_D_PATH).sort_values("date").reset_index(drop=True)

    # Recortar serie diaria exactamente a la ventana maestra común (2006-12-01..2025-12-31)
    xm_d = xm_d[xm_d["period_id"] >= master_q["period_id"].iloc[0]].reset_index(drop=True)
    ipp_map = master_q[["period_id", "ipp_index"]]
    xm_d = xm_d.merge(ipp_map, on="period_id", how="left", validate="many_to_one")
    if xm_d["ipp_index"].isna().any():
        raise ValueError("Faltan valores de IPP al mapear a frecuencia diaria.")

    daily_real = compute_jump_metrics(xm_d, ipp_daily=xm_d["ipp_index"])

    # Agregar saltos reales P90 por quincena
    jumps_real_q = (
        daily_real.groupby("period_id", as_index=False)
        .agg(
            jump_days_p90_real=("jump_p90_daily", "sum"),
            jump_days_scarcity_check=("jump_scarcity_daily", "sum"),
            jump_excess_real_mean=(
                "jump_excess_real_daily",
                lambda s: float(s[s > 0].mean()) if (s > 0).any() else 0.0,
            ),
            jump_excess_real_max=("jump_excess_real_daily", "max"),
        )
    )

    df_q = master_q.merge(jumps_real_q, on="period_id", how="left")
    df_q["episode_std"] = label_el_nino_episode(df_q["date_start"])
    df_q["episode_ext"] = _label_extended_episode(df_q["date_start"])

    # 1. Tabla resumen de saltos reales (sobredispersión)
    summary_rows: list[dict[str, object]] = []
    for col, label in [
        ("jump_days_p90_real", "P90_real_IPP"),
        ("jump_days_scarcity", "Precio_Escasez_100pct"),
    ]:
        s_all = df_q[col].dropna()
        m_all = float(s_all.mean())
        v_all = float(s_all.var(ddof=1))
        summary_rows.append(
            {
                "metric": col,
                "label": label,
                "scope": "Global (2006-12 a 2025-12)",
                "n_quincenas": int(len(s_all)),
                "total_jump_days": int(s_all.sum()),
                "mean_days_per_quincena": m_all,
                "var_days_per_quincena": v_all,
                "overdispersion_index_var_div_mean": (v_all / m_all) if m_all > 0 else np.nan,
                "pct_zero_jump_quincenas": float((s_all == 0).mean() * 100.0),
                "max_jump_days_in_quincena": int(s_all.max()),
            }
        )
        for ep_name, _, _ in EL_NINO_WINDOWS:
            s_ep = df_q.loc[df_q["episode_std"] == ep_name, col].dropna()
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
    summary_df.to_csv(REPORTS_DIR / "xm_jumps_summary_real.csv", index=False, encoding="utf-8")

    # 2. Tabla de transiciones de Markov TVTP-MRS sobre precios reales
    trans_p90_real = _estimate_markov_transitions(daily_real, "jump_p90_daily", "P90_real_IPP")
    trans_scar = _estimate_markov_transitions(daily_real, "jump_scarcity_daily", "Precio_Escasez_100pct")
    trans_df = pd.concat([trans_p90_real, trans_scar], ignore_index=True)
    trans_df.to_csv(REPORTS_DIR / "xm_markov_transitions_by_reservoir_real.csv", index=False, encoding="utf-8")

    # 3. Comparación por episodios: Nominal vs. Real (COP constantes dic-2025)
    ep_order = [
        "El Niño 2009-10",
        "El Niño 2015-16",
        "El Niño 2023-24",
        "Sequía tardía 2024 (sep-nov)",
        "Otro",
    ]
    comp_rows: list[dict[str, object]] = []
    for ep in ep_order:
        sub = df_q[df_q["episode_ext"] == ep]
        comp_rows.append(
            {
                "episode": "Normal / Otros periodos" if ep == "Otro" else ep,
                "n_quincenas": int(len(sub)),
                "spot_mean_nom": round(float(sub["spot_price_mean"].mean()), 2),
                "spot_max_nom": round(float(sub["spot_price_mean"].max()), 2),
                "spot_mean_real_dic2025": round(float(sub["spot_price_mean_real"].mean()), 2),
                "spot_max_real_dic2025": round(float(sub["spot_price_mean_real"].max()), 2),
                "contract_unreg_mean_nom": round(float(sub["contract_unreg_price"].mean()), 2),
                "contract_unreg_mean_real_dic2025": round(float(sub["contract_unreg_price_real"].mean()), 2),
                "reservoir_mean_pct": round(float(sub["reservoir_useful_pct"].mean()), 2),
                "reservoir_min_pct": round(float(sub["reservoir_useful_pct"].min()), 2),
                "thermal_gen_mean_gwh": round(float(sub["thermal_gen_gwh"].mean()), 2),
                "jump_days_p90_real_mean": round(float(sub["jump_days_p90_real"].mean()), 2),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(REPORTS_DIR / "xm_episode_comparison_nominal_vs_real.csv", index=False, encoding="utf-8")

    # 4. Figuras a 300 DPI
    _plot_fig5_nominal_vs_real(df_q, FIGURES_DIR / "fig5_nominal_vs_real_ipp_bolsa.png")
    _plot_fig6_creg_real(df_q, FIGURES_DIR / "fig6_creg_precio_real_vs_embalse.png")
    _plot_fig7_mrs_real(df_q, trans_df, summary_df, FIGURES_DIR / "fig7_transiciones_mrs_real_vs_poisson.png")

    print(
        f"EDA Real IPP completado: {len(df_q)} quincenas ({df_q['period_id'].iloc[0]}..{df_q['period_id'].iloc[-1]}).",
        flush=True,
    )


def _plot_fig5_nominal_vs_real(df_q: pd.DataFrame, out_path: Path) -> None:
    dates = pd.to_datetime(df_q["date_start"])
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.8), dpi=300, sharex=True)

    ax0 = axes[0]
    _shade_el_nino(ax0, add_label=True)
    ax0.plot(dates, df_q["spot_price_mean"], color="#94A3B8", linewidth=1.2, linestyle="--", label="Precio de Bolsa Nominal (COP/kWh)")
    ax0.plot(dates, df_q["spot_price_mean_real"], color="#0F172A", linewidth=1.5, label="Precio de Bolsa Real (COP dic-2025/kWh)")
    ax0.set_ylabel("Precio Bolsa (COP/kWh)", fontsize=10)
    ax0.set_title("A. Efecto de la Deflación por IPP en el Precio de Bolsa (2006-12 a 2025-12)", fontsize=11, fontweight="bold")
    ax0.legend(fontsize=8.5, loc="upper left", frameon=True)

    ax1 = axes[1]
    _shade_el_nino(ax1)
    ax1.plot(dates, df_q["contract_unreg_price"], color="#7DD3FC", linewidth=1.3, linestyle="--", label="Contrato No Regulado Nominal")
    ax1.plot(dates, df_q["contract_unreg_price_real"], color="#0284C7", linewidth=1.6, label="Contrato No Regulado Real (COP dic-2025/kWh)")
    ax1.plot(dates, df_q["scarcity_price_real"], color="#DC2626", linewidth=1.1, linestyle=":", label="Precio de Escasez Real (OEF)")
    ax1.set_ylabel("Precio (COP/kWh)", fontsize=10)
    ax1.set_xlabel("Fecha (quincena calendario)", fontsize=10)
    ax1.set_title("B. Contratos del Mercado No Regulado y Precio de Escasez en Términos Reales", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle("Comparación Nominal vs. Constante (IPP Oferta Interna, base diciembre 2025)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig6_creg_real(df_q: pd.DataFrame, out_path: Path) -> None:
    colors = {
        "Otro": "#94A3B8",
        "El Niño 2009-10": "#F59E0B",
        "El Niño 2015-16": "#DC2626",
        "El Niño 2023-24": "#7C3AED",
        "Sequía tardía 2024 (sep-nov)": "#0284C7",
    }
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=300)
    for ep in ["Otro", "El Niño 2009-10", "El Niño 2015-16", "El Niño 2023-24", "Sequía tardía 2024 (sep-nov)"]:
        sub = df_q[df_q["episode_ext"] == ep]
        ax.scatter(
            sub["reservoir_useful_pct"],
            sub["spot_price_mean_real"],
            c=colors[ep],
            label="Normal / Otros periodos" if ep == "Otro" else ep,
            alpha=0.48 if ep == "Otro" else 0.90,
            s=28 if ep == "Otro" else 52,
            edgecolors="white",
            linewidth=0.35,
        )

    bins = np.linspace(df_q["reservoir_useful_pct"].min(), df_q["reservoir_useful_pct"].max(), 12)
    tmp = df_q.copy()
    tmp["bin"] = pd.cut(tmp["reservoir_useful_pct"], bins=bins)
    binned = (
        tmp.groupby("bin", observed=True)
        .agg(
            x=("reservoir_useful_pct", "median"),
            med=("spot_price_mean_real", "median"),
            p90=("spot_price_mean_real", lambda s: np.quantile(s, 0.90)),
        )
        .dropna()
    )
    ax.plot(binned["x"], binned["med"], color="#0F172A", linewidth=2.2, label="Mediana por tramo")
    ax.plot(binned["x"], binned["p90"], color="#B91C1C", linewidth=1.8, linestyle="--", label="Percentil 90 por tramo")
    ax.axvline(45.0, color="#475569", linestyle=":", linewidth=1.2, label="Referencia crítica 45%")
    ax.set_xlabel("Volumen útil de embalses (%)", fontsize=10.5)
    ax.set_ylabel("Precio de bolsa real (COP dic-2025/kWh)", fontsize=10.5)
    ax.set_title("Curva Tipo CREG en Pesos Constantes (dic-2025): Precio Real vs. Volumen Útil", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig7_mrs_real(
    df_q: pd.DataFrame,
    trans_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    ax = axes[0]
    sub_p90 = trans_df[trans_df["threshold_type"] == "P90_real_IPP"].copy()
    sub_scar = trans_df[trans_df["threshold_type"] == "Precio_Escasez_100pct"].copy()
    x = np.arange(len(sub_p90))
    ax.plot(x, sub_p90["p01_normal_to_jump"], marker="o", linewidth=2.0, color="#0284C7", label="p01: Normal -> Salto (P90 Real IPP)")
    ax.plot(x, sub_p90["p11_stay_in_jump"], marker="s", linewidth=2.0, color="#DC2626", label="p11: Seguir en Salto (P90 Real IPP)")
    ax.plot(x, sub_scar["p01_normal_to_jump"], marker="^", linestyle="--", linewidth=1.5, color="#0D9488", label="p01: Normal -> Salto (Escasez)")
    ax.plot(x, sub_scar["p11_stay_in_jump"], marker="D", linestyle="--", linewidth=1.5, color="#7C3AED", label="p11: Seguir en Salto (Escasez)")
    ax.set_xticks(x)
    ax.set_xticklabels(sub_p90["reservoir_bin"].tolist())
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Nivel de Volumen Útil de Embalses", fontsize=10)
    ax.set_ylabel("Probabilidad empírica de transición diaria", fontsize=10)
    ax.set_title("A. Transiciones de Markov (Precios Reales IPP 2006–2025)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=True, loc="center right")

    ax = axes[1]
    counts = df_q["jump_days_p90_real"].to_numpy()
    k_vals = np.arange(0, 17)
    emp_probs = np.array([(counts == k).mean() for k in k_vals])
    mean_k = float(counts.mean())
    pois_probs = poisson.pmf(k_vals, mu=mean_k)
    glob_row = summary_df[(summary_df["metric"] == "jump_days_p90_real") & (summary_df["scope"].str.startswith("Global"))].iloc[0]
    disp_idx = float(glob_row["overdispersion_index_var_div_mean"])

    ax.bar(k_vals, emp_probs, color="#0284C7", alpha=0.72, label=f"Empírica Real IPP (Media={mean_k:.2f}, Var/Media={disp_idx:.2f})")
    ax.plot(k_vals, pois_probs, color="#DC2626", marker="o", linewidth=1.8, label="Poisson teórica (Var/Media = 1.00)")
    ax.set_xlabel("Número de días con salto P90 Real en una quincena", fontsize=10)
    ax.set_ylabel("Frecuencia relativa", fontsize=10)
    ax.set_title("B. Sobredispersión Real vs. Poisson (Ventana 2006–2025)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")

    fig.suptitle("Validación en Pesos Constantes (dic-2025) del Modelo de Saltos TVTP-MRS", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    build_real_jump_tables_and_figures()
