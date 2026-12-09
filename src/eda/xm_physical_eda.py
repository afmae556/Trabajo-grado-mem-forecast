"""Generación de figuras EDA físicas del MEM colombiano y Mercado No Regulado (300 DPI)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.eda.jumps_extractor import EL_NINO_WINDOWS, label_el_nino_episode

INTERIM_DIR = Path("data/interim")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

EPISODE_COLORS = {
    "Otro": "#94A3B8",
    "El Niño 2009-10": "#F59E0B",
    "El Niño 2015-16": "#DC2626",
    "El Niño 2023-24": "#7C3AED",
}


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


def _shade_el_nino(ax: plt.Axes, add_label: bool = False) -> None:
    for idx, (name, start_s, end_s) in enumerate(EL_NINO_WINDOWS):
        ax.axvspan(
            pd.Timestamp(start_s),
            pd.Timestamp(end_s),
            color="#FEE2E2",
            alpha=0.55,
            zorder=0,
            label="Episodios El Niño (2009-10, 2015-16, 2023-24)" if (add_label and idx == 0) else None,
        )


def plot_fig1_creg_precio_vs_embalse(df_q: pd.DataFrame, out_path: Path) -> None:
    work = df_q.copy()
    work["episode"] = label_el_nino_episode(work["date_start"])
    work["ratio_scarcity"] = work["spot_price_mean"] / work["scarcity_price"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Panel izquierdo: Precio nominal vs % volumen útil
    ax = axes[0]
    for ep in ["Otro", "El Niño 2009-10", "El Niño 2015-16", "El Niño 2023-24"]:
        sub = work[work["episode"] == ep]
        alpha = 0.45 if ep == "Otro" else 0.88
        size = 24 if ep == "Otro" else 42
        ax.scatter(
            sub["reservoir_useful_pct"],
            sub["spot_price_mean"],
            c=EPISODE_COLORS[ep],
            label="Normal / Neutro" if ep == "Otro" else ep,
            alpha=alpha,
            s=size,
            edgecolors="white",
            linewidth=0.3,
        )
    ax.axvline(45.0, color="#475569", linestyle=":", linewidth=1.1, label="Referencia umbral ~45%")
    ax.set_title("A. Precio de Bolsa Nominal vs. Volumen Útil (2000–2025)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Volumen útil de embalses (%)", fontsize=10)
    ax.set_ylabel("Precio de bolsa promedio quincenal (COP/kWh)", fontsize=10)
    ax.legend(fontsize=8, frameon=True, loc="upper right")

    # Panel derecho: Razón adimensional Bolsa / Escasez (invariante a inflación)
    ax = axes[1]
    sub_scar = work.dropna(subset=["ratio_scarcity"]).copy()
    for ep in ["Otro", "El Niño 2009-10", "El Niño 2015-16", "El Niño 2023-24"]:
        sub = sub_scar[sub_scar["episode"] == ep]
        alpha = 0.45 if ep == "Otro" else 0.88
        size = 24 if ep == "Otro" else 42
        ax.scatter(
            sub["reservoir_useful_pct"],
            sub["ratio_scarcity"],
            c=EPISODE_COLORS[ep],
            label="Normal / Neutro" if ep == "Otro" else ep,
            alpha=alpha,
            s=size,
            edgecolors="white",
            linewidth=0.3,
        )

    # Curva binned (mediana y P90 por tramos de embalse)
    bins = np.linspace(sub_scar["reservoir_useful_pct"].min(), sub_scar["reservoir_useful_pct"].max(), 12)
    sub_scar["bin"] = pd.cut(sub_scar["reservoir_useful_pct"], bins=bins)
    binned = (
        sub_scar.groupby("bin", observed=True)
        .agg(x=("reservoir_useful_pct", "median"), med=("ratio_scarcity", "median"), p90=("ratio_scarcity", lambda s: np.quantile(s, 0.9)))
        .dropna()
    )
    ax.plot(binned["x"], binned["med"], color="#0F172A", linewidth=2.0, label="Mediana por tramo")
    ax.plot(binned["x"], binned["p90"], color="#B91C1C", linewidth=1.6, linestyle="--", label="P90 por tramo")
    ax.axhline(1.0, color="#DC2626", linestyle="-.", linewidth=1.1, label="Umbral Precio de Escasez (ratio = 1.0)")
    ax.set_title("B. Razón Adimensional Bolsa / Escasez vs. Embalses (2006–2025)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Volumen útil de embalses (%)", fontsize=10)
    ax.set_ylabel("Razón Precio de Bolsa / Precio de Escasez", fontsize=10)
    ax.legend(fontsize=8, frameon=True, loc="upper right")

    fig.suptitle("Curva No Lineal Tipo CREG: Sensibilidad del Precio de Bolsa al Estado de Embalses", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_bolsa_vs_contratos_no_regulado(df_q: pd.DataFrame, out_path: Path) -> None:
    dates = pd.to_datetime(df_q["date_start"])
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.2), dpi=300, sharex=True, gridspec_kw={"height_ratios": [2.1, 1.2]})

    ax0 = axes[0]
    _shade_el_nino(ax0, add_label=True)
    ax0.plot(dates, df_q["spot_price_mean"], color="#0F172A", linewidth=1.3, label="Precio de Bolsa (Prom. quincenal)")
    ax0.plot(dates, df_q["contract_unreg_price"], color="#0284C7", linewidth=1.6, label="Contratos Mercado No Regulado")
    ax0.plot(dates, df_q["contract_reg_price"], color="#16A34A", linewidth=1.4, linestyle="--", label="Contratos Mercado Regulado")
    ax0.plot(dates, df_q["scarcity_price"], color="#DC2626", linewidth=1.1, linestyle=":", label="Precio de Escasez (OEF)")
    ax0.set_ylabel("Precio nominal (COP/kWh)", fontsize=10)
    ax0.set_title("Dinámica Comparada: Precio de Bolsa vs. Contratos No Regulados y Regulados (MEM 2000–2025)", fontsize=11.5, fontweight="bold")
    ax0.legend(fontsize=8.5, ncol=3, loc="upper left", frameon=True)

    ax1 = axes[1]
    _shade_el_nino(ax1)
    spread_unreg_reg = df_q["contract_unreg_price"] - df_q["contract_reg_price"]
    spread_spot_unreg = df_q["spot_price_mean"] - df_q["contract_unreg_price"]
    ax1.plot(dates, spread_spot_unreg, color="#EA580C", linewidth=1.1, alpha=0.85, label="Spread Bolsa − Contrato No Regulado")
    ax1.plot(dates, spread_unreg_reg, color="#1D4ED8", linewidth=1.4, label="Diferencial No Regulado − Regulado")
    ax1.axhline(0.0, color="#334155", linewidth=0.9)
    ax1.set_ylabel("Diferencial (COP/kWh)", fontsize=10)
    ax1.set_xlabel("Fecha (quincena calendario)", fontsize=10)
    ax1.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_cadena_hidro_termica_elnino(df_q: pd.DataFrame, out_path: Path) -> None:
    dates = pd.to_datetime(df_q["date_start"])
    fig, axes = plt.subplots(4, 1, figsize=(13.5, 9.2), dpi=300, sharex=True)

    _shade_el_nino(axes[0], add_label=True)
    axes[0].plot(dates, df_q["inflows_pct_mean"], color="#0284C7", linewidth=1.2)
    axes[0].axhline(100.0, color="#475569", linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("Aportes (% media)", fontsize=9.5)
    axes[0].set_title("Cadena Causal Física ENSO -> Aportes -> Embalses -> Térmica -> Precio y Saltos (2000–2025)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)

    _shade_el_nino(axes[1])
    axes[1].plot(dates, df_q["reservoir_useful_pct"], color="#0D9488", linewidth=1.3)
    axes[1].axhline(45.0, color="#DC2626", linestyle=":", linewidth=1.0, label="Referencia crítica 45%")
    axes[1].set_ylabel("Volumen útil (%)", fontsize=9.5)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    _shade_el_nino(axes[2])
    axes[2].plot(dates, df_q["thermal_gen_gwh"], color="#D97706", linewidth=1.2)
    axes[2].set_ylabel("Gen. térmica (GWh)", fontsize=9.5)

    _shade_el_nino(axes[3])
    axes[3].plot(dates, df_q["spot_price_mean"], color="#0F172A", linewidth=1.2, label="Precio de bolsa (COP/kWh)")
    ax3_r = axes[3].twinx()
    ax3_r.bar(dates, df_q["jump_days_p90"], width=12, color="#DC2626", alpha=0.35, label="Días con salto P90")
    ax3_r.set_ylabel("Días salto / quincena", fontsize=9, color="#DC2626")
    ax3_r.set_ylim(0, 18)
    axes[3].set_ylabel("Bolsa (COP/kWh)", fontsize=9.5)
    axes[3].set_xlabel("Fecha (quincena calendario)", fontsize=10)
    axes[3].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_clustering_rachas_y_transiciones_mrs(
    df_q: pd.DataFrame,
    trans_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Panel A: Probabilidades de transición empíricas TVTP-MRS por tramo de volumen útil
    ax = axes[0]
    sub_p90 = trans_df[trans_df["threshold_type"] == "P90_estadistico"].copy()
    sub_scar = trans_df[trans_df["threshold_type"] == "Precio_Escasez_100pct"].copy()
    x = np.arange(len(sub_p90))
    ax.plot(x, sub_p90["p01_normal_to_jump"], marker="o", linewidth=2.0, color="#0284C7", label="p01: Normal -> Salto (P90)")
    ax.plot(x, sub_p90["p11_stay_in_jump"], marker="s", linewidth=2.0, color="#DC2626", label="p11: Seguir en Salto (P90)")
    ax.plot(x, sub_scar["p01_normal_to_jump"], marker="^", linestyle="--", linewidth=1.5, color="#0D9488", label="p01: Normal -> Salto (Escasez)")
    ax.plot(x, sub_scar["p11_stay_in_jump"], marker="D", linestyle="--", linewidth=1.5, color="#7C3AED", label="p11: Seguir en Salto (Escasez)")
    ax.set_xticks(x)
    ax.set_xticklabels(sub_p90["reservoir_bin"].tolist())
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Nivel de Volumen Útil de Embalses", fontsize=10)
    ax.set_ylabel("Probabilidad empírica de transición diaria", fontsize=10)
    ax.set_title("A. Transiciones de Markov Condicionadas al Embalse", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=True, loc="center right")

    # Panel B: Sobredispersión empírica vs Poisson de igual media
    ax = axes[1]
    counts = df_q["jump_days_p90"].to_numpy()
    k_vals = np.arange(0, 17)
    emp_probs = np.array([(counts == k).mean() for k in k_vals])
    mean_k = float(counts.mean())
    pois_probs = poisson.pmf(k_vals, mu=mean_k)

    glob_row = summary_df[(summary_df["metric"] == "jump_days_p90") & (summary_df["scope"] == "Global")].iloc[0]
    disp_idx = float(glob_row["overdispersion_index_var_div_mean"])

    ax.bar(k_vals, emp_probs, color="#0284C7", alpha=0.72, label=f"Empírica XM (Media={mean_k:.2f}, Var/Media={disp_idx:.2f})")
    ax.plot(k_vals, pois_probs, color="#DC2626", marker="o", linewidth=1.8, label=f"Poisson teórica (Var/Media = 1.00)")
    ax.set_xlabel("Número de días con salto P90 en una quincena", fontsize=10)
    ax.set_ylabel("Frecuencia relativa", fontsize=10)
    ax.set_title("B. Evidencia de Clustering / Sobredispersión vs. Poisson", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")

    fig.suptitle("Fundamento Empírico del Módulo de Saltos TVTP-MRS Dependiente de Embalses", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_figures() -> list[Path]:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_q = pd.read_parquet(INTERIM_DIR / "xm_quincenal.parquet")
    trans_df = pd.read_csv(REPORTS_DIR / "xm_markov_transitions_by_reservoir.csv", encoding="utf-8")
    summary_df = pd.read_csv(REPORTS_DIR / "xm_jumps_summary.csv", encoding="utf-8")

    outputs = [
        FIGURES_DIR / "fig1_creg_precio_vs_embalse.png",
        FIGURES_DIR / "fig2_bolsa_vs_contratos_no_regulado.png",
        FIGURES_DIR / "fig3_cadena_hidro_termica_elnino.png",
        FIGURES_DIR / "fig4_clustering_rachas_y_transiciones_mrs.png",
    ]
    plot_fig1_creg_precio_vs_embalse(df_q, outputs[0])
    plot_fig2_bolsa_vs_contratos_no_regulado(df_q, outputs[1])
    plot_fig3_cadena_hidro_termica_elnino(df_q, outputs[2])
    plot_fig4_clustering_rachas_y_transiciones_mrs(df_q, trans_df, summary_df, outputs[3])

    for p in outputs:
        print(f"Figura generada: {p}", flush=True)
    return outputs


if __name__ == "__main__":
    generate_all_figures()
