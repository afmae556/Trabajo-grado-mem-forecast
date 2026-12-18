"""Figuras de resultados del walk-forward (Sección 3 del Avance 1).

* ``fig_b1_pronostico_1m_sarimax.png``: precio real vs. mediana y banda P10–P90 de un modelo al
  horizonte de 1 mes, con los episodios El Niño sombreados.
* ``fig_b2_rmse_por_horizonte.png``: RMSE por horizonte y modelo, en dos paneles (todos los periodos
  y solo El Niño).

Uso::

    python -m src.evaluation.plot_results --bench reports/benchmarks --mode normal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.eda.jumps_extractor import EL_NINO_WINDOWS  # noqa: E402
from src.evaluation.walk_forward import HORIZON_LABELS  # noqa: E402

# Paleta categórica (dataviz), orden fijo por modelo: el color sigue a la entidad
MODEL_COLORS = {
    "SeasonalNaive": "#257de0",
    "NaiveLast": "#f47230",
    "SARIMA": "#00b894",
    "SARIMAX": "#f2a600",
    "RidgeDirecto": "#ee7fac",
    "GRU": "#008a17",
    "PI-GRU": "#6a4ce2",
    "Chronos2-Univariado": "#ec4647",
}
MODEL_LABELS = {
    "SeasonalNaive": "Estacional ingenuo", "NaiveLast": "Persistencia", "RidgeDirecto": "Ridge directo",
    "Chronos2-Univariado": "Chronos-2",
}
INK, MUTED, GRID, SHADE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#efefef"


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _period_to_date(pid: pd.Series) -> pd.Series:
    day = pid.str.endswith("Q2").map({True: "16", False: "01"})
    return pd.to_datetime(pid.str.slice(0, 7) + "-" + day)


def plot_forecast_band(res: pd.DataFrame, out: Path, model: str = "SARIMAX", h: int = 2) -> None:
    d = res[(res["model"] == model) & (res["h"] == h)].copy()
    d["date"] = _period_to_date(d["target_id"])
    d = d.sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for name, start, end in EL_NINO_WINDOWS:
        if pd.Timestamp(end) >= d["date"].min():
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=SHADE, zorder=0)
            ax.text(pd.Timestamp(start), 0.98, name, transform=ax.get_xaxis_transform(), fontsize=8,
                    color=MUTED, va="top", ha="left")
    if {"q0.10", "q0.90"} <= set(d.columns):
        ax.fill_between(d["date"], d["q0.10"], d["q0.90"], color="#b6d5f8", linewidth=0, label="Banda P10–P90")
    ax.plot(d["date"], d["y_true"], color=INK, linewidth=1.6, label="Precio real observado")
    ax.plot(d["date"], d["y_pred"], color="#1b64be", linewidth=2, label=f"Mediana {model}")
    ax.set_ylabel("COP/kWh constantes (dic-2025)", fontsize=9, color=MUTED)
    ax.set_title(
        f"Pronóstico a {HORIZON_LABELS.get(h, h)} del precio de bolsa real — {model}, walk-forward expansivo",
        fontsize=10.5, loc="left", color=INK,
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    _style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_rmse_by_horizon(metrics_regime: pd.DataFrame, out: Path) -> None:
    panels = [("Global", "Todos los periodos de prueba"), ("El Niño", "Solo El Niño 2015-16 y 2023-24")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    order = [m for m in MODEL_COLORS if m in set(metrics_regime["model"])]
    for ax, (reg, title) in zip(axes, panels):
        sub = metrics_regime[metrics_regime["regimen"] == reg]
        for model in order:
            s = sub[sub["model"] == model].sort_values("h")
            if s.empty:
                continue
            xs = range(len(s))
            ax.plot(xs, s["rmse"], color=MODEL_COLORS[model], linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(range(5), [HORIZON_LABELS[h] for h in (1, 2, 4, 6, 12)])
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("Horizonte", fontsize=9, color=MUTED)
        _style(ax)
    axes[0].set_ylabel("RMSE (COP/kWh constantes)", fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], color=MODEL_COLORS[m], linewidth=2, marker="o") for m in order]
    fig.legend(handles, [MODEL_LABELS.get(m, m) for m in order], loc="lower center", ncol=len(order),
               frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def make_figures(bench_dir: Path, mode: str = "normal") -> list[Path]:
    res = pd.read_parquet(bench_dir / f"forecasts_{mode}.parquet")
    reg = pd.read_csv(bench_dir / f"metrics_regime_{mode}.csv")
    fig_dir = bench_dir / "figures"
    outs = [fig_dir / f"fig_b1_pronostico_1m_sarimax_{mode}.png", fig_dir / f"fig_b2_rmse_por_horizonte_{mode}.png"]
    plot_forecast_band(res, outs[0])
    plot_rmse_by_horizon(reg, outs[1])
    return outs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default="reports/benchmarks")
    p.add_argument("--mode", default="normal")
    a = p.parse_args()
    for f in make_figures(Path(a.bench), a.mode):
        print(f)


if __name__ == "__main__":
    main()
