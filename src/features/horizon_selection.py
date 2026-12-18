"""Selección e importancia de variables dependiente del horizonte (Pilar 1, Prioridad 3).

Para cada horizonte ancla h ∈ {1, 2, 4, 6, 12} quincenas (15d, 1m, 2m, 3m, 6m) mide qué tanto
información aporta cada variable observada en ``t`` sobre el precio en ``t+h``:

1. **Estacionariedad** (ADF + KPSS) en niveles y primeras diferencias.
2. **ACF / PACF** del precio objetivo (figura).
3. **CCF por rezagos** (Spearman, robusta a los picos de escasez): corr(x_{t-k}, y_{t+h}),
   k = 0…24 quincenas. Se reporta el valor en k = 0 y el mejor rezago.
4. **Información Mutua** (kNN, no lineal) entre x_t e y_{t+h}: capta umbrales como el de embalse.
5. **Redundancia**: matriz Spearman y VIF.
6. **Heatmaps** de MI y CCF por horizonte (300 DPI) y selección codiciosa por horizonte
   (ranking por MI descartando variables con |ρ| > ``rho_max`` frente a las ya elegidas).
7. **Prueba del contrato No Regulado**: walk-forward con Ridge directo con y sin
   ``contract_unreg_price`` (y su diferencial frente al regulado), más Diebold–Mariano.

Anti-leakage: los pasos 1–6 usan **solo** filas con ``period_id <= train_end`` y pares
(t, t+h) con ambos extremos dentro de esa ventana. El paso 7 evalúa fuera de muestra con el motor
walk-forward (escalado ajustado por ventana).

Uso::

    python -m src.features.horizon_selection --data data/processed/mock_quincenal.parquet \
        --train-end 2014-11-Q2 --out reports/horizon_selection_mock
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf  # noqa: E402

from src.evaluation.walk_forward import (  # noqa: E402
    ANCHOR_HORIZONS,
    HORIZON_LABELS,
    WalkForwardConfig,
    dm_table,
    run_walk_forward,
    summarize,
)
from src.models.direct_linear import DirectLinearModel  # noqa: E402

TARGET_DEFAULT = "spot_price_mean_real"
DEFAULT_TRAIN_END = "2014-11-Q2"  # = primer origen walk-forward con master desde 2006-12 e initial_train=192

# Bloques físicos (también sirven para la ablación por bloques de la Fase 2)
FEATURE_BLOCKS: dict[str, list[str]] = {
    "Hidroclimática": [
        "reservoir_useful_pct", "inflows_pct_mean", "reservoir_deficit", "inflows_to_demand",
        "oni", "oni_delta_3m",
    ],
    "Oferta": ["thermal_gen_gwh", "avail_capacity_mw", "gas_price_real", "coal_price_real"],
    "Demanda": ["demand_sin_gwh", "ise_lag2m"],
    "Mercado": [
        TARGET_DEFAULT, "scarcity_price_real", "ratio_spot_scarcity", "jump_days_p90",
        "contract_unreg_price_real", "contract_reg_price_real", "spread_spot_unreg_lag1",
    ],
    "Calendario": ["sin_season", "cos_season"],
}
# Nunca candidatas: contemporáneas no publicadas, identificadores o el objetivo nominal
EXCLUDED_ALWAYS = {"ise_raw", "ipp_index", "period_id", "date_start", "date_end", "days_in_period"}

# Paleta (dataviz): secuencial azul 100→700 y divergente azul–gris–rojo
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f18a8a", "#c93637"])
TEXT_DARK, TEXT_LIGHT, GRID = "#1f1f1f", "#ffffff", "#d9d9d9"


def candidate_features(df: pd.DataFrame, target: str = TARGET_DEFAULT) -> list[str]:
    """Variables candidatas presentes en ``df``, en el orden de los bloques físicos."""
    feats = [c for block in FEATURE_BLOCKS.values() for c in block if c in df.columns]
    return [c for c in dict.fromkeys(feats) if c not in EXCLUDED_ALWAYS]


def feature_block(name: str) -> str:
    for block, cols in FEATURE_BLOCKS.items():
        if name in cols:
            return block
    return "Otra"


def _train_slice(df: pd.DataFrame, train_end: str) -> pd.DataFrame:
    data = df.sort_values("period_id").reset_index(drop=True)
    train = data[data["period_id"] <= train_end].reset_index(drop=True)
    if len(train) < 60:
        raise ValueError(f"Ventana de entrenamiento muy corta ({len(train)} quincenas) hasta {train_end}")
    return train


# ---------------------------------------------------------------------------
# 1. Estacionariedad
# ---------------------------------------------------------------------------
def _verdict(adf_p: float, kpss_p: float, alpha: float = 0.05) -> str:
    if adf_p < alpha and kpss_p > alpha:
        return "estacionaria"
    if adf_p >= alpha and kpss_p <= alpha:
        return "raíz unitaria"
    return "ambigua"


def stationarity_table(train: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        for label, series in (("nivel", train[col]), ("diferencia", train[col].diff())):
            s = series.dropna()
            if s.nunique() < 3 or len(s) < 30:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
                kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
            rows.append(
                {
                    "variable": col, "serie": label, "adf_stat": adf_stat, "adf_p": adf_p,
                    "kpss_stat": kpss_stat, "kpss_p": kpss_p, "veredicto": _verdict(adf_p, kpss_p),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3–4. CCF y MI por horizonte
# ---------------------------------------------------------------------------
def _transform_features(train: pd.DataFrame, features: list[str], transform: str) -> pd.DataFrame:
    if transform == "level":
        return train[features]
    if transform == "diff":
        out = train[features].diff()
        for c in ("sin_season", "cos_season"):  # el calendario se deja en nivel
            if c in out.columns:
                out[c] = train[c]
        return out
    raise ValueError("transform debe ser 'level' o 'diff'")


def _future_target(train: pd.DataFrame, target: str, h: int, transform: str) -> pd.Series:
    """Nivel y(t+h) o cambio y(t+h) - y(t) según ``transform`` (solo pares dentro del train)."""
    y = train[target]
    return y.shift(-h) if transform == "level" else y.shift(-h) - y


def ccf_by_horizon(
    train: pd.DataFrame,
    features: list[str],
    target: str,
    horizons=ANCHOR_HORIZONS,
    max_lag: int = 24,
    transform: str = "level",
) -> pd.DataFrame:
    """Spearman corr(x_{t-k}, y_{t+h}) usando solo pares dentro de ``train``."""
    rows = []
    x_all = _transform_features(train, features, transform)
    for h in horizons:
        y_future = _future_target(train, target, h, transform)
        for col in features:
            best_k, best_r, r0 = 0, np.nan, np.nan
            for k in range(0, max_lag + 1):
                pair = pd.concat([x_all[col].shift(k), y_future], axis=1).dropna()
                if len(pair) < 30:
                    continue
                r = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
                if k == 0:
                    r0 = r
                if np.isnan(best_r) or abs(r) > abs(best_r):
                    best_k, best_r = k, r
            rows.append({"variable": col, "h": h, "ccf_lag0": r0, "best_lag": best_k, "ccf_best": best_r})
    return pd.DataFrame(rows)


def mutual_info_by_horizon(
    train: pd.DataFrame,
    features: list[str],
    target: str,
    horizons=ANCHOR_HORIZONS,
    transform: str = "level",
    n_neighbors: int = 5,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    """MI(x_t ; y_{t+h}) con estimador kNN (promedio de varias semillas para reducir ruido)."""
    rows = []
    x_all = _transform_features(train, features, transform)
    for h in horizons:
        y_future = _future_target(train, target, h, transform)
        for col in features:
            pair = pd.concat([x_all[col], y_future], axis=1).dropna()
            if len(pair) < 30 or pair.iloc[:, 0].nunique() < 3:
                mi = np.nan
            else:
                mi = float(np.mean([
                    mutual_info_regression(
                        pair.iloc[:, [0]].to_numpy(), pair.iloc[:, 1].to_numpy(),
                        n_neighbors=n_neighbors, random_state=seed,
                    )[0]
                    for seed in seeds
                ]))
            rows.append({"variable": col, "h": h, "mi": mi})
    out = pd.DataFrame(rows)
    out["mi_norm"] = out["mi"] / out.groupby("h")["mi"].transform("max")
    out["rank"] = out.groupby("h")["mi"].rank(ascending=False, method="min")
    return out


# ---------------------------------------------------------------------------
# 5. Redundancia
# ---------------------------------------------------------------------------
def vif_table(train: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = train[features].dropna()
    x = x.loc[:, x.std(ddof=0) > 0]
    z = (x - x.mean()) / x.std(ddof=0)
    z.insert(0, "const", 1.0)
    vals = z.to_numpy()
    rows = [
        {"variable": col, "vif": float(variance_inflation_factor(vals, i))}
        for i, col in enumerate(z.columns) if col != "const"
    ]
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def select_by_horizon(
    mi: pd.DataFrame, spearman: pd.DataFrame, top_k: int = 8, rho_max: float = 0.85, min_mi_norm: float = 0.05
) -> dict[int, list[str]]:
    """Ranking por MI descartando redundantes (|ρ| > rho_max con una ya elegida)."""
    selected: dict[int, list[str]] = {}
    for h, grp in mi.dropna(subset=["mi"]).groupby("h"):
        chosen: list[str] = []
        for var in grp.sort_values("mi", ascending=False)["variable"]:
            if len(chosen) >= top_k:
                break
            if float(grp.loc[grp["variable"] == var, "mi_norm"].iloc[0]) < min_mi_norm:
                break
            if any(abs(spearman.at[var, c]) > rho_max for c in chosen):
                continue
            chosen.append(var)
        selected[int(h)] = chosen
    return selected


# ---------------------------------------------------------------------------
# 7. ¿Aporta señal el contrato No Regulado?
# ---------------------------------------------------------------------------
def unregulated_contract_test(
    df: pd.DataFrame,
    target: str = TARGET_DEFAULT,
    base_features: list[str] | None = None,
    horizons=ANCHOR_HORIZONS,
    initial_train: int = 192,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward Ridge directo: base vs. base + No Regulado vs. base + No Regulado + diferencial."""
    unreg = "contract_unreg_price_real" if "contract_unreg_price_real" in df.columns else "contract_unreg_price"
    reg = "contract_reg_price_real" if "contract_reg_price_real" in df.columns else "contract_reg_price"
    if unreg not in df.columns:
        raise ValueError("No existe la columna del contrato No Regulado")
    base_default = [
        "reservoir_useful_pct", "inflows_pct_mean", "oni", "thermal_gen_gwh", "gas_price_real",
        "demand_sin_gwh", "sin_season", "cos_season",
    ]
    base = [c for c in (base_features or base_default) if c in df.columns]
    work = df.copy()
    spread_col = "_spread_unreg_reg"
    if reg in work.columns:
        work[spread_col] = work[unreg] - work[reg]

    variants = {"Base": base, "Base+NoRegulado": base + [unreg]}
    if reg in work.columns:
        variants["Base+NoRegulado+Diferencial"] = base + [unreg, spread_col]

    results = []
    for name, feats in variants.items():
        cfg = WalkForwardConfig(target=target, features=feats, horizons=tuple(horizons), initial_train=initial_train)
        results.append(run_walk_forward(work, [DirectLinearModel(name=name)], cfg))
    res = pd.concat(results, ignore_index=True)
    table = summarize(res)[["model", "h", "horizonte", "n", "rmse", "mae", "mape"]]
    dm = dm_table(res, "Base+NoRegulado", "Base")
    return table, dm


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def _heatmap(matrix: pd.DataFrame, title: str, cbar_label: str, out: Path, diverging: bool) -> None:
    fig_h = 0.38 * len(matrix) + 1.6
    fig, ax = plt.subplots(figsize=(7.6, fig_h))
    vmax = float(np.nanmax(np.abs(matrix.to_numpy()))) if diverging else 1.0
    im = ax.imshow(
        matrix.to_numpy(dtype=float), aspect="auto",
        cmap=DIV_CMAP if diverging else SEQ_CMAP,
        vmin=-vmax if diverging else 0.0, vmax=vmax,
    )
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, fontsize=9)
    ax.set_yticks(range(matrix.shape[0]), matrix.index, fontsize=8.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, matrix.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0]), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix.iat[i, j]
            if pd.isna(v):
                continue
            strong = abs(v) / (vmax if vmax else 1) > 0.6
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color=TEXT_LIGHT if strong else TEXT_DARK)
    ax.set_title(title, fontsize=10, loc="left", color=TEXT_DARK, linespacing=1.4)
    ax.set_xlabel("Horizonte de pronóstico", fontsize=9, color=TEXT_DARK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(cbar_label, fontsize=8.5)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def _pivot(table: pd.DataFrame, value: str, features: list[str]) -> pd.DataFrame:
    p = table.pivot(index="variable", columns="h", values=value).reindex(features)
    p.columns = [HORIZON_LABELS.get(int(c), f"{c}q") for c in p.columns]
    p.index = [f"{v}  [{feature_block(v)[:5]}]" for v in p.index]
    return p


def plot_acf_pacf(train: pd.DataFrame, target: str, out: Path, nlags: int = 48) -> None:
    y = train[target].dropna()
    vals = {"ACF": acf(y, nlags=nlags), "PACF": pacf(y, nlags=nlags, method="ywm")}
    conf = 1.96 / np.sqrt(len(y))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for ax, (name, v) in zip(axes, vals.items()):
        lags = np.arange(len(v))
        ax.vlines(lags[1:], 0, v[1:], color="#1b64be", linewidth=2)
        ax.plot(lags[1:], v[1:], "o", color="#1b64be", markersize=3)
        ax.axhspan(-conf, conf, color="#e8e8e8", zorder=0)
        ax.axhline(0, color="#8a8a8a", linewidth=0.8)
        for s in (24, 48):
            ax.axvline(s, color=GRID, linewidth=1, linestyle="--")
        ax.set_title(f"{name} — {target} (train)", fontsize=10, loc="left")
        ax.set_xlabel("Rezago (quincenas; 24 = 1 año)", fontsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
@dataclass
class HorizonSelectionReport:
    train_end: str
    transform: str
    n_train: int
    features: list[str]
    stationarity: pd.DataFrame
    ccf: pd.DataFrame
    mi: pd.DataFrame
    spearman: pd.DataFrame
    vif: pd.DataFrame
    selected: dict[int, list[str]]
    contract_table: pd.DataFrame | None = None
    contract_dm: pd.DataFrame | None = None
    figures: list[Path] = field(default_factory=list)


def run_horizon_selection(
    df: pd.DataFrame,
    target: str = TARGET_DEFAULT,
    train_end: str = DEFAULT_TRAIN_END,
    horizons=ANCHOR_HORIZONS,
    features: list[str] | None = None,
    out_dir: Path | None = None,
    run_contract_test: bool = True,
    top_k: int = 8,
    rho_max: float = 0.85,
    transform: str = "level",
) -> HorizonSelectionReport:
    """``transform='diff'`` relaciona cambios Δx(t) con el cambio del precio y(t+h) - y(t): evita
    correlaciones espurias entre series con tendencia (ISE, demanda, precios deflactados)."""
    train = _train_slice(df, train_end)
    feats = features or candidate_features(df, target)
    feats = [f for f in feats if f in train.columns and train[f].notna().sum() > 30]

    stat = stationarity_table(train, [target] + [f for f in feats if f != target])
    ccf = ccf_by_horizon(train, feats, target, horizons, transform=transform)
    mi = mutual_info_by_horizon(train, feats, target, horizons, transform=transform)
    spearman = train[feats].corr(method="spearman")
    vif = vif_table(train, [f for f in feats if f not in ("sin_season", "cos_season")])
    selected = select_by_horizon(mi, spearman, top_k=top_k, rho_max=rho_max)

    report = HorizonSelectionReport(train_end, transform, len(train), feats, stat, ccf, mi, spearman, vif, selected)
    if run_contract_test and any(c in df.columns for c in ("contract_unreg_price_real", "contract_unreg_price")):
        report.contract_table, report.contract_dm = unregulated_contract_test(df, target, horizons=horizons)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stat.to_csv(out_dir / "stationarity_adf_kpss.csv", index=False)
        ccf.to_csv(out_dir / "ccf_by_horizon.csv", index=False)
        mi.to_csv(out_dir / "mutual_info_by_horizon.csv", index=False)
        spearman.to_csv(out_dir / "spearman_matrix.csv")
        vif.to_csv(out_dir / "vif.csv", index=False)
        (out_dir / "selected_features_by_horizon.json").write_text(
            json.dumps({HORIZON_LABELS.get(h, str(h)): v for h, v in selected.items()}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if report.contract_table is not None:
            report.contract_table.to_csv(out_dir / "contract_unreg_test_metrics.csv", index=False)
            report.contract_dm.to_csv(out_dir / "contract_unreg_test_dm.csv", index=False)
        fig_dir = out_dir / "figures"
        figs = [
            fig_dir / "fig_hs1_mutual_info_heatmap.png",
            fig_dir / "fig_hs2_ccf_heatmap.png",
            fig_dir / "fig_hs3_acf_pacf_target.png",
        ]
        tag = "niveles" if transform == "level" else "cambios"
        _heatmap(_pivot(mi, "mi_norm", feats), f"Información mutua x(t) → precio(t+h)\n{tag} · train ≤ {train_end}",
                 "MI / máx. del horizonte", figs[0], diverging=False)
        _heatmap(_pivot(ccf, "ccf_lag0", feats), f"Spearman x(t) vs precio(t+h)\n{tag} · train ≤ {train_end}",
                 "ρ de Spearman", figs[1], diverging=True)
        plot_acf_pacf(train, target, figs[2])
        report.figures = figs
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Selección de variables por horizonte (Pilar 1)")
    parser.add_argument("--data", default="data/processed/master_quincenal.parquet")
    parser.add_argument("--target", default=TARGET_DEFAULT)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--out", default="reports/horizon_selection")
    parser.add_argument("--transform", choices=["level", "diff"], default="level")
    parser.add_argument("--no-contract-test", action="store_true")
    args = parser.parse_args()
    df = pd.read_parquet(args.data)
    rep = run_horizon_selection(
        df, target=args.target, train_end=args.train_end, out_dir=Path(args.out),
        run_contract_test=not args.no_contract_test, transform=args.transform,
    )
    print(f"Train: {rep.n_train} quincenas hasta {rep.train_end} · {len(rep.features)} candidatas")
    for h, feats in rep.selected.items():
        print(f"  {HORIZON_LABELS.get(h, h):>4}: {', '.join(feats)}")
    if rep.contract_dm is not None:
        print(rep.contract_dm.round(3).to_string(index=False))
    print(f"Salidas en {args.out}/")


if __name__ == "__main__":
    main()
