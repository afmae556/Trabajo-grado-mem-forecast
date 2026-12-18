"""Motor walk-forward de ventana expansiva, sin fuga temporal (Objetivo Específico 3).

Esquema
-------
Para cada origen ``t`` (índice de quincena) el motor:

1. Toma la ventana de entrenamiento ``[0, …, t]`` (expansiva).
2. Ajusta un ``StandardScaler`` **solo** con las filas de esa ventana y transforma con él las
   variables explicativas (y opcionalmente el objetivo). Nunca se usa información de ``t+1`` en
   adelante: ni para escalar, ni para seleccionar, ni para entrenar.
3. Re-entrena el modelo cada ``refit_every`` orígenes (SARIMA es costoso; la NN se puede re-entrenar
   menos seguido) y pronostica ``t+h`` para cada horizonte ``h``.
4. Guarda el pronóstico junto al valor real, el episodio (El Niño u ``Otro``) del periodo objetivo y
   la última quincena usada para entrenar (para auditar la ausencia de fuga).

Prueba de estrés ciega
----------------------
Con ``blind_windows`` las filas de esos periodos se **enmascaran** (NaN) en el conjunto que ve
``fit`` y en el ajuste del escalador, pero el pronóstico sí puede usar la historia observada hasta
``t`` (``predict`` recibe la historia completa). Así se mide si el modelo generaliza a un régimen
de escasez que nunca vio al estimar sus parámetros.

Interfaz de modelos
-------------------
Cualquier modelo con ``name``, ``fit(train, target, features)`` y
``predict(history, target, features, horizons) -> pd.DataFrame`` sirve. ``predict`` devuelve un
DataFrame indexado por ``h`` con la columna ``point`` y, opcionalmente, columnas de cuantiles
``q0.10``, ``q0.50``, … (pinball loss y cobertura se calculan si existen).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.eda.jumps_extractor import EL_NINO_WINDOWS, label_el_nino_episode
from src.evaluation.metrics import (
    diebold_mariano,
    interval_coverage,
    mean_pinball_loss,
    point_metrics,
    winkler_score,
)

ANCHOR_HORIZONS: tuple[int, ...] = (1, 2, 4, 6, 12)  # 15 d, 1 m, 2 m, 3 m, 6 m
HORIZON_LABELS: dict[int, str] = {1: "15d", 2: "1m", 4: "2m", 6: "3m", 12: "6m"}
STRESS_WINDOWS_DEFAULT: list[tuple[str, str]] = [
    (start, end) for name, start, end in EL_NINO_WINDOWS if name != "El Niño 2009-10"
]  # El Niño 2015-16 y 2023-24 (protocolo de la propuesta)


class ForecastModel(Protocol):
    name: str

    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None: ...

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]
    ) -> pd.DataFrame: ...


@dataclass
class WalkForwardConfig:
    target: str = "spot_price_mean_real"
    features: list[str] = field(default_factory=list)
    horizons: tuple[int, ...] = ANCHOR_HORIZONS
    initial_train: int = 192  # 8 años de quincenas: con inicio 2006-12-Q1 el 1er origen es 2014-11-Q2 (cubre El Niño 2015-16)
    step: int = 1  # avance entre orígenes (quincenas)
    refit_every: int = 1  # re-entrenar cada k orígenes
    scale_features: bool = True
    scale_target: bool = False
    blind_windows: list[tuple[str, str]] | None = None  # prueba de estrés ciega
    first_origin: str | None = None  # period_id mínimo como origen (opcional)
    last_origin: str | None = None  # period_id máximo como origen (opcional)

    def __post_init__(self) -> None:
        if self.initial_train < 2:
            raise ValueError("initial_train debe ser >= 2")
        if self.step < 1 or self.refit_every < 1:
            raise ValueError("step y refit_every deben ser >= 1")
        if any(h < 1 for h in self.horizons):
            raise ValueError("Todos los horizontes deben ser >= 1")


@dataclass
class WindowScaler:
    """StandardScaler ajustado exclusivamente sobre la ventana de entrenamiento."""

    columns: list[str]
    scale_target: str | None = None
    _x: StandardScaler | None = None
    _y_mean: float = 0.0
    _y_std: float = 1.0

    def fit(self, train: pd.DataFrame) -> "WindowScaler":
        if self.columns:
            self._x = StandardScaler().fit(train[self.columns].dropna())
        if self.scale_target:
            y = train[self.scale_target].dropna()
            self._y_mean = float(y.mean())
            std = float(y.std(ddof=0))
            self._y_std = std if std > 0 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self._x is not None:
            out[self.columns] = self._x.transform(df[self.columns])
        if self.scale_target:
            out[self.scale_target] = (df[self.scale_target] - self._y_mean) / self._y_std
        return out

    def inverse_target(self, values: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        if not self.scale_target:
            return values
        return values * self._y_std + self._y_mean

    @property
    def feature_means(self) -> np.ndarray | None:
        return None if self._x is None else self._x.mean_


def period_mask(df: pd.DataFrame, windows: Sequence[tuple[str, str]]) -> pd.Series:
    """True para las quincenas cuyo ``date_start`` cae dentro de alguna ventana [inicio, fin]."""
    dates = pd.to_datetime(df["date_start"])
    mask = pd.Series(False, index=df.index)
    for start, end in windows:
        mask |= (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return mask


def _origin_positions(df: pd.DataFrame, cfg: WalkForwardConfig) -> list[int]:
    n = len(df)
    start = cfg.initial_train - 1
    if cfg.first_origin is not None:
        start = max(start, int(np.searchsorted(df["period_id"].to_numpy(), cfg.first_origin)))
    stop = n - min(cfg.horizons)  # al menos un horizonte con valor real
    if cfg.last_origin is not None:
        stop = min(stop, int(np.searchsorted(df["period_id"].to_numpy(), cfg.last_origin, side="right")))
    return list(range(start, stop, cfg.step))


def run_walk_forward(
    df: pd.DataFrame,
    models: Sequence[ForecastModel],
    cfg: WalkForwardConfig,
    copy_models: bool = True,
) -> pd.DataFrame:
    """Ejecuta el walk-forward expansivo para cada modelo y devuelve un DataFrame largo.

    ``copy_models=False`` reutiliza el objeto recibido (útil en tests para inspeccionarlo).
    """
    required = {"period_id", "date_start", cfg.target, *cfg.features}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas para el walk-forward: {sorted(missing)}")
    data = df.sort_values("period_id").reset_index(drop=True)
    if not data["period_id"].is_unique:
        raise ValueError("period_id duplicado")

    episodes = label_el_nino_episode(data["date_start"]).to_numpy()
    blind = (
        period_mask(data, cfg.blind_windows).to_numpy()
        if cfg.blind_windows
        else np.zeros(len(data), dtype=bool)
    )
    masked_cols = [cfg.target, *cfg.features]
    origins = _origin_positions(data, cfg)
    if not origins:
        raise ValueError("No hay orígenes de pronóstico: revisar initial_train y la longitud de la serie")

    records: list[dict[str, object]] = []
    for model_proto in models:
        model = copy.deepcopy(model_proto) if copy_models else model_proto
        scaler: WindowScaler | None = None
        for k, t in enumerate(origins):
            history = data.iloc[: t + 1]  # todo lo observado hasta t (inclusive)
            train = history.copy()
            if blind[: t + 1].any():
                train.loc[blind[: t + 1], masked_cols] = np.nan

            if k % cfg.refit_every == 0 or scaler is None:
                scaler = WindowScaler(
                    columns=list(cfg.features) if cfg.scale_features else [],
                    scale_target=cfg.target if cfg.scale_target else None,
                ).fit(train)
                model.fit(scaler.transform(train), cfg.target, list(cfg.features))
                fit_end = t

            preds = model.predict(scaler.transform(history), cfg.target, list(cfg.features), cfg.horizons)
            preds = scaler.inverse_target(preds)
            for h in cfg.horizons:
                if t + h >= len(data) or h not in preds.index:
                    continue
                row = {
                    "model": model.name,
                    "origin_id": data.at[t, "period_id"],
                    "target_id": data.at[t + h, "period_id"],
                    "train_end_id": data.at[fit_end, "period_id"],
                    "h": h,
                    "y_true": float(data.at[t + h, cfg.target]),
                    "y_pred": float(preds.at[h, "point"]),
                    "episode": episodes[t + h],
                }
                for col in preds.columns:
                    if col.startswith("q"):
                        row[col] = float(preds.at[h, col])
                records.append(row)
    return pd.DataFrame.from_records(records)


def _quantile_columns(frame: pd.DataFrame) -> dict[float, str]:
    out = {}
    for col in frame.columns:
        if col.startswith("q") and frame[col].notna().any():
            try:
                out[float(col[1:])] = col
            except ValueError:
                continue
    return out


def summarize(results: pd.DataFrame, by: Sequence[str] = ("model", "h")) -> pd.DataFrame:
    """Tabla de métricas por grupo (añade 'episode' a ``by`` para desagregar por El Niño)."""
    rows = []
    for keys, grp in results.groupby(list(by), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row.update(point_metrics(grp["y_true"], grp["y_pred"]))
        qcols = _quantile_columns(grp)
        if qcols:
            row["pinball"] = mean_pinball_loss(grp["y_true"], {tau: grp[c] for tau, c in qcols.items()})
            if 0.1 in qcols and 0.9 in qcols:
                row["coverage_p10_p90"] = interval_coverage(grp["y_true"], grp[qcols[0.1]], grp[qcols[0.9]])
                row["winkler_80"] = winkler_score(grp["y_true"], grp[qcols[0.1]], grp[qcols[0.9]], alpha=0.2)
        rows.append(row)
    table = pd.DataFrame(rows)
    if "h" in table.columns:
        table.insert(list(by).index("h") + 1, "horizonte", table["h"].map(HORIZON_LABELS).fillna(table["h"].astype(str) + "q"))
    return table


def summarize_by_regime(results: pd.DataFrame) -> pd.DataFrame:
    """Global + 'El Niño (todos)' + 'Otro' por modelo y horizonte."""
    work = results.copy()
    work["regimen"] = np.where(work["episode"].str.startswith("El Niño"), "El Niño", "Normal")
    glob = summarize(work.assign(regimen="Global"), by=("model", "h", "regimen"))
    split = summarize(work, by=("model", "h", "regimen"))
    return pd.concat([glob, split], ignore_index=True).sort_values(["model", "h", "regimen"]).reset_index(drop=True)


def dm_table(
    results: pd.DataFrame, model_1: str, model_2: str, loss: str = "mse", episode_filter: str | None = None
) -> pd.DataFrame:
    """Diebold–Mariano por horizonte entre dos modelos sobre los mismos periodos objetivo."""
    work = results if episode_filter is None else results[results["episode"].str.startswith(episode_filter)]
    a = work[work["model"] == model_1]
    b = work[work["model"] == model_2]
    merged = a.merge(b, on=["origin_id", "h"], suffixes=("_1", "_2"))
    rows = []
    for h, grp in merged.groupby("h", sort=True):
        res = diebold_mariano(
            grp["y_true_1"] - grp["y_pred_1"], grp["y_true_2"] - grp["y_pred_2"], h=int(h), loss=loss
        )
        rows.append(
            {
                "h": int(h),
                "horizonte": HORIZON_LABELS.get(int(h), f"{h}q"),
                "model_1": model_1,
                "model_2": model_2,
                "n": res.n,
                "dm_stat": res.statistic,
                "p_value": res.p_value,
                "mejor": model_1 if res.mean_loss_diff < 0 else model_2,
            }
        )
    return pd.DataFrame(rows)
