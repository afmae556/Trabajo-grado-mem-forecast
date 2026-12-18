"""Benchmarks SARIMA (univariado) y SARIMAX (con variables físicas) multi-horizonte.

Diseño
------
* **Objetivo en logaritmos** (por defecto): el precio de bolsa es asimétrico a la derecha; el
  pronóstico puntual es ``exp(media)`` = mediana condicional y los cuantiles salen de la
  distribución normal de pronóstico en escala log (útiles para Pinball Loss y cobertura).
* **Selección de orden solo con la primera ventana de entrenamiento**: ``d`` por ADF/KPSS y
  ``(p, q)(P, Q)_24`` por AIC en una rejilla pequeña. El orden queda fijo para todo el
  walk-forward (evita fuga por selección); los parámetros sí se re-estiman en cada re-entreno y,
  entre re-entrenos, se filtra la historia nueva con ``results.apply`` (sin re-estimar).
* **SARIMAX causal (``exog_mode="lagged"``, por defecto)**: un modelo directo por horizonte con
  regresores rezagados ``x_{t-h}``. Para pronosticar ``y_{t+h}`` solo se necesitan ``x_{t+1-h} …
  x_t``, todos observados en el origen ``t``: covariables 100% pasadas, sin suponer el futuro.
  ``exog_mode="persistence"`` (alternativa más barata) mantiene constante el último valor
  observado de cada regresor durante el horizonte.
* **Datos faltantes**: el filtro de Kalman tolera NaN en el objetivo, por lo que la prueba de estrés
  ciega (El Niño enmascarado) funciona sin cambios. Si un regresor falta, la fila se trata como
  observación faltante del objetivo.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from src.evaluation.walk_forward import ANCHOR_HORIZONS

SEASON_QUINCENAL = 24
DEFAULT_QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.75, 0.90, 0.95)


def choose_d(y: pd.Series, alpha: float = 0.05) -> int:
    """d = 0 si ADF rechaza raíz unitaria y KPSS no rechaza estacionariedad; si no, d = 1."""
    s = y.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_p = adfuller(s, autolag="AIC")[1]
        kpss_p = kpss(s, regression="c", nlags="auto")[1]
    return 0 if (adf_p < alpha and kpss_p > alpha) else 1


def select_order(
    y: pd.Series,
    season: int = SEASON_QUINCENAL,
    max_p: int = 2,
    max_q: int = 2,
    seasonal_grid: Sequence[tuple[int, int]] = ((0, 0), (1, 0), (0, 1), (1, 1)),
    maxiter: int = 50,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int], pd.DataFrame]:
    """Rejilla AIC sobre (p, q) y (P, Q) con d elegido por pruebas de raíz unitaria (D = 0)."""
    d = choose_d(y)
    rows = []
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        for P, Q in seasonal_grid:
            order, sorder = (p, d, q), (P, 0, Q, season if (P or Q) else 0)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = SARIMAX(y, order=order, seasonal_order=sorder, trend="c" if d == 0 else "n").fit(
                        disp=False, maxiter=maxiter
                    )
                rows.append({"order": order, "seasonal_order": sorder, "aic": res.aic})
            except Exception:  # pragma: no cover - órdenes que no convergen se descartan
                continue
    if not rows:
        raise RuntimeError("Ningún orden SARIMA convergió")
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    best = table.iloc[0]
    return tuple(best["order"]), tuple(best["seasonal_order"]), table


class SarimaxModel:
    """SARIMA (``use_exog=False``) o SARIMAX (``use_exog=True``) compatible con ``run_walk_forward``."""

    def __init__(
        self,
        use_exog: bool = False,
        exog_mode: str = "lagged",
        log_target: bool = True,
        order: tuple[int, int, int] | None = None,
        seasonal_order: tuple[int, int, int, int] | None = None,
        season: int = SEASON_QUINCENAL,
        horizons: Sequence[int] = ANCHOR_HORIZONS,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        max_p: int = 2,
        max_q: int = 2,
        maxiter: int = 50,
        name: str | None = None,
    ) -> None:
        if exog_mode not in ("lagged", "persistence"):
            raise ValueError("exog_mode debe ser 'lagged' o 'persistence'")
        self.use_exog = use_exog
        self.exog_mode = exog_mode
        self.log_target = log_target
        self.order = order
        self.seasonal_order = seasonal_order
        self.season = season
        self.horizons = tuple(horizons)
        self.quantiles = tuple(quantiles)
        self.max_p, self.max_q, self.maxiter = max_p, max_q, maxiter
        self.name = name or ("SARIMAX" if use_exog else "SARIMA")
        self.order_table: pd.DataFrame | None = None
        self._results: dict[int, object] = {}
        self._params: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ utilidades
    def _y(self, frame: pd.DataFrame, target: str) -> pd.Series:
        y = frame[target].astype(float).reset_index(drop=True)
        if self.log_target:
            if (y.dropna() <= 0).any():
                raise ValueError("log_target requiere precios positivos")
            y = np.log(y)
        return y

    def _exog(self, frame: pd.DataFrame, features: list[str], lag: int) -> pd.DataFrame:
        x = frame[features].astype(float).reset_index(drop=True)
        return x.shift(lag) if lag else x

    @staticmethod
    def _align(y: pd.Series, x: pd.DataFrame | None) -> tuple[pd.Series, pd.DataFrame | None]:
        if x is None:
            return y, None
        missing = x.isna().any(axis=1)
        return y.mask(missing), x.fillna(0.0)  # 0 = media de la ventana (variables estandarizadas)

    def _model_keys(self) -> list[int]:
        if self.use_exog and self.exog_mode == "lagged":
            return list(self.horizons)
        return [0]

    def _trend(self) -> str:
        return "c" if self.order is not None and self.order[1] == 0 else "n"

    # ------------------------------------------------------------------ interfaz
    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None:
        y_full = self._y(train, target)
        if self.order is None or self.seasonal_order is None:
            self.order, self.seasonal_order, self.order_table = select_order(
                y_full.dropna().reset_index(drop=True), self.season, self.max_p, self.max_q, maxiter=self.maxiter
            )
        if self.use_exog and not features:
            raise ValueError("SARIMAX requiere al menos una variable exógena")
        for key in self._model_keys():
            x = self._exog(train, features, key) if self.use_exog else None
            y, x = self._align(y_full, x)
            mod = SARIMAX(y, exog=x, order=self.order, seasonal_order=self.seasonal_order, trend=self._trend())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                start = self._params.get(key)
                if start is not None and len(start) != len(mod.start_params):
                    start = None
                res = mod.fit(disp=False, maxiter=self.maxiter, start_params=start)
            self._results[key] = res
            self._params[key] = res.params.to_numpy()

    def _forecast_dist(self, res, y_hist, x_hist, steps, x_future) -> tuple[float, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            applied = res.apply(y_hist, exog=x_hist, refit=False)
            fc = applied.get_forecast(steps=steps, exog=x_future)
        mean = float(np.asarray(fc.predicted_mean)[-1])
        se = float(np.asarray(fc.se_mean)[-1])
        return mean, se

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]
    ) -> pd.DataFrame:
        y_hist_full = self._y(history, target)
        rows: dict[int, dict[str, float]] = {}
        for h in horizons:
            if not self.use_exog:
                mean, se = self._forecast_dist(self._results[0], y_hist_full, None, h, None)
            elif self.exog_mode == "lagged":
                if h not in self._results:
                    continue
                x_hist = self._exog(history, features, h)
                y_hist, x_hist = self._align(y_hist_full, x_hist)
                # Regresores de t+1 … t+h = x_{t+1-h} … x_t (todos observados en el origen)
                x_future = history[features].astype(float).iloc[-h:].fillna(0.0).to_numpy()
                mean, se = self._forecast_dist(self._results[h], y_hist, x_hist, h, x_future)
            else:  # persistence
                x_hist = self._exog(history, features, 0)
                y_hist, x_hist = self._align(y_hist_full, x_hist)
                last = x_hist.iloc[[-1]].to_numpy()
                x_future = np.repeat(last, h, axis=0)
                mean, se = self._forecast_dist(self._results[0], y_hist, x_hist, h, x_future)

            out = {"point": mean}
            for tau in self.quantiles:
                out[f"q{tau:.2f}"] = mean + float(stats.norm.ppf(tau)) * se
            if self.log_target:
                out = {k: float(np.exp(v)) for k, v in out.items()}
            rows[h] = out
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("h")
