"""Benchmarks clásicos de la propuesta. Por ahora: Estacional Ingenuo (SARIMA/SARIMAX en Prioridad 4)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

SEASON_QUINCENAL = 24  # 24 quincenas por año


class SeasonalNaiveModel:
    """ŷ(t+h) = y(t+h-24·k), con k el menor entero tal que el dato ya es observado en t.

    En resolución quincenal equivale a ``y_{t-24}`` de la propuesta (``y_{t-12}`` mensual).
    Si ese valor falta (p. ej., enmascarado), retrocede otro año.
    """

    def __init__(self, season: int = SEASON_QUINCENAL, name: str = "SeasonalNaive") -> None:
        self.season = season
        self.name = name

    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None:  # noqa: ARG002
        return None  # No tiene parámetros

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]  # noqa: ARG002
    ) -> pd.DataFrame:
        y = history[target].to_numpy(dtype=float)
        t = len(y) - 1
        out = {}
        for h in horizons:
            k = max(1, math.ceil(h / self.season))
            value = np.nan
            while t + h - k * self.season >= 0:
                cand = y[t + h - k * self.season]
                if np.isfinite(cand):
                    value = cand
                    break
                k += 1
            out[h] = value
        return pd.DataFrame({"point": pd.Series(out)}).rename_axis("h")


class NaiveLastModel:
    """Paseo aleatorio: ŷ(t+h) = y(t). Referencia mínima de persistencia (inercia del precio)."""

    def __init__(self, name: str = "NaiveLast") -> None:
        self.name = name

    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None:  # noqa: ARG002
        return None

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]  # noqa: ARG002
    ) -> pd.DataFrame:
        y = history[target].dropna()
        last = float(y.iloc[-1]) if len(y) else np.nan
        return pd.DataFrame({"point": {h: last for h in horizons}}).rename_axis("h")
