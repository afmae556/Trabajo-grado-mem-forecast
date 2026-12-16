"""Regresión lineal directa por horizonte (Ridge). Referencia lineal multivariada y herramienta
para pruebas de aporte incremental de variables (p. ej., contrato No Regulado)."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.linear_model import Ridge


class DirectLinearModel:
    """Un Ridge por horizonte: ŷ(t+h) = f_h(x_t, y_t), entrenado con pares (t, t+h) dentro del train.

    Debe usarse con ``WalkForwardConfig(scale_features=True)`` para que el Ridge reciba variables
    estandarizadas con la ventana de entrenamiento.
    """

    def __init__(self, alpha: float = 1.0, include_target_lag: bool = True, name: str = "DirectRidge") -> None:
        self.alpha = alpha
        self.include_target_lag = include_target_lag
        self.name = name
        self._models: dict[int, Ridge] = {}
        self._cols: list[str] = []

    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None:
        self._cols = list(features) + ([target] if self.include_target_lag and target not in features else [])
        self._models = {}
        x = train[self._cols]
        for h in range(1, 25):
            y_future = train[target].shift(-h)
            ok = x.notna().all(axis=1) & y_future.notna()
            if ok.sum() > len(self._cols) + 5:
                self._models[h] = Ridge(alpha=self.alpha).fit(x[ok].to_numpy(), y_future[ok].to_numpy())

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]  # noqa: ARG002
    ) -> pd.DataFrame:
        x_t = history[self._cols].iloc[[-1]].to_numpy()
        out = {h: float(self._models[h].predict(x_t)[0]) for h in horizons if h in self._models}
        return pd.DataFrame({"point": pd.Series(out, dtype=float)}).rename_axis("h")
