"""Adaptador zero-shot de Chronos-2 (``amazon/chronos-2``) para el motor walk-forward.

Dos configuraciones de la propuesta (Sección 6.4):

* ``use_covariates=False`` → **Chronos-2 univariado**: solo la historia del precio.
* ``use_covariates=True``  → **Chronos-2 con covariables**: variables físicas como covariables
  *pasadas* (``past_covariates``) y calendario (sen/cos de la quincena) como covariable *futura
  conocida* (``future_covariates``).

No hay entrenamiento (``fit`` no hace nada): por eso la prueba de estrés ciega es idéntica a la
normal para este modelo. Nota de rigor: Chronos-2 pudo ver series públicas globales en su
pre-entrenamiento; se reporta como referente moderno complementario, no como benchmark causal estricto.

Requiere ``pip install chronos-forecasting>=2.0`` y acceso a huggingface.co la primera vez
(los pesos quedan en caché local). Se usa la API de diccionarios de ``predict_quantiles`` para no
depender de fechas regulares (las quincenas 1–15 / 16–fin no tienen frecuencia pandas estándar).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.75, 0.90, 0.95)
CALENDAR_COLS = ("sin_season", "cos_season")


def _load_pipeline(model_id: str, device: str):
    try:
        from chronos import Chronos2Pipeline
    except ImportError as err:  # pragma: no cover
        raise ImportError("Instala 'chronos-forecasting>=2.0' para usar Chronos-2") from err
    return Chronos2Pipeline.from_pretrained(model_id, device_map=device)


class Chronos2Model:
    def __init__(
        self,
        use_covariates: bool = False,
        model_id: str = "amazon/chronos-2",
        device: str = "cpu",
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        log_target: bool = True,
        pipeline=None,
        name: str | None = None,
    ) -> None:
        self.use_covariates = use_covariates
        self.model_id, self.device = model_id, device
        self.quantiles = list(quantiles)
        self.log_target = log_target
        self._pipeline = pipeline  # se puede inyectar (tests) para no descargar pesos
        self.name = name or ("Chronos2-Covariables" if use_covariates else "Chronos2-Univariado")

    @property
    def pipeline(self):
        if self._pipeline is None:
            self._pipeline = _load_pipeline(self.model_id, self.device)
        return self._pipeline

    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None:  # noqa: ARG002
        return None  # zero-shot

    @staticmethod
    def _calendar(quincena_num: np.ndarray) -> dict[str, np.ndarray]:
        phase = 2.0 * np.pi * (quincena_num - 1) / 24.0
        return {"sin_season": np.sin(phase), "cos_season": np.cos(phase)}

    def build_input(self, history: pd.DataFrame, target: str, features: list[str], steps: int) -> dict:
        y = history[target].astype(float).to_numpy()
        if self.log_target:
            y = np.log(y)
        item: dict = {"target": y}
        if self.use_covariates:
            past = {
                f: history[f].astype(float).ffill().bfill().to_numpy()
                for f in features if f not in CALENDAR_COLS
            }
            q_hist = history["quincena_num"].astype(int).to_numpy()
            past.update(self._calendar(q_hist))
            q_fut = ((q_hist[-1] - 1 + np.arange(1, steps + 1)) % 24) + 1
            item["past_covariates"] = past
            item["future_covariates"] = self._calendar(q_fut)
        return item

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]
    ) -> pd.DataFrame:
        steps = int(max(horizons))
        item = self.build_input(history, target, features, steps)
        quantiles, _ = self.pipeline.predict_quantiles(
            [item], prediction_length=steps, quantile_levels=self.quantiles
        )
        q = np.asarray(quantiles[0])[0]  # (steps, n_quantiles) del único objetivo
        if self.log_target:
            q = np.exp(q)
        rows = {}
        for h in horizons:
            row = {f"q{tau:.2f}": float(q[h - 1, j]) for j, tau in enumerate(self.quantiles)}
            row["point"] = row["q0.50"]
            rows[h] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("h")
