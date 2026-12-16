"""Métricas puntuales, probabilísticas y prueba de Diebold–Mariano (Objetivo Específico 3).

Todas las funciones reciben arreglos 1-D alineados (``y_true[i]`` frente a ``y_pred[i]``) e
ignoran pares con NaN, para que el motor walk-forward pueda pasar horizontes incompletos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

ArrayLike = np.ndarray | list[float]


def _clean(*arrays: ArrayLike) -> list[np.ndarray]:
    arrs = [np.asarray(a, dtype=float).ravel() for a in arrays]
    n = {len(a) for a in arrs}
    if len(n) != 1:
        raise ValueError(f"Arreglos de distinta longitud: {[len(a) for a in arrs]}")
    mask = np.ones(len(arrs[0]), dtype=bool)
    for a in arrs:
        mask &= np.isfinite(a)
    return [a[mask] for a in arrs]


# ---------------------------------------------------------------------------
# Precisión puntual
# ---------------------------------------------------------------------------
def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    y, p = _clean(y_true, y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else np.nan


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    y, p = _clean(y_true, y_pred)
    return float(np.mean(np.abs(y - p))) if len(y) else np.nan


def mape(y_true: ArrayLike, y_pred: ArrayLike, eps: float = 1e-8) -> float:
    """MAPE en %. Excluye observaciones con |y| < eps (el precio de bolsa nunca es 0)."""
    y, p = _clean(y_true, y_pred)
    ok = np.abs(y) >= eps
    return float(100.0 * np.mean(np.abs((y[ok] - p[ok]) / y[ok]))) if ok.any() else np.nan


def smape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """sMAPE en % (0–200), útil si se analizan variaciones cercanas a cero."""
    y, p = _clean(y_true, y_pred)
    denom = np.abs(y) + np.abs(p)
    ok = denom > 0
    return float(100.0 * np.mean(2.0 * np.abs(p[ok] - y[ok]) / denom[ok])) if ok.any() else np.nan


def point_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    y, p = _clean(y_true, y_pred)
    return {
        "n": int(len(y)),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "mape": mape(y, p),
        "smape": smape(y, p),
    }


# ---------------------------------------------------------------------------
# Evaluación probabilística (puente hacia las salidas cuantílicas de la PI-GRU)
# ---------------------------------------------------------------------------
def pinball_loss(y_true: ArrayLike, q_pred: ArrayLike, tau: float) -> float:
    """Pérdida cuantílica media para el cuantil ``tau`` ∈ (0, 1)."""
    if not 0.0 < tau < 1.0:
        raise ValueError("tau debe estar en (0, 1)")
    y, q = _clean(y_true, q_pred)
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff))) if len(y) else np.nan


def mean_pinball_loss(y_true: ArrayLike, quantile_preds: dict[float, ArrayLike]) -> float:
    """Promedio de la Pinball Loss sobre un diccionario {tau: predicciones}."""
    losses = [pinball_loss(y_true, q, tau) for tau, q in sorted(quantile_preds.items())]
    return float(np.nanmean(losses)) if losses else np.nan


def interval_coverage(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Fracción de observaciones dentro de [lower, upper] (p. ej., P10–P90 → ideal 0.80)."""
    y, lo, hi = _clean(y_true, lower, upper)
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else np.nan


def winkler_score(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> float:
    """Winkler Score del intervalo central (1 − alpha): ancho + penalización 2/alpha por fallo."""
    y, lo, hi = _clean(y_true, lower, upper)
    width = hi - lo
    penalty = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0) + np.where(
        y > hi, (2.0 / alpha) * (y - hi), 0.0
    )
    return float(np.mean(width + penalty)) if len(y) else np.nan


# ---------------------------------------------------------------------------
# Diebold–Mariano con corrección de Harvey, Leybourne y Newbold (1997)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DMResult:
    statistic: float
    p_value: float
    mean_loss_diff: float
    n: int
    h: int
    loss: str

    @property
    def better(self) -> str:
        """'model_1' si el modelo 1 tiene menor pérdida (d̄ < 0), 'model_2' en caso contrario."""
        return "model_1" if self.mean_loss_diff < 0 else "model_2"


def _loss(e: np.ndarray, loss: str) -> np.ndarray:
    if loss == "mse":
        return e**2
    if loss == "mae":
        return np.abs(e)
    raise ValueError("loss debe ser 'mse' o 'mae'")


def diebold_mariano(
    errors_1: ArrayLike,
    errors_2: ArrayLike,
    h: int = 1,
    loss: str = "mse",
    harvey_correction: bool = True,
) -> DMResult:
    """Prueba DM bilateral de igual precisión predictiva entre dos modelos al horizonte ``h``.

    ``d_t = g(e1_t) - g(e2_t)``. La varianza de ``d̄`` se estima con autocovarianzas hasta el
    rezago ``h-1`` (los errores a ``h`` pasos son MA(h-1) bajo pronóstico óptimo). Con
    ``harvey_correction`` se aplica el ajuste HLN y la distribución t de Student con n-1 g.l.,
    recomendado para muestras pequeñas como las ventanas El Niño.
    Un estadístico negativo indica que el modelo 1 es más preciso.
    """
    if h < 1:
        raise ValueError("h debe ser >= 1")
    e1, e2 = _clean(errors_1, errors_2)
    d = _loss(e1, loss) - _loss(e2, loss)
    n = len(d)
    if n < 3:
        return DMResult(np.nan, np.nan, float(np.mean(d)) if n else np.nan, n, h, loss)

    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for k in range(1, min(h, n)):
        var += 2.0 * float(np.dot(dc[k:], dc[:-k]) / n)
    if var <= 0:  # Autocovarianzas que vuelven negativa la suma: se recae en gamma0
        var = gamma0
    if var == 0:
        return DMResult(np.nan, np.nan, d_bar, n, h, loss)

    dm = d_bar / np.sqrt(var / n)
    if harvey_correction:
        factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        dm *= factor
        p = 2.0 * stats.t.sf(abs(dm), df=n - 1)
    else:
        p = 2.0 * stats.norm.sf(abs(dm))
    return DMResult(float(dm), float(p), d_bar, n, h, loss)
