"""Esqueleto de la red recurrente Physics-Informed (PI-GRU / PI-LSTM) multi-horizonte y cuantílica.

Arquitectura (parsimoniosa, ~600 quincenas):
    ventana de L quincenas [features escaladas + log-precio estandarizado]
      → GRU/LSTM (1–2 capas, 16–64 unidades) → último estado oculto
      → cabeza lineal → cuantiles {0.10, 0.50, 0.75, 0.90, 0.95} para cada horizonte {1, 2, 4, 6, 12}

Pérdida (Sección 6.2 del documento maestro):
    L_total = L_data + λ_mono · L_mono + λ_scar · L_scar   (+ L_no-cross y L_pos estructurales)

* ``L_data``: Pinball Loss promedio sobre cuantiles y horizontes (con máscara para objetivos faltantes).
* ``L_mono``: con ``torch.autograd.grad`` sobre las entradas del último paso:
  ReLU(∂q50/∂V)² + ReLU(∂q50/∂A)² + ReLU(−∂q50/∂F)²  (V = embalse, A = aportes, F = combustibles).
* ``L_scar``: si el embalse en ``t`` está por debajo del umbral crítico (cuantil ``v_crit_quantile`` del
  embalse en el train), penaliza más el sub-pronóstico de la mediana: ReLU(y − q50)².
* No cruce de cuantiles y positividad se garantizan **por construcción**: los cuantiles se arman como
  base + suma acumulada de incrementos ``softplus`` (q10 ≤ q50 ≤ … ≤ q95) y se modelan en logaritmo
  (exp(·) > 0). Así ``L_no-cross = L_pos = 0`` siempre.

Con ``physics=False`` se obtiene la GRU/LSTM estándar (solo ``L_data``) para la ablación exigida.

Compatible con ``run_walk_forward`` (``fit`` / ``predict``). Usar ``scale_features=True`` en la
configuración del motor; el objetivo se estandariza internamente en log con estadísticas del train.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

try:  # torch es opcional en la Fase 1 (requirements: sección Fase 2)
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from src.evaluation.walk_forward import ANCHOR_HORIZONS

DEFAULT_QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.75, 0.90, 0.95)
MONO_NEGATIVE_DEFAULT = ("reservoir_useful_pct", "inflows_pct_mean", "inflows_to_demand")
MONO_POSITIVE_DEFAULT = ("gas_price_real", "coal_price_real")


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch no está instalado: descomenta 'torch' en requirements.txt e instálalo.")


@dataclass
class PIConfig:
    window: int = 24  # 1 año de quincenas como contexto
    hidden: int = 32
    layers: int = 1
    cell: str = "gru"  # "gru" | "lstm"
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 300
    patience: int = 25
    val_fraction: float = 0.15
    physics: bool = True
    lambda_mono: float = 1.0
    lambda_scar: float = 0.5
    v_crit_quantile: float = 0.15
    seed: int = 42
    num_threads: int = 2


if nn is not None:

    class QuantileRNN(nn.Module):
        """GRU/LSTM con cabeza cuantílica sin cruce (base + incrementos softplus acumulados)."""

        def __init__(self, n_inputs: int, n_horizons: int, n_quantiles: int, cfg: PIConfig) -> None:
            super().__init__()
            rnn_cls = nn.GRU if cfg.cell == "gru" else nn.LSTM
            self.rnn = rnn_cls(
                n_inputs, cfg.hidden, cfg.layers, batch_first=True,
                dropout=cfg.dropout if cfg.layers > 1 else 0.0,
            )
            self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, n_horizons * n_quantiles))
            self.n_h, self.n_q = n_horizons, n_quantiles

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, _ = self.rnn(x)
            z = self.head(out[:, -1]).view(-1, self.n_h, self.n_q)
            base = z[..., :1]
            if self.n_q == 1:
                return base
            inc = nn.functional.softplus(z[..., 1:])
            return torch.cat([base, base + torch.cumsum(inc, dim=-1)], dim=-1)


def pinball_loss_torch(pred: "torch.Tensor", y: "torch.Tensor", quantiles: "torch.Tensor") -> "torch.Tensor":
    """pred (B,H,Q), y (B,H) con NaN = faltante → pérdida cuantílica media enmascarada."""
    mask = torch.isfinite(y)
    y0 = torch.where(mask, y, torch.zeros_like(y)).unsqueeze(-1)
    diff = y0 - pred
    loss = torch.maximum(quantiles * diff, (quantiles - 1.0) * diff)
    loss = loss * mask.unsqueeze(-1)
    return loss.sum() / (mask.sum() * pred.shape[-1]).clamp(min=1)


def monotonicity_penalty(
    median: "torch.Tensor", x: "torch.Tensor", idx_negative: list[int], idx_positive: list[int]
) -> "torch.Tensor":
    """ReLU(∂ŷ/∂x_neg)² + ReLU(−∂ŷ/∂x_pos)² evaluado en el último paso de la ventana."""
    if not idx_negative and not idx_positive:
        return median.sum() * 0.0
    grads = torch.autograd.grad(median.sum(), x, create_graph=True)[0][:, -1, :]
    pen = median.new_zeros(())
    if idx_negative:
        pen = pen + torch.relu(grads[:, idx_negative]).pow(2).mean()
    if idx_positive:
        pen = pen + torch.relu(-grads[:, idx_positive]).pow(2).mean()
    return pen


class PhysicsInformedRNNModel:
    """Adaptador walk-forward de la PI-GRU/LSTM."""

    def __init__(
        self,
        config: PIConfig | None = None,
        horizons: Sequence[int] = ANCHOR_HORIZONS,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        mono_negative: Sequence[str] = MONO_NEGATIVE_DEFAULT,
        mono_positive: Sequence[str] = MONO_POSITIVE_DEFAULT,
        reservoir_col: str = "reservoir_useful_pct",
        name: str | None = None,
    ) -> None:
        _require_torch()
        self.cfg = config or PIConfig()
        self.horizons = tuple(horizons)
        self.quantiles = tuple(quantiles)
        if 0.5 not in self.quantiles:
            raise ValueError("Los cuantiles deben incluir 0.5 (mediana)")
        self.mono_negative, self.mono_positive = tuple(mono_negative), tuple(mono_positive)
        self.reservoir_col = reservoir_col
        prefix = "PI-" if self.cfg.physics else ""
        self.name = name or f"{prefix}{self.cfg.cell.upper()}"
        self.history_: list[dict[str, float]] = []

    # ---------------------------------------------------------------- datos
    def _inputs(self, frame: pd.DataFrame, target: str, features: list[str]) -> np.ndarray:
        y = (np.log(frame[target].astype(float).to_numpy()) - self._mu) / self._sd
        x = frame[features].astype(float).to_numpy()
        return np.column_stack([x, y]).astype(np.float32)

    def _windows(self, arr: np.ndarray, y_std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        L, n = self.cfg.window, len(arr)
        xs, ys, ends = [], [], []
        for t in range(L - 1, n):
            win = arr[t - L + 1 : t + 1]
            if not np.isfinite(win).all():
                continue
            target = np.array([y_std[t + h] if t + h < n else np.nan for h in self.horizons], dtype=np.float32)
            if not np.isfinite(target).any():
                continue
            xs.append(win)
            ys.append(target)
            ends.append(t)
        if not xs:
            raise ValueError("No hay ventanas completas para entrenar la red")
        return np.stack(xs), np.stack(ys), np.array(ends)

    # ---------------------------------------------------------------- interfaz
    def fit(self, train: pd.DataFrame, target: str, features: list[str]) -> None:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.set_num_threads(cfg.num_threads)

        logy = np.log(train[target].astype(float))
        self._mu, self._sd = float(logy.mean()), float(logy.std(ddof=0) or 1.0)
        self._features = list(features)
        arr = self._inputs(train, target, self._features)
        y_std = arr[:, -1]
        # Fila con objetivo enmascarado (estrés ciego): esa ventana tampoco puede usarse como entrada
        X, Y, _ = self._windows(arr, y_std)

        self._idx_neg = [i for i, f in enumerate(self._features) if f in self.mono_negative]
        self._idx_pos = [i for i, f in enumerate(self._features) if f in self.mono_positive]
        res_idx = self._features.index(self.reservoir_col) if self.reservoir_col in self._features else None
        self._res_idx = res_idx
        if res_idx is not None:
            res_vals = train[self.reservoir_col].astype(float).dropna().to_numpy()
            self._v_crit = float(np.quantile(res_vals, cfg.v_crit_quantile)) if len(res_vals) else -np.inf
        else:
            self._v_crit = -np.inf

        n_val = max(1, int(round(len(X) * cfg.val_fraction)))
        Xtr, Ytr, Xva, Yva = X[:-n_val], Y[:-n_val], X[-n_val:], Y[-n_val:]
        if len(Xtr) < cfg.batch_size:
            Xtr, Ytr = X, Y  # serie muy corta: se entrena con todo y se valida en las últimas ventanas

        self.net = QuantileRNN(X.shape[-1], len(self.horizons), len(self.quantiles), cfg)
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        q = torch.tensor(self.quantiles, dtype=torch.float32)
        q50 = self.quantiles.index(0.5)
        Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
        Xva_t, Yva_t = torch.from_numpy(Xva), torch.from_numpy(Yva)
        gen = torch.Generator().manual_seed(cfg.seed)

        best, best_state, bad = np.inf, None, 0
        self.history_ = []
        for epoch in range(cfg.max_epochs):
            self.net.train()
            perm = torch.randperm(len(Xtr_t), generator=gen)
            tot = {"data": 0.0, "mono": 0.0, "scar": 0.0}
            for i in range(0, len(perm), cfg.batch_size):
                idx = perm[i : i + cfg.batch_size]
                xb = Xtr_t[idx].clone().requires_grad_(cfg.physics)
                yb = Ytr_t[idx]
                pred = self.net(xb)
                l_data = pinball_loss_torch(pred, yb, q)
                loss = l_data
                if cfg.physics:
                    l_mono = monotonicity_penalty(pred[..., q50], xb, self._idx_neg, self._idx_pos)
                    l_scar = self._scarcity_penalty(pred[..., q50], xb, yb)
                    loss = loss + cfg.lambda_mono * l_mono + cfg.lambda_scar * l_scar
                    tot["mono"] += float(l_mono.detach())
                    tot["scar"] += float(l_scar.detach())
                tot["data"] += float(l_data.detach())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()

            self.net.eval()
            with torch.no_grad():
                val = float(pinball_loss_torch(self.net(Xva_t), Yva_t, q))
            self.history_.append({"epoch": epoch, "val_pinball": val, **tot})
            if val < best - 1e-6:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()

    def _scarcity_penalty(self, median: "torch.Tensor", xb: "torch.Tensor", yb: "torch.Tensor") -> "torch.Tensor":
        if self._res_idx is None or not np.isfinite(self._v_crit):
            return median.sum() * 0.0
        crit = (xb[:, -1, self._res_idx] < self._v_crit).float().unsqueeze(-1)  # (B,1)
        mask = torch.isfinite(yb)
        under = torch.relu(torch.where(mask, yb, median.detach()) - median).pow(2) * mask
        denom = (crit * mask).sum().clamp(min=1)
        return (under * crit).sum() / denom

    def predict(
        self, history: pd.DataFrame, target: str, features: list[str], horizons: Sequence[int]
    ) -> pd.DataFrame:
        arr = self._inputs(history, target, self._features)
        win = pd.DataFrame(arr[-self.cfg.window :]).ffill().bfill().to_numpy(dtype=np.float32)
        with torch.no_grad():
            pred = self.net(torch.from_numpy(np.ascontiguousarray(win[None]).copy()))[0].numpy()  # (H, Q)
        out = np.exp(pred * self._sd + self._mu)
        rows = {}
        for i, h in enumerate(self.horizons):
            if h not in horizons:
                continue
            row = {f"q{tau:.2f}": float(out[i, j]) for j, tau in enumerate(self.quantiles)}
            row["point"] = row["q0.50"]
            rows[h] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("h")
