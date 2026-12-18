"""Corre la familia de benchmarks en walk-forward (normal y prueba de estrés ciega) y guarda tablas.

Modelos: Estacional Ingenuo, Persistencia, SARIMA, SARIMAX (causal, regresores rezagados) y
Ridge directo; opcionalmente GRU / PI-GRU (``--with-nn``) y Chronos-2 (``--with-chronos``).
Los modelos que no se entrenan (ingenuos, Chronos-2) dan resultados idénticos en modo ciego. Salidas en ``--out``:

* ``forecasts_<modo>.parquet``: pronósticos largos (con cuantiles cuando el modelo los da).
* ``metrics_<modo>.csv``: RMSE/MAE/MAPE/sMAPE (+ Pinball, cobertura P10–P90, Winkler) por modelo y horizonte.
* ``metrics_regime_<modo>.csv``: lo mismo separado en Global / El Niño / Normal.
* ``dm_vs_seasonal_naive_<modo>.csv``: Diebold–Mariano de cada modelo contra el Estacional Ingenuo
  (todos los periodos y solo El Niño).
* ``sarima_order.json``: orden elegido con la primera ventana de entrenamiento.

Uso::

    python -m src.evaluation.run_benchmarks --data data/processed/master_quincenal.parquet \
        --out reports/benchmarks --refit-every 6
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.walk_forward import (
    STRESS_WINDOWS_DEFAULT,
    WalkForwardConfig,
    dm_table,
    run_walk_forward,
    summarize,
    summarize_by_regime,
)
from src.models.baselines import NaiveLastModel, SeasonalNaiveModel
from src.models.direct_linear import DirectLinearModel
from src.models.sarima import SarimaxModel, select_order

DEFAULT_FEATURES = [
    "reservoir_useful_pct", "inflows_pct_mean", "oni", "thermal_gen_gwh", "gas_price_real",
]


def build_models(order, seasonal_order, with_nn: bool = False, with_chronos: bool = False) -> list:
    models = [
        SeasonalNaiveModel(),
        NaiveLastModel(),
        SarimaxModel(order=order, seasonal_order=seasonal_order, name="SARIMA"),
        SarimaxModel(use_exog=True, order=order, seasonal_order=seasonal_order, name="SARIMAX"),
        DirectLinearModel(name="RidgeDirecto"),
    ]
    if with_nn:  # requiere torch (Fase 2)
        from src.models.pi_rnn import PIConfig, PhysicsInformedRNNModel

        models += [PhysicsInformedRNNModel(PIConfig(physics=False)), PhysicsInformedRNNModel(PIConfig())]
    if with_chronos:  # requiere chronos-forecasting y acceso a huggingface.co
        from src.models.chronos_adapter import Chronos2Model

        models += [Chronos2Model(use_covariates=False), Chronos2Model(use_covariates=True)]
    return models


def run(
    df: pd.DataFrame,
    out_dir: Path,
    target: str = "spot_price_mean_real",
    features: list[str] | None = None,
    initial_train: int = 192,
    refit_every: int = 6,
    step: int = 1,
    modes: tuple[str, ...] = ("normal", "ciego"),
    with_nn: bool = False,
    with_chronos: bool = False,
) -> dict[str, pd.DataFrame]:
    warnings.simplefilter("ignore")
    data = df.sort_values("period_id").reset_index(drop=True)
    feats = [f for f in (features or DEFAULT_FEATURES) if f in data.columns]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Orden SARIMA: SOLO con la primera ventana de entrenamiento
    y0 = np.log(data[target].iloc[:initial_train].astype(float))
    order, sorder, table = select_order(y0.reset_index(drop=True))
    (out_dir / "sarima_order.json").write_text(
        json.dumps({"order": order, "seasonal_order": sorder, "train_hasta": data["period_id"].iloc[initial_train - 1],
                    "top5_aic": table.head(5).astype(str).to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )
    print(f"Orden SARIMA {order}x{sorder} (train hasta {data['period_id'].iloc[initial_train - 1]})")

    outputs: dict[str, pd.DataFrame] = {}
    for mode in modes:
        cfg = WalkForwardConfig(
            target=target, features=feats, initial_train=initial_train, refit_every=refit_every, step=step,
            blind_windows=STRESS_WINDOWS_DEFAULT if mode == "ciego" else None,
        )
        t0 = time.time()
        res = run_walk_forward(data, build_models(order, sorder, with_nn, with_chronos), cfg)
        print(f"[{mode}] {len(res)} pronósticos en {time.time() - t0:.0f}s")
        res.to_parquet(out_dir / f"forecasts_{mode}.parquet", index=False)
        metrics = summarize(res)
        metrics.to_csv(out_dir / f"metrics_{mode}.csv", index=False)
        summarize_by_regime(res).to_csv(out_dir / f"metrics_regime_{mode}.csv", index=False)
        dms = []
        for model in res["model"].unique():
            if model == "SeasonalNaive":
                continue
            for subset in (None, "El Niño"):
                dm = dm_table(res, model, "SeasonalNaive", episode_filter=subset)
                dm.insert(0, "periodos", "Todos" if subset is None else "El Niño")
                dms.append(dm)
        pd.concat(dms, ignore_index=True).to_csv(out_dir / f"dm_vs_seasonal_naive_{mode}.csv", index=False)
        outputs[mode] = metrics
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmarks walk-forward (normal + estrés ciego)")
    parser.add_argument("--data", default="data/processed/master_quincenal.parquet")
    parser.add_argument("--target", default="spot_price_mean_real")
    parser.add_argument("--features", nargs="*", default=None)
    parser.add_argument("--out", default="reports/benchmarks")
    parser.add_argument("--initial-train", type=int, default=192)
    parser.add_argument("--refit-every", type=int, default=6)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--only-normal", action="store_true")
    parser.add_argument("--with-nn", action="store_true", help="Incluir GRU y PI-GRU (requiere torch)")
    parser.add_argument("--with-chronos", action="store_true", help="Incluir Chronos-2 (requiere chronos-forecasting)")
    args = parser.parse_args()
    outs = run(
        pd.read_parquet(args.data), Path(args.out), args.target, args.features, args.initial_train,
        args.refit_every, args.step, modes=("normal",) if args.only_normal else ("normal", "ciego"),
        with_nn=args.with_nn, with_chronos=args.with_chronos,
    )
    for mode, m in outs.items():
        print(f"\n== {mode} ==")
        print(m[["model", "horizonte", "n", "rmse", "mae", "mape"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
