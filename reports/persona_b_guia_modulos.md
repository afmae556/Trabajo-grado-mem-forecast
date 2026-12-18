# Persona B — Guía rápida de módulos (rama `feat/persona-b-ext-modelos`)

| Prioridad | Módulo | Qué hace | Comando |
|---|---|---|---|
| 1 | `src/ingestion/ext_downloader.py` | NOAA (ONI), DANE (ISE, IPP) y FRED (Henry Hub, carbón, TRM) con rezagos de publicación causales → `data/interim/ext_quincenal.parquet` | `python -m src.ingestion.ext_downloader` (`--refresh` / `--offline`) |
| Día 11 | `src/ingestion/merge_master_dataset.py` | Une XM + externas, deflacta por IPP (base dic-2025), crea variables derivadas causales y el maestro mensual conciliado | `python -m src.ingestion.merge_master_dataset` |
| 2 | `src/evaluation/walk_forward.py`, `metrics.py` | Ventana expansiva, escalado por ventana, prueba de estrés ciega, RMSE/MAE/MAPE/sMAPE, Pinball, cobertura P10–P90, Winkler, Diebold–Mariano (HLN) | usado por los demás módulos |
| 3 | `src/features/horizon_selection.py` | ADF/KPSS, ACF/PACF, CCF, información mutua, VIF, heatmaps y prueba del contrato No Regulado por horizonte (15d, 1m, 2m, 3m, 6m) | `python -m src.features.horizon_selection [--transform diff]` |
| 4 | `src/models/` + `src/evaluation/run_benchmarks.py` | Estacional Ingenuo, Persistencia, SARIMA, SARIMAX causal, Ridge directo; opcional GRU/PI-GRU y Chronos-2 | `python -m src.evaluation.run_benchmarks [--with-nn] [--with-chronos]` y `python -m src.evaluation.plot_results` |

## Convenciones que comparten todos los módulos

- **Objetivo:** `spot_price_mean_real` (precio de bolsa deflactado), horizontes en quincenas `h ∈ {1, 2, 4, 6, 12}`.
- **Origen del walk-forward:** primer pronóstico tras 192 quincenas de entrenamiento (8 años). Con la ventana maestra desde 2006-12, el primer origen es 2014-11-Q2, así que la prueba cubre El Niño 2015-16 y 2023-24.
- **Selección de variables y del orden SARIMA:** solo con datos hasta el primer origen (`train_end = 2014-11-Q2`).
- **Prueba de estrés ciega:** las filas de El Niño 2015-16 y 2023-24 se enmascaran al **entrenar** y se usan al **pronosticar**. Los modelos que no entrenan (ingenuos, Chronos-2) dan por construcción el mismo resultado que en modo normal.
- **SARIMAX causal:** un modelo directo por horizonte con regresores `x_{t-h}`. Para pronosticar `t+h` solo usa `x_{t+1-h} … x_t`, ya observados.
- **PI-GRU:** pérdida = Pinball + λ_mono·monotonicidad (∂q50/∂embalse ≤ 0, ∂q50/∂aportes ≤ 0, ∂q50/∂combustibles ≥ 0, vía `autograd`) + λ_scar·sub-pronóstico en embalse crítico (bajo el percentil 15 del train). No cruce de cuantiles y positividad se garantizan por construcción. Con `physics=False` se obtiene la GRU estándar para la ablación.

## Dependencias de la Fase 2 (opcionales)

`torch` y `chronos-forecasting` siguen comentadas en `requirements.txt`. Sin ellas los tests de la red se omiten: `pytest` da 45 passed y 1 skipped. Con ellas instaladas son 50 passed. Para activarlas:

```powershell
.venv\Scripts\pip.exe install torch "chronos-forecasting>=2.0"
```

Chronos-2 descarga sus pesos desde huggingface.co la primera vez que se usa.
