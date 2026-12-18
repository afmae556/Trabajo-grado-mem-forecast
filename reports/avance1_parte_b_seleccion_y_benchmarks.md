# Avance 1 — Parte B: Fuentes externas, dataset maestro, selección por horizonte y benchmarks

**Responsable:** Santiago Galvis Correa (Persona B) · **Rama:** `feat/persona-b-ext-modelos`
**Datos:** `data/processed/master_quincenal.parquet`, 458 quincenas (2006-12-Q1 a 2025-12-Q2), precios en COP/kWh constantes de diciembre de 2025.

> Todo lo de este informe se reproduce con 4 comandos (Sección 6). Las cifras salen de las tablas en `reports/`; ningún número está escrito a mano.

---

## 1. Fuentes externas (ver `reports/ext_audit_report.md`)

- **ONI** (NOAA CPC), **ISE** desestacionalizado e **IPP** de Oferta Interna (DANE), **Henry Hub** y **carbón térmico australiano** (FRED / IMF–World Bank) convertidos a COP con la **TRM** mensual.
- **Rezagos de publicación causales.** El ONI y el ISE entran con 2 meses de rezago en la segunda quincena y 3 en la primera, porque en esos primeros días el dato de hace 2 meses todavía no se ha publicado. Los combustibles entran con el promedio del mes anterior.
- **Prueba de coherencia física:** la correlación de Spearman entre el ONI causal y los aportes hídricos es **−0,59**, y con la generación térmica **+0,51**.

## 2. Dataset maestro (Día 11, `src/ingestion/merge_master_dataset.py`)

- Unión estricta XM ⋈ externas: **458 quincenas sin nulos**. Arranca en 2006-12 porque ahí empieza el Precio de Escasez en XM.
- **Deflación por IPP:** `ipp_factor = IPP(dic-2025) / IPP(t)`. Genera `*_real` para bolsa (media, P90 y máximo), escasez, contratos No Regulado y Regulado, gas y carbón.
- **Variables derivadas causales:**
  - `reservoir_deficit`: embalse menos la mediana de la misma quincena en años anteriores.
  - `inflows_to_demand`: índice de aportes dividido por el índice de demanda relativo a su media móvil previa.
  - `spread_spot_unreg_lag1`: diferencial bolsa − No Regulado de la quincena anterior.
  - `ratio_spot_scarcity`: bolsa / escasez.
- **Conciliación mensual** (`master_mensual.parquet`, 229 meses): el precio mensual reconstruido coincide con el promedio diario de XM con **max|Δ| = 2,3·10⁻¹³ COP/kWh**.

## 3. Selección de variables por horizonte (`reports/horizon_selection*/`)

Solo se usan datos hasta **2014-11-Q2**, el primer origen del walk-forward, así que la selección nunca ve el periodo de prueba.

**Correlación de Spearman entre x(t) y el precio real en t+h (niveles):**

| Variable | 15d | 1m | 2m | 3m | 6m |
|---|---:|---:|---:|---:|---:|
| Precio real (inercia) | 0,89 | 0,78 | 0,67 | 0,62 | 0,51 |
| Generación térmica | 0,75 | 0,69 | 0,61 | 0,53 | 0,38 |
| Aportes hídricos | −0,67 | −0,57 | −0,47 | −0,44 | −0,31 |
| Déficit de embalse | −0,57 | −0,52 | −0,47 | −0,41 | −0,20 |
| ONI (causal) | 0,57 | 0,56 | 0,55 | 0,51 | 0,31 |
| Contrato No Regulado real | 0,68 | 0,64 | 0,58 | 0,55 | 0,51 |

**Lectura:**

1. **La cadena física aparece con el signo correcto y se debilita con el horizonte.** Menos agua significa precio más alto; más El Niño y más térmica también. El ONI conserva casi toda su señal hasta 3 meses (0,57 → 0,51), mientras la inercia del precio cae más rápido (0,89 → 0,62). Es la base del argumento de que a mayor horizonte pesan más los fundamentales climáticos.
2. **El contrato No Regulado está correlacionado, pero no aporta información nueva.** En el walk-forward con Ridge directo, añadirlo a las variables físicas **no mejora** el pronóstico en ningún horizonte. Diebold–Mariano: p = 0,24 a 0,64, y el RMSE sube un poco. Su correlación es redundante con la inercia del precio y la térmica; los VIF son altos.
3. **Precaución con las series con tendencia.** ISE, demanda y precios de contratos tienen raíz unitaria (ADF/KPSS), y en niveles la información mutua los pone arriba por tendencia compartida. En la versión en **cambios** (`--transform diff`) quedan arriba aportes, déficit de embalse, diferencial bolsa − No Regulado y el ratio bolsa/escasez. Proponemos usar ambas vistas y decidir con el director.

Figuras: `reports/horizon_selection/figures/` (heatmaps de información mutua y CCF, ACF/PACF del precio).

## 4. Benchmarks en walk-forward (`reports/benchmarks/`)

**Protocolo:**
- Ventana expansiva, 266 orígenes de 2014-11-Q2 a 2025-12. El escalado se ajusta en cada ventana.
- SARIMA con orden (1,1,2), elegido solo con la primera ventana, en logaritmos.
- SARIMAX causal: un modelo por horizonte con regresores rezagados `x_{t−h}`. Regresores: embalse, aportes, ONI, térmica y gas real.
- Evaluación **global** y **solo El Niño** (56 quincenas objetivo de 2015-16 y 2023-24).

### 4.1 RMSE global (COP/kWh constantes)

| Modelo | 15d | 1m | 2m | 3m | 6m |
|---|---:|---:|---:|---:|---:|
| Estacional ingenuo | 431 | 431 | 433 | 435 | 437 |
| Persistencia | 185 | 255 | 323 | 357 | 425 |
| SARIMA | **175** | 237 | 289 | 315 | 363 |
| SARIMAX | 175 | 237 | 284 | 303 | 373 |
| Ridge directo | 176 | **233** | **278** | **297** | 361 |
| GRU (prototipo) | 250 | 277 | 297 | 309 | **338** |
| PI-GRU (prototipo) | 266 | 299 | 305 | 304 | 402 |

### 4.2 RMSE solo El Niño (prueba de estrés)

| Modelo | 15d | 1m | 2m | 3m | 6m |
|---|---:|---:|---:|---:|---:|
| Estacional ingenuo | 584 | 584 | 584 | 584 | 593 |
| Persistencia | 331 | 449 | 550 | 580 | 659 |
| SARIMA | 307 | 414 | 493 | 517 | 586 |
| SARIMAX | **304** | 408 | **471** | **481** | 560 |
| Ridge directo | 313 | **408** | 481 | 503 | 588 |
| GRU (prototipo) | 465 | 498 | 511 | 508 | 556 |
| PI-GRU (prototipo) | 459 | 510 | 505 | 482 | **547** |

### 4.3 Prueba ciega (El Niño enmascarado al entrenar), RMSE solo El Niño

| Modelo | 15d | 1m | 2m | 3m | 6m |
|---|---:|---:|---:|---:|---:|
| SARIMA | 306 | 411 | 489 | 514 | 583 |
| SARIMAX | **303** | **406** | **472** | **486** | 567 |
| Ridge directo | 314 | 409 | 477 | 500 | 578 |
| GRU (prototipo) | 525 | 557 | 551 | 512 | 543 |
| PI-GRU (prototipo) | 470 | 503 | 512 | 505 | **530** |

Los modelos ingenuos no se entrenan, por eso su resultado ciego es idéntico al normal.

### 4.4 Hallazgos

1. **Todos los modelos con información superan con claridad al Estacional Ingenuo.** El precio no repite su nivel de hace un año. Diebold–Mariano: p < 0,01 a 15 días y 1 mes, tanto global como en El Niño (`dm_vs_seasonal_naive_*.csv`).
2. **Las variables físicas aportan sobre todo en escasez y a horizontes largos.** SARIMAX supera a SARIMA en El Niño a 3 meses (DM p = 0,047) y a 6 meses (p = 0,001) en el escenario normal. Globalmente no hay diferencia significativa (`dm_pares_clave_normal.csv`).
3. **Primera evidencia a favor de la regularización física, en la prueba ciega.** Cuando la red no ve El Niño al entrenar, la **PI-GRU supera a la GRU estándar** de forma significativa: 15 días (p < 0,001), 1 mes (p = 0,03) y, solo en El Niño, 15 días, 1 mes y 6 meses (p < 0,05). Con El Niño en el entrenamiento la diferencia deja de ser significativa, salvo a 3 meses en El Niño (p = 0,01, a favor de la PI-GRU). Esto sugiere que la física ayuda a **generalizar** a regímenes de escasez no vistos, que es justo la hipótesis del proyecto.
4. **Las redes aún no superan a SARIMAX a corto plazo.** Son prototipos sin ajustar (una semilla, sin búsqueda de hiperparámetros, ventana de 24 quincenas). Solo empatan o ganan a 6 meses.
5. **Los intervalos están subcalibrados.** La cobertura nominal P10–P90 es 80%. SARIMA y SARIMAX logran 61–74%; las redes, 33–62%. Hace falta calibración (*conformal prediction*), ya prevista en la propuesta.

Figuras: `reports/benchmarks/figures/fig_b1_pronostico_1m_sarimax_normal.png` (pronóstico a 1 mes con banda P10–P90 sobre El Niño) y `fig_b2_rmse_por_horizonte_*.png`.

## 5. Limitaciones y preguntas para el director

1. **Proxy de combustibles:** se usan Henry Hub y carbón australiano. ¿Se acepta, o se busca una serie nacional del Gestor del Mercado de Gas / UPME desde 2015?
2. **Variables con tendencia** (ISE, demanda, contratos): ¿selección en niveles, en cambios, o ambas como robustez?
3. **Redes:** antes de concluir sobre la PI-GRU faltan búsqueda de hiperparámetros, varias semillas (media ± desviación), ajuste de λ_mono y λ_scar y calibración conformal. Los resultados de la Sección 4.4 (puntos 3 y 4) son **preliminares**.
4. **Chronos-2:** el adaptador está listo y probado con un modelo simulado. Falta la corrida con los pesos reales (`--with-chronos`), que requiere descargarlos desde huggingface.co.

## 6. Reproducción

```powershell
.venv\Scripts\python.exe -m src.ingestion.ext_downloader            # externas (usa caché en data/raw)
.venv\Scripts\python.exe -m src.ingestion.merge_master_dataset      # maestro quincenal + mensual
.venv\Scripts\python.exe -m src.features.horizon_selection          # + --transform diff --out reports/horizon_selection_diff
.venv\Scripts\python.exe -m src.evaluation.run_benchmarks --with-nn # ~20 min en CPU; luego: python -m src.evaluation.plot_results --mode normal
.venv\Scripts\python.exe -m pytest -v
```
