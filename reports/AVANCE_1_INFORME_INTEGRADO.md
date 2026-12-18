# Primer Avance del Proyecto de Grado — Informe Técnico Integrado

**Título del Proyecto:** *Modelo de Aprendizaje Profundo Physics-Informed para el Pronóstico Mensual (Multitemporal) del Precio de la Electricidad en el Mercado de Energía Mayorista Colombiano (MEM)*  
**Programa:** Ingeniería en Energía y Sostenibilidad — Universidad Autónoma de Bucaramanga (UNAB)  
**Autores:** Andrés Felipe Maestre Badillo (`U00071243`, Persona A) y Santiago Galvis Correa (Persona B)  
**Director:** Cesar Giovanni Acevedo Arenas  
**Fecha de entrega:** Diciembre de 2026  
**Documento base oficial:** [Degree_Project_Proposal.pdf](../Degree_Project_Proposal.pdf) | **Especificación maestra:** [CONTEXTO_MAESTRO_PROYECTO_GRADO.md](../CONTEXTO_MAESTRO_PROYECTO_GRADO.md)

---

## Resumen Ejecutivo

Este primer avance entrega la infraestructura computacional completa, el *dataset* maestro real y reproducible del MEM colombiano, el análisis físico-estadístico del sistema en términos nominales y constantes (deflactados por IPP a diciembre de 2025), el estudio de relevancia de variables por horizonte temporal y los primeros resultados cuantitativos bajo esquema *walk-forward* de ventana expansiva.

### Decisiones clave de diseño implementadas (alineadas al 100% con la propuesta)
1. **Resolución quincenal calendario conciliada con mensual:** Para resolver la limitación de tamaño muestral del pronóstico mensual (~229–300 meses) y capturar decisiones de cobertura a 15 días, el modelado base opera sobre quincenas calendario (`Q1`: días 1–15, `Q2`: días 16–fin de mes, 24 quincenas/año) cubriendo horizontes de **15 días ($h=1$), 1 mes ($h=2$), 2 meses ($h=4$), 3 meses ($h=6$) y 6 meses ($h=12$)**. La reconstrucción mensual ponderada por días concilia con el promedio diario oficial de XM con un error máximo de **`2.3e-13 COP/kWh`**.
2. **Enfoque en Mercado No Regulado y deflación por IPP:** Todas las variables monetarias se deflactan con el IPP de Oferta Interna del DANE a pesos constantes de **diciembre de 2025**. Se valida empíricamente que los contratos bilaterales del **Mercado No Regulado** responden más rápido a la dinámica spot que los regulados (`r = 0.5828` vs. `0.3542` en primeras diferencias).
3. **Estricta disciplina causal (*zero data leakage*):** El ISE del DANE e Índice ONI de la NOAA entran respetando sus rezagos reales de publicación (`M-2` en Q2 y `M-3` en Q1); los combustibles entran con el mes `M-1`; toda estandarización, selección de variables y cálculo de umbrales de salto se ejecuta exclusivamente dentro de cada ventana histórica de entrenamiento.

### Hallazgos principales del Avance 1
- **Dataset maestro sin nulos (`2006-12-Q1` a `2025-12-Q2`):** `458` quincenas (`229` meses) completas con `0` valores faltantes, cubriendo los tres episodios de escasez (El Niño **2009–10**, **2015–16** y **2023–24**).
- **Impacto crítico de la deflación por IPP:** En pesos nominales El Niño 2023–24 aparentaba ser más severo (`598.55` vs. `443.43 COP/kWh` en 2015–16); sin embargo, en **pesos constantes de dic-2025**, **El Niño 2015–16 alcanzó una media real de `740.96` y un máximo quincenal de `2,458.67 COP/kWh`**, superando al promedio de 2023–24 (`613.43 COP/kWh`), aunque la sequía tardía de sep–nov 2024 promedió `1,148.69 COP dic-2025/kWh`.
- **Evidencia empírica para el módulo de saltos TVTP-MRS:** El conteo quincenal de días en régimen de salto (`P90` real IPP) presenta fuerte sobredispersión respecto a un proceso de Poisson (**$\text{Var}/\text{Media} = 8.34$** global y **`13.03`** sobre el Precio de Escasez, frente a `1.00` teórico), con rachas continuas de hasta **`100` días** en 2015–16 y probabilidades de transición diaria $p_{01}$ que crecen al caer el embalse.
- **Primeros resultados de pronóstico (*walk-forward*, 266 orígenes):** Todos los modelos superan ampliamente al **Estacional Ingenuo** (`p < 0.01`). Las variables físicas aportan su mayor ganancia estadística durante episodios **El Niño** a mediano/largo plazo (`SARIMAX` vence a `SARIMA` a 3m con `p = 0.047` y a 6m con `p = 0.001`). En la **prueba de estrés ciega** (El Niño enmascarado del entrenamiento), la red **PI-GRU** (con regularización física de monotonicidad y escasez) supera significativamente a la **GRU estándar** a 15d (`p < 0.001`), 1m (`p = 0.033`) y sobre El Niño a 15d (`p < 0.001`) y 1m (`p = 0.047`), respaldando la hipótesis central de generalización física.

---

## Sección 1 — Auditoría de Fuentes Públicas y Construcción del Dataset Maestro

### 1.1 Fuentes XM Sinergox (`2000-01-01` a `2025-12-31`)
El pipeline reproducible en [src/ingestion/xm_downloader.py](../src/ingestion/xm_downloader.py) y [src/ingestion/xm_aggregator.py](../src/ingestion/xm_aggregator.py) extrajo `9,497` días (`624` quincenas) con caché Parquet anual:
- **Clasificación exhaustiva del parque térmico:** Se cruzó `Gene (Recurso)` contra `ListadoRecursos (Sistema)` (`2,530` registros) y muestras anuales (`2005–2025`) de `ConsCombustibleMBTU (Recurso)` para recuperar plantas térmicas históricas retiradas (`CTM1`, `CTM2`, `TFL2`, `TFL3`), consolidando `2,537` recursos (`91` térmicos).
- **Empalme regulatorio del Precio de Escasez:** Se unificó el umbral vigente de Obligaciones de Energía Firme (OEF): `PrecEsca` (`2006-12-01..2017-11-30`, Res. CREG 071/2006), `PrecEscaAct` (`2017-12-01..2025-02-28`, Res. CREG 140/2017) y `PrecEscaMarg` (`>= 2025-03-01`), logrando **0 nulos** desde diciembre de 2006.
- **Corrección de error manifiesto de captura:** En enero de 2000 (`31` días), `CapaUtilDiarEner` figuraba subestimada en XM (`7.25 TWh` frente a `13.75 TWh` desde `2000-02-01`), distorsionando `PorcVoluUtilDiar` (`140.6%–149.1%`). Esos 31 días se reescalaron con la capacidad útil del `2000-02-01`; en todo el tramo `2000-02` a `2025-12` el volumen útil permanece dentro de `[28.56%, 91.88%]`.

### 1.2 Fuentes Externas (NOAA, DANE y Combustibles) y Reglas Anti-Leakage
El módulo [src/ingestion/ext_downloader.py](../src/ingestion/ext_downloader.py) consolidó `498` quincenas (`2005-04-Q1` a `2025-12-Q2`, `0` nulos) aplicando estrictamente el calendario real de publicación:

| Variable | Fuente oficial | Unidad | Regla causal de entrada en Q1 / Q2 del mes `M` |
| :--- | :--- | :--- | :--- |
| `oni`, `oni_delta_3m` | NOAA CPC (`oni.ascii.txt`) | °C (Niño 3.4) | Trimestre centrado en `M-3` (Q1) y `M-2` (Q2) |
| `ise_lag2m` | DANE ISE Cuadro 2 (desestacionalizado) | Índice 2015=100 | Publicación DANE `M-3` (Q1) y `M-2` (Q2) |
| `ipp_index` | DANE IPP Oferta Interna Total | Índice dic-2014=100 | Contemporáneo **solo como deflactor** (base dic-2025) |
| `gas_price` | Henry Hub spot (FRED `MHHNGSP`) × TRM | COP/MMBtu | Promedio de `M-1` |
| `coal_price` | Carbón térmico Australia (FRED `PCOALAUUSDM`) × TRM | COP/t | Promedio de `M-1` |

### 1.3 Integración Maestro (Día 11)
Al ejecutar [src/ingestion/merge_master_dataset.py](../src/ingestion/merge_master_dataset.py) sobre la intersección limpia XM $\bowtie$ Externas:
- **`data/processed/master_quincenal.parquet`:** `458` quincenas (`2006-12-Q1` a `2025-12-Q2`, limitada por el inicio del Precio de Escasez en dic-2006), `43` columnas, **0 valores nulos**.
- **`data/processed/master_mensual.parquet`:** `229` meses ponderados por `days_in_period`, con conciliación exacta frente al promedio diario de XM (`max|Δ| = 2.3e-13 COP/kWh`).
- **Variables derivadas causales:** `reservoir_deficit` (respecto a mediana expansiva de la misma quincena en años previos), `inflows_to_demand` (índice de aportes / índice de demanda respecto a su media móvil previa de 24 quincenas), `spread_spot_unreg_lag1` y `ratio_spot_scarcity`.

---

## Sección 2 — Física del MEM, Mercado No Regulado y Saltos de Precio

### 2.1 Comparación histórica Nominal vs. Real (COP constantes de dic-2025)

| Episodio / Régimen | Quincenas | Bolsa Nominal Prom. (COP/kWh) | Bolsa Nominal Máx. (COP/kWh) | **Bolsa Real dic-2025 Prom.** | **Bolsa Real dic-2025 Máx.** | No Reg. Real Prom. | Embalse Prom. (Mín.) % | Térmica Prom. (GWh/q) | Días Salto P90 Real / q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **El Niño 2009–10** | 22 | 169.27 | 244.62 | **342.78** | **490.40** | 201.20 | 59.65 (41.08) | 932.78 | 10.05 |
| **El Niño 2015–16** | 30 | 443.43 | 1,452.57 | **740.96** | **2,458.67** | 223.37 | 53.76 (39.89) | 971.70 | 8.47 |
| **El Niño 2023–24** | 26 | 598.55 | 1,047.24 | **613.43** | **1,066.63** | 296.65 | 61.33 (30.34) | 996.14 | 8.88 |
| **Sequía tardía 2024 (sep–nov)** | 6 | 1,147.95 | 1,692.27 | **1,148.69** | **1,696.58** | 310.99 | 55.75 (50.05) | 1,162.38 | 13.83 |
| **Normal / Otros periodos** | 374 | 167.84 | 812.25 | **254.95** | **842.20** | 234.93 | 68.39 (32.45) | 522.64 | 2.27 |

*(Fuente: [xm_episode_comparison_nominal_vs_real.csv](./xm_episode_comparison_nominal_vs_real.csv). Nota: aunque la ventana oficial ONI de El Niño 2023–24 cerró en junio de 2024 con mínimo de embalse de `30.34%` quincenal y `28.56%` diario en abril de 2024, el rezago hidrológico extendió el estrés térmico y de precios hasta sep–nov de 2024).*

![Comparación Nominal vs. Constante IPP](./figures/fig5_nominal_vs_real_ipp_bolsa.png)

### 2.2 Curva no lineal tipo CREG y cadena causal física
La correlación de Spearman entre el `oni` causal y los aportes hídricos es **`-0.59`**, con la generación térmica **`+0.51`** y con el precio de bolsa **`+0.43`**. Al cruzar el precio real deflactado contra el `% volumen útil` de embalses, la mediana y el percentil 90 crecen de forma marcadamente no lineal al acercarse y descender por debajo de la banda crítica de **`45%–50%`**, mientras la generación térmica prácticamente se duplica frente a periodos normales (`~933–1,162` vs. `522.64 GWh/quincena`).

![Curva Tipo CREG en Pesos Constantes](./figures/fig6_creg_precio_real_vs_embalse.png)

![Cadena Causal Física ENSO a Saltos](./figures/fig3_cadena_hidro_termica_elnino.png)

### 2.3 Dinámica del Mercado No Regulado
En [fig2_bolsa_vs_contratos_no_regulado.png](./figures/fig2_bolsa_vs_contratos_no_regulado.png) se aprecia que los contratos del **Mercado No Regulado** se ajustan más rápido que los del Mercado Regulado: en primeras diferencias quincenales (`2000–2025`), su variación tiene una correlación de **`0.5828`** con la variación del precio de bolsa frente a **`0.3542`** del contrato regulado.

![Bolsa vs. Contratos No Regulado y Regulado](./figures/fig2_bolsa_vs_contratos_no_regulado.png)

### 2.4 Saltos diarios en precios reales y fundamento de TVTP-MRS
Calculando de forma estrictamente causal (`expanding().quantile(0.90).shift(1)`) los saltos sobre el precio diario deflactado por IPP (`2006-12` a `2025-12`, [xm_jumps_summary_real.csv](./xm_jumps_summary_real.csv) y [xm_markov_transitions_by_reservoir_real.csv](./xm_markov_transitions_by_reservoir_real.csv)):
- **Sobredispersión extrema:** En `458` quincenas, la media de `jump_days_p90_real` es `3.58` días/quincena y la varianza `29.84`, dando un índice **$\text{Var}/\text{Media} = 8.34$** (`60.7%` de quincenas sin saltos y colas de `15–16` días en crisis). Bajo el umbral regulatorio del Precio de Escasez (`278` días totales, `211` en 2015–16), la sobredispersión sube a **`13.03`**.
- **Persistencia en rachas:** La racha P90 continua más prolongada alcanzó **`100` días** en El Niño 2015–16 (`2015-09-19` a `2015-12-27`, máximo diario `1,942.69 COP/kWh` nominal).
- **Transiciones dependientes del embalse:** La probabilidad diaria $p_{01}$ de pasar de régimen normal a salto `P90` real pasa de **`0.0287`** (`>=65%` embalse) a **`0.0635`** (`35–45%`) y **`0.0484`** (`<35%`), con una persistencia en salto $p_{11}$ de **`0.9412`** por debajo del `35%` de volumen útil (y participación empírica en salto del **`45.13%`** de los días). Esto descarta modelos Poisson independientes y justifica el módulo **TVTP-MRS** en Fase 2.

| Tramo `% Volumen Útil` | $p_{01}$ (Normal $\to$ P90 Real) | $p_{11}$ (Salto $\to$ P90 Real) | Participación empírica P90 Real | $p_{01}$ (Normal $\to$ Escasez) | $p_{11}$ (Salto $\to$ Escasez) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `<35%` | 0.0484 | 0.9412 | 45.13% | 0.0183 | 0.5000 |
| `35-45%` | 0.0635 | 0.8804 | 37.47% | 0.0094 | 0.9107 |
| `45-55%` | 0.0456 | 0.9117 | 32.57% | 0.0025 | 0.9836 |
| `55-65%` | 0.0283 | 0.8997 | 23.75% | 0.0007 | 0.9792 |
| `>=65%` | 0.0287 | 0.8842 | 19.08% | 0.0018 | 0.9016 |

![Transiciones TVTP-MRS y Sobredispersión Real](./figures/fig7_transiciones_mrs_real_vs_poisson.png)

---

## Sección 3 — Relevancia de Variables por Temporalidad y Benchmarks *Walk-Forward*

### 3.1 Selección e importancia de variables según el horizonte (solo entrenamiento $\le$ `2014-11-Q2`)
Para evitar fuga temporal, el análisis en [src/features/horizon_selection.py](../src/features/horizon_selection.py) utiliza exclusivamente el primer bloque de entrenamiento (`2006-12-Q1` a `2014-11-Q2`):

| Variable (`x_t` vs. `precio_{t+h}`) | 15d ($h=1$) | 1m ($h=2$) | 2m ($h=4$) | 3m ($h=6$) | 6m ($h=12$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `spot_price_mean_real` (inercia) | 0.89 | 0.78 | 0.67 | 0.62 | 0.51 |
| `thermal_gen_gwh` (despacho térmico) | 0.75 | 0.69 | 0.61 | 0.53 | 0.38 |
| `inflows_pct_mean` (aportes hídricos) | -0.67 | -0.57 | -0.47 | -0.44 | -0.31 |
| `reservoir_deficit` (déficit embalse) | -0.57 | -0.52 | -0.47 | -0.41 | -0.20 |
| `oni` (ENSO causal) | 0.57 | 0.56 | 0.55 | 0.51 | 0.31 |
| `contract_unreg_price_real` (No Regulado) | 0.68 | 0.64 | 0.58 | 0.55 | 0.51 |

**Conclusiones de selección:**
1. **Desplazamiento físico por horizonte:** La inercia del precio cae rápidamente de `0.89` (15d) a `0.62` (3m), mientras que el `oni` mantiene prácticamente intacta su capacidad anticipativa hasta 3 meses (`0.57` $\to$ `0.51`).
2. **Aporte marginal de `contract_unreg_price_real`:** Aunque exhibe alta correlación en niveles (`0.51–0.68`), al evaluar un modelo `RidgeDirecto` *walk-forward* añadiendo el contrato No Regulado al bloque físico base ([contract_unreg_test_dm.csv](./horizon_selection/contract_unreg_test_dm.csv)), **no mejora el RMSE en ningún horizonte** (Diebold–Mariano `p = 0.24` a `0.64`), debido a colinealidad (VIF alto) con el precio rezagado y la tendencia. En el análisis en primeras diferencias (`--transform diff`), emergen sin tendencia espuria: aportes, déficit de embalse, *spread* bolsa–contrato y ratio bolsa/escasez.

![Correlación por Horizonte Temporal](./horizon_selection/figures/fig_hs2_ccf_heatmap.png)

### 3.2 Desempeño de modelos en *Walk-Forward* (`266` orígenes, `2014-11-Q2` a `2025-12-Q2`)

Todos los modelos predicen en pesos constantes (COP dic-2025/kWh). Se evaluaron referentes clásicos (`Estacional Ingenuo`, `Persistencia`, `SARIMA (1,1,2)` en logaritmos, `SARIMAX` causal con embalse, aportes, ONI, térmica y gas real, `RidgeDirecto`) y prototipos iniciales neuronales (`GRU` y `PI-GRU` con regularización de monotonicidad física y asimetría de escasez; 1 semilla).

#### A. RMSE Global (todos los `266` orígenes de prueba)

| Modelo | 15d ($h=1$) | 1m ($h=2$) | 2m ($h=4$) | 3m ($h=6$) | 6m ($h=12$) | Cobertura P10–P90 (1m / 3m) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `SeasonalNaive` | 430.56 | 431.38 | 432.99 | 434.62 | 437.44 | — |
| `NaiveLast` (Persistencia) | 185.48 | 255.41 | 323.29 | 357.24 | 424.70 | — |
| `SARIMA` | **174.72** | 237.19 | 288.53 | 314.70 | 363.13 | 74.0% / 66.7% |
| `SARIMAX` | 174.90 | 236.83 | 284.45 | 302.68 | 372.94 | 74.3% / 72.0% |
| `RidgeDirecto` | 176.24 | **233.31** | **278.02** | **297.48** | 361.19 | — |
| `GRU` (prototipo) | 250.05 | 277.01 | 296.60 | 309.43 | **337.60** | 61.5% / 48.3% |
| `PI-GRU` (prototipo) | 266.19 | 298.84 | 304.82 | 303.68 | 401.80 | 51.7% / 42.5% |

#### B. Prueba de Estrés: Solo El Niño (`56` quincenas de 2015–16 y 2023–24) — Escenario Normal vs. Ciego

| Modelo | 15d (Normal / Ciego) | 1m (Normal / Ciego) | 2m (Normal / Ciego) | 3m (Normal / Ciego) | 6m (Normal / Ciego) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaive` | 584.47 / 584.47 | 584.47 / 584.47 | 584.47 / 584.47 | 584.47 / 584.47 | 593.00 / 593.00 |
| `NaiveLast` | 330.56 / 330.56 | 448.75 / 448.75 | 550.11 / 550.11 | 580.36 / 580.36 | 658.51 / 658.51 |
| `SARIMA` | 307.43 / 305.67 | 413.86 / 411.16 | 492.76 / 488.87 | 516.73 / 514.42 | 586.26 / 583.35 |
| `SARIMAX` | **304.10** / **303.48** | 408.34 / **405.82** | **470.99** / **471.92** | **480.69** / **485.99** | 559.90 / 566.94 |
| `RidgeDirecto` | 313.10 / 313.63 | **408.08** / 409.20 | 480.72 / 477.20 | 502.96 / 500.03 | 587.72 / 577.94 |
| `GRU` (prototipo) | 465.01 / 524.78 | 498.25 / 556.66 | 511.30 / 550.63 | 507.81 / 512.29 | 555.55 / 542.72 |
| `PI-GRU` (prototipo) | 459.27 / 470.04 | 509.75 / 502.74 | 505.05 / 511.70 | 482.13 / 504.69 | **546.62** / **530.45** |

*(Fuente: [metrics_normal.csv](./benchmarks/metrics_normal.csv), [metrics_regime_normal.csv](./benchmarks/metrics_regime_normal.csv) y [metrics_regime_ciego.csv](./benchmarks/metrics_regime_ciego.csv)).*

![Pronóstico SARIMAX a 1 mes](./benchmarks/figures/fig_b1_pronostico_1m_sarimax_normal.png)

![Comparación de RMSE por Horizonte](./benchmarks/figures/fig_b2_rmse_por_horizonte_normal.png)

### 3.3 Lectura estadística (Diebold–Mariano) e interpretación preliminar
1. **Superioridad frente al benchmark ingenuo:** Todos los modelos superan significativamente a `SeasonalNaive` en `15d` y `1m` (`p < 0.01`, tanto global como en El Niño).
2. **Valor de las variables físicas en escasez:** En régimen normal de entrenamiento, `SARIMAX` supera estadísticamente a `SARIMA` durante El Niño a **3 meses** (`DM = -2.03`, `p = 0.047`) y **6 meses** (`DM = -3.49`, `p = 0.001`). En la prueba ciega, la ventaja de `SARIMAX` sobre `SARIMA` en El Niño es significativa a 3 meses (`DM = -2.27`, `p = 0.027`).
3. **Evidencia inicial de la regularización física (PINN):** Cuando se enmascaran los episodios de El Niño durante el entrenamiento (**prueba ciega**), la **PI-GRU supera a la GRU estándar** con significancia estadística global en `15d` (`DM = -4.36`, `p = 1.86e-5`) y `1m` (`DM = -2.15`, `p = 0.033`), así como específicamente durante El Niño en `15d` (`DM = -3.74`, `p = 0.0004`) y `1m` (`DM = -2.03`, `p = 0.047`), logrando además el menor RMSE en `6m` sobre El Niño (`530.45 COP/kWh`). En entrenamiento normal, `PI-GRU` también supera a `GRU` sobre El Niño a `3m` (`DM = -2.53`, `p = 0.014`).
4. **Calibración de intervalos y brecha por cerrar en redes:** Los prototipos neuronales sin búsqueda de hiperparámetros aún pierden frente a `SARIMAX` en corto plazo (`15d–2m`), y las coberturas P10–P90 están por debajo del nominal `80%` (`61%–74%` en SARIMA/X y `32%–70%` en redes), justificando la calibración conforme y el ajuste fino de Fase 2.

---

## Sección 4 — Limitaciones, Preguntas para el Director y Próximos Pasos

### Puntos estratégicos para validar en la reunión con el director
1. **Ventana histórica común (`2006-12` a `2025-12`):** Confirmar el inicio en diciembre de 2006 (`458` quincenas / `229` meses) al ser el punto exacto donde inicia el Precio de Escasez de XM y se mantienen completos los tres El Niño (`2009–10`, `2015–16`, `2023–24`).
2. **Proxy de combustibles:** Validar el uso de Henry Hub y carbón térmico australiano (convertidos a COP vía TRM) para cubrir todo `2006–2025`, o definir si en Fase 2 se realiza análisis de sensibilidad con series nacionales desde 2015 (UPME / Gestor del Mercado de Gas).
3. **Definición de sequía tardía 2024 y evaluación:** Confirmar si además de la ventana oficial ONI de El Niño (`2023-06` a `2024-06`) conviene reportar explícitamente el estrés hidrológico rezagado de `sep–nov 2024` (`1,148.69 COP dic-2025/kWh` promedio).
4. **Selección de variables en niveles vs. diferencias:** Confirmar si se mantiene el análisis dual (niveles + primeras diferencias) para evitar correlaciones espurias por tendencia en demanda, ISE y contratos.
5. **Validación sobre Chronos-2:** El adaptador causal está implementado y validado con pruebas unitarias (`tests/test_pi_rnn_and_chronos.py`); confirmar visto bueno para correr la evaluación *zero-shot* completa con pesos de `amazon/chronos-2` en Fase 2 documentando la salvedad de fecha de corte.

### Hoja de ruta de Fase 2 (Semanas 3–6)
1. **Optimización de `PhysicsInformedRNN` (LSTM y GRU):** Búsqueda de hiperparámetros por validación temporal, evaluación multi-semilla (media ± desviación), calibración de pesos físicos ($\lambda_{\text{mono}}, \lambda_{\text{scar}}$) y **Conformal Prediction** para alcanzar cobertura P10–P90 cercana al `80%`.
2. **Corrida oficial de `Chronos-2` (`amazon/chronos-2`):** Univariado *zero-shot* y con covariables físicas pasadas + calendario futuro.
3. **Calibración del módulo de saltos `TVTP-MRS + Severidad de Cola`:** Ajuste por máxima verosimilitud de las probabilidades de transición logísticas $p_{01}(S_d), p_{11}(S_d)$ condicionadas a volumen útil, aportes y ONI, acoplado a distribuciones de exceso (Log-Normal / POT–GPD) sobre `xm_diario.parquet`.
4. **Explicabilidad completa:** *Permutation Importance*, ablación de familias físicas (y comparación LSTM/GRU estándar vs. PI-LSTM/GRU) y **Heatmap SHAP por horizonte ($15\text{d} \to 6\text{m}$)**.

---

## Sección 5 — Reproducibilidad y Validación Automatizada

Todo el repositorio integrado en la rama `main` puede reproducirse de principio a fin:

```powershell
# 1. Pipeline XM (Parte A — opcional si ya usa data/interim/xm_*.parquet)
.venv\Scripts\python.exe -m src.ingestion.xm_downloader
.venv\Scripts\python.exe -m src.ingestion.xm_aggregator
.venv\Scripts\python.exe -m src.eda.xm_physical_eda

# 2. Fuentes externas y dataset maestro (Parte B + Día 11)
.venv\Scripts\python.exe -m src.ingestion.ext_downloader
.venv\Scripts\python.exe -m src.ingestion.merge_master_dataset
.venv\Scripts\python.exe -m src.eda.xm_physical_eda_real

# 3. Selección por horizonte y benchmarks walk-forward
.venv\Scripts\python.exe -m src.features.horizon_selection
.venv\Scripts\python.exe -m src.features.horizon_selection --transform diff --out reports/horizon_selection_diff
.venv\Scripts\python.exe -m src.evaluation.run_benchmarks --with-nn
.venv\Scripts\python.exe -m src.evaluation.plot_results --mode normal

# 4. Suite completa de pruebas unitarias, contrato y anti-leakage
.venv\Scripts\python.exe -m pytest -v
```
