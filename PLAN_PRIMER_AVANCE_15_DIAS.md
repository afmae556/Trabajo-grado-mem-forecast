# Plan Operativo de Primer Avance (15 Días — Trabajo 100% en Paralelo)

> **Integrantes:**
> - **Persona A:** `Andrés Felipe Maestre Badillo` — Responsable de **Datos XM, Física del MEM, Mercado No Regulado y Saltos de Precio**.
> - **Persona B:** `Santiago Galvis Correa` — Responsable de **Datos Externos (NOAA/DANE/Combustibles), Selección de Variables por Horizonte y Motor de Modelos / Benchmarks**.
> - **Documento de referencia técnica:** [CONTEXTO_MAESTRO_PROYECTO_GRADO.md](./CONTEXTO_MAESTRO_PROYECTO_GRADO.md)

---

## 1. Objetivo del Primer Avance y Entregables Exactos del Día 15

Al finalizar el **Día 15**, el equipo entregará al director (Cesar Giovanni Acevedo Arenas) un primer paquete de resultados tangibles, reproducibles y listos para discusión:

1. **Repositorio Python reproducible** con ingesta automatizada y caché local de las fuentes públicas (XM/Sinergox, NOAA, DANE y combustibles).
2. **Auditoría completa de cobertura histórica y calidad de datos** (frecuencia diaria, quincenal calendario —24/año— y mensual exacta, con deflación por IPP a COP constantes).
3. **EDA físico del MEM colombiano:** evidencia empírica de la cadena causal ($\text{ONI} \to \text{Aportes} \to \text{Embalses} \to \text{Térmica} \to \text{Precio}$), curvas no lineales tipo CREG (precio real vs. % volumen útil), evolución del **Mercado No Regulado** (`PrecPromContNoRegu` vs. Bolsa) y caracterización histórica de saltos diarios (frecuencia, rachas y severidad en El Niño 2009–10, 2015–16 y 2023–24).
4. **Análisis inicial de relevancia de variables por horizonte** ($15\text{d}, 1\text{m}, 2\text{m}, 3\text{m}, 6\text{m}$) mostrando qué drivers dominan en cada temporalidad y si el precio de contratos no regulado aporta señal predictiva.
5. **Primeros resultados cuantitativos bajo *walk-forward* de ventana expansiva:**
   - **Obligatorios:** **Estacional Ingenuo**, **SARIMA** y **SARIMAX** (con métricas RMSE, MAE, MAPE globales y desagregadas en El Niño, más prueba Diebold–Mariano).
   - **Metas *Bonus* (si el acople del Día 11 fluye sin contratiempos):** primera corrida de **Chronos-2 zero-shot** (`amazon/chronos-2`) y prototipo inicial de **GRU/LSTM parsimoniosa**.

---

## 2. Mecanismo Anti-Bloqueo: Cómo Trabajar en Paralelo sin Esperarse

Para que **Persona A** y **Persona B** avancen al 100% entre el **Día 2 y el Día 10** sin que uno dependa de que el otro termine de descargar o limpiar datos:

1. **Contrato de Datos congelado en el Día 1:** Ambos acuerdan los nombres exactos de columnas, tipos de dato, zona horaria/calendario y formato Parquet de las tablas intermedias (`xm_quincenal.parquet` y `ext_quincenal.parquet`).
2. **Archivo sintético de prueba (`mock_master_quincenal.parquet`):** Generado en el Día 1 con la estructura exacta del contrato (~500 quincenas sintéticas con estacionalidad bimodal, episodios simulados de sequía y saltos). **Persona B** desarrolla, depura y ejecuta todo su pipeline de selección de variables, *walk-forward*, SARIMAX, Chronos-2 y esqueleto PINN-GRU sobre este *mock* desde el Día 2.
3. **Ramas Git y carpetas exclusivas:**
   - `feat/persona-a-xm-saltos`: solo edita `src/ingestion/xm_*.py`, `src/eda/` y genera `data/interim/xm_*.parquet`.
   - `feat/persona-b-ext-modelos`: solo edita `src/ingestion/ext_*.py`, `src/features/`, `src/models/`, `src/evaluation/` y genera `data/interim/ext_quincenal.parquet`.
4. **Único punto de integración en el Día 11:** Se fusionan ambas ramas, se ejecuta `merge_master_dataset.py` y el código de Persona B corre de inmediato sobre los datos reales sin reescribir interfaces.

### Contrato de Datos Exacto (Esquema Estándar)

**Convención de índice temporal quincenal:**
- `period_id` (`str`): formato `YYYY-MM-Q1` (días 1 al 15) o `YYYY-MM-Q2` (días 16 al último día del mes).
- `date_start` (`datetime64[ns]`): fecha de inicio de la quincena.
- `date_end` (`datetime64[ns]`): fecha de cierre de la quincena.
- `days_in_period` (`int`): número de días calendario en la quincena (15 para `Q1`; 13–16 para `Q2`).

| Tabla | Responsable | Columnas obligatorias (nombres exactos) |
| :--- | :--- | :--- |
| **`data/interim/xm_quincenal.parquet`** | **Persona A** | `period_id`, `date_start`, `date_end`, `days_in_period`, `spot_price_mean`, `spot_price_std`, `spot_price_p90`, `spot_price_max`, `jump_days_scarcity`, `jump_days_p90`, `jump_excess_mean`, `jump_excess_max`, `reservoir_useful_pct`, `inflows_pct_mean`, `thermal_gen_gwh`, `avail_capacity_mw`, `demand_sin_gwh`, `scarcity_price`, `contract_unreg_price`, `contract_reg_price` |
| **`data/interim/xm_diario.parquet`** | **Persona A** | `date`, `period_id`, `spot_price_daily`, `spot_price_p90_h`, `spot_price_std_h`, `reservoir_useful_pct`, `inflows_pct_mean`, `thermal_gen_gwh`, `avail_capacity_mw`, `demand_sin_gwh`, `scarcity_price_daily`, `contract_unreg_price_daily` *(base para TVTP-MRS)* |
| **`data/interim/ext_quincenal.parquet`** | **Persona B** | `period_id`, `oni`, `oni_delta_3m`, `ise_raw`, `ise_lag2m`, `ipp_index`, `gas_price`, `coal_price`, `year`, `month`, `quincena_num`, `sin_season`, `cos_season` |
| **`data/processed/master_quincenal.parquet`** | **Ambos (Día 11)** | Unión por `period_id` + versiones reales deflactadas por IPP (`*_real`) de todas las variables monetarias + variables físicas derivadas (`reservoir_deficit`, `inflows_to_demand`, `spread_spot_unreg_lag1`, `ratio_spot_scarcity`, `jump_days_real_p90`, etc.). |
| **`data/processed/master_mensual.parquet`** | **Ambos (Día 11)** | Agregación exacta ponderada por `days_in_period` a `YYYY-MM` para conciliación directa con la propuesta mensual. |

---

## 3. Plan Detallado — Persona A (Datos XM, Física del MEM, Mercado No Regulado y Saltos)

### Cronograma paso a paso

| Días | Actividad principal | Detalle ejecutable |
| :--- | :--- | :--- |
| **Día 1** | **Arranque conjunto** (1–2 h) | Crear repositorio, entorno virtual Python, instalar `pydataxm` y demás dependencias, congelar Contrato de Datos y crear rama `feat/persona-a-xm-saltos`. |
| **Días 2–3** | **Auditoría real de `pydataxm`** | Consultar el catálogo de métricas en Sinergox (`OBJ_API.get_collections()`) y verificar nombre exacto, unidad, entidad (`Sistema`, `Embalse`, `Agente`) y fecha mínima disponible de: precio de bolsa horario (`PrecBolsNaci`), volumen útil %, aportes % media, generación térmica, capacidad declarada, demanda SIN, precio de escasez (`PrecEsca` / activación) y **contratos No Regulado (`PrecPromContNoRegu`) y Regulado (`PrecPromContRegu`)**. |
| **Días 4–5** | **Descarga robusta y agregador** | Programar `src/ingestion/xm_downloader.py` con descarga en bloques anuales, reintentos ante fallos de API y guardado de caché cruda en `data/raw/xm/`. Construir `src/ingestion/xm_aggregator.py` para producir `xm_diario.parquet` y `xm_quincenal.parquet` respetando estrictamente los picos de escasez (solo validar y reportar nulos o errores manifiestos). |
| **Días 6–7** | **Extractor de volatilidad y saltos diarios** | Programar `src/eda/jumps_extractor.py`: calcular para cada quincena y mes $\sigma_w$, $P_{90,w}$, $P_{\max,w}$, y extraer las series preliminares de días de salto ($N_w$) y magnitud de exceso ($J_w$) bajo umbral relativo al Precio de Escasez y umbral percentil (dejando la lógica parametrizada para recalcular automáticamente sobre precios deflactados en el Día 11). Documentar rachas consecutivas en El Niño 2009–10, 2015–16 y 2023–24 (evidencia empírica contra Poisson simple y a favor de TVTP-MRS). |
| **Días 8–10** | **EDA Físico del MEM y Mercado No Regulado** | Construir `src/eda/xm_physical_eda.py` para generar gráficas exportadas a 300 DPI: (1) Curva no lineal **Precio de bolsa vs. % Volumen útil** (tipo CREG) identificando zonas de transición hídrica $\to$ térmica; (2) Serie histórica comparando **Precio de Bolsa vs. Contrato No Regulado vs. Contrato Regulado**; (3) Correlación empírica entre aportes, volumen útil y despacho térmico durante El Niño; (4) Ficha de auditoría de cobertura y calidad de todas las series XM. |
| **Día 11** | **Integración conjunta** (2–3 h) | Merge de rama con Persona B, ejecución de `merge_master_dataset.py` y validación del dataset maestro real. |
| **Días 12–14** | **Re-gráficas deflactadas y redacción** | Re-correr `jumps_extractor.py` y `xm_physical_eda.py` sobre los **precios reales deflactados por IPP** (mostrando la comparación crítica nominal vs. real). Redactar las **Secciones 1 y 2 del Informe de Avance 1** (auditoría de datos XM, validación física de la cadena causal, análisis Mercado No Regulado y caracterización de saltos para TVTP-MRS). |
| **Día 15** | **Cierre y entrega** | Revisión cruzada de cifras con Persona B, consolidación del documento/presentación y preparación de preguntas para el director. |

### Entregables verificables de Persona A (Checklist)
- [ ] Tabla resumen de cobertura histórica real de todas las métricas XM (fecha inicio, fecha fin, % nulos, unidad).
- [ ] `data/interim/xm_diario.parquet` y `data/interim/xm_quincenal.parquet` cumpliendo al 100% el Contrato de Datos (sin nulos bloqueantes).
- [ ] Gráfica tipo CREG: Precio de bolsa real vs. % Volumen útil de embalses marcando episodios El Niño.
- [ ] Gráfica comparativa: Precio de Bolsa vs. Contratos No Regulados vs. Regulados.
- [ ] Análisis estadístico de rachas de saltos diarios (evidencia de sobredispersión/autocorrelación de saltos que justifica TVTP-MRS).
- [ ] Secciones 1 y 2 redactadas del Avance 1.

---

## 4. Plan Detallado — Persona B (Datos Externos, Selección por Horizonte y Motor de Modelos)

### Cronograma paso a paso

| Días | Actividad principal | Detalle ejecutable |
| :--- | :--- | :--- |
| **Día 1** | **Arranque conjunto + *Mock*** (1–2 h) | Crear estructura de carpetas del proyecto, congelar Contrato de Datos, crear rama `feat/persona-b-ext-modelos` y programar `src/utils/mock_generator.py` para generar `data/processed/mock_quincenal.parquet` (respetando exactamente el esquema acordado). |
| **Días 2–3** | **Ingesta NOAA, DANE y Combustibles** | Programar `src/ingestion/ext_downloader.py`: (1) Descarga directa y reproducible de **ONI** desde NOAA CPC; (2) Descarga/limpieza de **ISE** mensual e **IPP** del DANE aplicando explícitamente el rezago operativo de publicación (`ise_lag2m`, cero *leakage*); (3) Auditoría y descarga de series públicas continuas de **precio de gas natural y carbón** (XM/UPME/referencias de mercado, documentando cobertura exacta y eventual proxy). Generar `data/interim/ext_quincenal.parquet`. |
| **Días 4–5** | **Motor *Walk-Forward* y métricas base** | Programar sobre el *mock* `src/evaluation/walk_forward.py` y `src/evaluation/metrics.py`: partición expansiva sin fuga temporal, normalización `StandardScaler` ajustada únicamente en cada ventana *train*, cálculo de **RMSE, MAE, MAPE**, prueba estadística de **Diebold–Mariano ($DM$)** y *Pinball Loss*. Verificar con pruebas unitarias en `tests/` que no exista *look-ahead bias*. |
| **Días 6–7** | **Módulo de selección de variables por horizonte** | Programar sobre el *mock* `src/features/horizon_selection.py` para los 5 horizontes ancla ($15\text{d}, 1\text{m}, 2\text{m}, 3\text{m}, 6\text{m}$): pruebas **ADF/KPSS**, **ACF/PACF**, **Correlación Cruzada (CCF)** por rezagos, **Información Mutua (MI)** no lineal, matriz **Spearman / VIF** y generación automática de un **Heatmap de relevancia por horizonte** (incluyendo prueba específica de aporte de `contract_unreg_price`). |
| **Días 8–10** | **Benchmarks + Adaptadores Modernos** | Implementar y probar de punta a punta sobre el *mock*: (1) `SeasonalNaiveModel` ($y_{t-24}$); (2) `SARIMAModel` y `SARIMAXModel` multi-horizonte (`statsmodels`); (3) **Adaptador `Chronos2Benchmark`** (`amazon/chronos-2`) en modo univariado y con covariables pasadas + calendario futuro; (4) **Esqueleto PyTorch `PhysicsInformedRNN`** (GRU/LSTM parsimoniosa con cabezas puntual + cuantiles y término de pérdida física $\mathcal{L}_{\text{mono}}$ listo para entrenar en la siguiente etapa o como *bonus* del Día 13). |
| **Día 11** | **Integración conjunta** (2–3 h) | Merge de rama con Persona A, ejecución de `merge_master_dataset.py` (cruce + deflación IPP + variables derivadas) y validación de tests automáticos. |
| **Días 12–14** | **Corridas reales y redacción** | Ejecutar todo el motor sobre `master_quincenal.parquet` y `master_mensual.parquet` reales: (1) Tabla y Heatmap real de **selección/importancia de variables por horizonte ($15\text{d} \to 6\text{m}$)** (validando peso del Mercado No Regulado); (2) **Walk-forward real de Estacional Ingenuo, SARIMA y SARIMAX** (global + El Niño 2015–16 y 2023–24 + Diebold–Mariano); (3) *(Meta Bonus)* primera corrida de **Chronos-2 zero-shot** y prototipo **GRU**. Redactar **Sección 3 del Avance 1**. |
| **Día 15** | **Cierre y entrega** | Revisión cruzada de métricas, verificación de reproducibilidad de scripts desde cero y preparación de preguntas para el director. |

### Entregables verificables de Persona B (Checklist)
- [ ] `data/interim/ext_quincenal.parquet` completo (ONI, ISE con rezago de 2 meses, IPP, gas, carbón, estacionalidad).
- [ ] `tests/test_no_leakage.py` pasando al 100% (validando rezago de ISE, escalado por ventana y prohibición de variables futuras en *ex-ante*).
- [ ] Matriz / Heatmap real de **CCF e Información Mutua por horizonte ($15\text{d}, 1\text{m}, 2\text{m}, 3\text{m}, 6\text{m}$)** y diagnóstico de colinealidad (VIF).
- [ ] Tabla comparativa inicial *walk-forward* real: **Estacional Ingenuo vs. SARIMA vs. SARIMAX** (RMSE, MAE, MAPE, DM) en global y El Niño (y resultado *bonus* de Chronos-2 / GRU si el tiempo lo permite).
- [ ] Esqueleto verificado del modelo `PhysicsInformedRNN` listo para arrancar la Fase 2 inmediatamente después del Avance 1.
- [ ] Sección 3 redactada del Avance 1.

---

## 5. Protocolo del Día 11: Único Punto de Integración y Pruebas Anti-Leakage

En la sesión conjunta del **Día 11** ambos ejecutan `src/ingestion/merge_master_dataset.py`, el cual realiza en orden:

1. **Lectura y unión:** Une `xm_quincenal.parquet` y `ext_quincenal.parquet` por `period_id` (inner join estricto sobre la ventana común limpia sin huecos).
2. **Deflación por IPP:** Calcula `ipp_factor = ipp_base / ipp_index` (tomando el último mes completo como base = 100) y genera columnas `*_real` para precio de bolsa, precio de escasez, contratos no regulado/regulado y combustibles.
3. **Ingeniería de variables físicas derivadas (100% sin fuga):**
   - `reservoir_deficit`: volumen útil menos la mediana estacional histórica calculada de forma expansiva.
   - `inflows_to_demand`: razón entre aportes hídricos y demanda eléctrica.
   - `spread_spot_unreg_lag1`: diferencia rezagada entre bolsa real y contrato no regulado real.
   - `ratio_spot_scarcity_lag1`: razón rezagada bolsa/escasez como indicador de cercanía al régimen crítico.
4. **Conciliación quincenal $\rightarrow$ mensual:** Genera `master_mensual.parquet` ponderando por `days_in_period` y verifica que $\max|\bar{P}_{\text{mensual}}^{\text{reconstruido}} - \bar{P}_{\text{mensual}}^{\text{XM}}| < 10^{-6}$.
5. **Ejecución de `pytest tests/`:** Verifica cero NaNs en variables críticas, monotonicidad temporal, ausencia de *data leakage* en rezagos y consistencia del esquema.

---

## 6. Estructura del Entregable Final (Día 15) y Preguntas para el Director

### Estructura sugerida del documento/presentación de Avance 1
1. **Resumen Ejecutivo del Alcance Técnico:** Cómo se cumplen al 100% los objetivos aprobados en [Degree_Project_Proposal.pdf](./Degree_Project_Proposal.pdf) mediante la grilla quincenal conciliada con mensual, enfoque en Mercado No Regulado y los 3 bloques metodológicos (PI-LSTM/GRU, TVTP-MRS de saltos y Chronos-2). *(Redacción conjunta)*
2. **Sección 1 — Auditoría de Fuentes Públicas y Construcción del Dataset Maestro:** Cobertura real de XM, NOAA, DANE (ISE/IPP) y combustibles; justificación de deflación por IPP y reglas anti-leakage. *(Persona A + bloque externo de Persona B)*
3. **Sección 2 — Física del MEM, Mercado No Regulado y Caracterización de Saltos:** Curvas tipo CREG precio vs. volumen útil, análisis de rachas en El Niño 2009–10 / 2015–16 / 2023–24 y diagnóstico Bolsa vs. Contrato No Regulado. *(Persona A)*
4. **Sección 3 — Relevancia de Variables por Temporalidad y Benchmarks Iniciales:** Heatmap de drivers ($15\text{d} \to 6\text{m}$), resultados *walk-forward* de Estacional Ingenuo, SARIMA y SARIMAX (global y El Niño), más prototipo *bonus* si aplica. *(Persona B)*
5. **Próximos pasos (Semanas 3–6):** Entrenamiento completo de la **Physics-Informed LSTM/GRU**, ablación física y calibración del módulo **TVTP-MRS + GPD** de saltos. *(Redacción conjunta)*

### Preguntas estratégicas concretas para validar con el director en la reunión
1. **Ventana histórica definitiva:** Confirmar la fecha de inicio común según la disponibilidad auditada de XM/DANE/combustibles (p. ej., 2006 o 2008–2025, cubriendo los 3 El Niño principales).
2. **Fuente/proxy de combustibles:** Validar la serie seleccionada para gas natural y carbón tras la auditoría de cobertura en XM/UPME.
3. **Definición primaria de umbral de salto ($u_d$):** Confirmar si prefiere priorizar el umbral relativo regulatorio ($P_d / P_{\text{escasez}}$) o el umbral estadístico real ($P_{90}$ deflactado), reportando el otro como análisis de sensibilidad.
4. **Criterio de evaluación sobre Chronos-2:** Confirmar su visto bueno para incluir a Chronos-2 como *benchmark zero-shot* moderno complementario, documentando la salvedad sobre fecha de corte de preentrenamiento.
