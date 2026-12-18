# Avance 1 — Parte A: Auditoría de Datos XM, Física del MEM, Mercado No Regulado y Saltos de Precio

**Responsable Parte A:** Andrés Felipe Maestre Badillo (`U00071243`)  
**Rama Git:** `feat/persona-a-xm-saltos`  
**Estado:** Completo al 100% hasta la frontera de integración del Día 11 (esperando tabla externa `ext_quincenal.parquet` de Persona B — Santiago Galvis Correa).

---

## Sección 1 — Auditoría de Fuentes Públicas XM (Sinergox) y Construcción de Series Base

### 1.1 Alcance de descarga e infraestructura reproducible
Se implementó un pipeline automatizado y cacheado anualmente en formato Parquet sobre la API pública de Sinergox (`pydataxm 0.3.19`) cubriendo **26 años completos** (`2000-01-01` a `2025-12-31`, es decir, **9,497 días** y **624 quincenas calendario**), mediante los módulos:
- [src/ingestion/xm_audit.py](../src/ingestion/xm_audit.py): auditoría del catálogo completo (`193` colecciones, `160` candidatas, `26` pares clave sondeados con 100% de respuesta real).
- [src/ingestion/xm_downloader.py](../src/ingestion/xm_downloader.py): descarga robusta en bloques anuales con reintentos y compactación diaria por planta para métricas por recurso.
- [src/ingestion/xm_aggregator.py](../src/ingestion/xm_aggregator.py): consolidación, empalmes regulatorios, cálculo causal de saltos y validación estricta frente al Contrato de Datos.

### 1.2 Clasificación del parque térmico y tratamiento de unidades
Para obtener la generación térmica histórica sin sesgos por plantas retiradas entre 2000 y 2025:
1. Se cruzó `Gene (Recurso)` (horario, en `kWh` $\to$ `GWh`) contra el catálogo actual `ListadoRecursos (Sistema)` (`2,530` registros).
2. Se complementó con muestreos anuales (`2005–2025`) de `ConsCombustibleMBTU (Recurso)` para identificar plantas térmicas históricas retiradas del listado vigente (ej. `CTM1`, `CTM2`, `TFL2`, `TFL3`), consolidando `2,537` códigos únicos en `data/raw/xm/resource_technology_map.csv` (**`91` recursos clasificados como `TERMICA`**).
3. Las series porcentuales `PorcVoluUtilDiar` y `PorcApor` reportadas por Sinergox en escala `0..1` fueron convertidas a escala `0..100%`. La `DispoDeclarada (Recurso)` (`kW` promedio horario) se sumó para obtener `avail_capacity_mw` en `MW`, y `DemaSIN (Sistema)` (`kWh`) se escaló a `GWh`.

### 1.3 Empalme regulatorio del Precio de Escasez y corrección de error manifiesto de captura
- **Precio de Escasez (`scarcity_price_daily`):** Sinergox registra `PrecEsca` desde el **`2006-12-01`** (inicio del Cargo por Confiabilidad, Res. CREG 071/2006), `PrecEscaAct` (Precio de Escasez de Activación, Res. CREG 140/2017) entre **`2017-12-01` y `2025-02-28`**, y `PrecEscaMarg` a partir del **`2025-03-01`**. El agregador empalma el umbral activo de liquidación de Obligaciones de Energía Firme (OEF) en cada tramo sin discontinuidades artificiales (`0` nulos desde `2006-12-01` hasta `2025-12-31`).
- **Corrección de enero de 2000 en volumen útil:** Se detectó que entre `2000-01-01` y `2000-01-31` (`31` días) Sinergox reporta `CapaUtilDiarEner` en `7.25 TWh` frente a `13.75 TWh` a partir de `2000-02-01`, produciendo valores anómalos de `140.6%–149.1%` pese a que `VoluUtilDiarEner` era continuo (`10.19 TWh` el 31-ene vs. `10.12 TWh` el 10-feb). Siguiendo el criterio metodológico de no eliminar extremos reales y corregir únicamente errores manifiestos de captura, esos 31 días fueron reescalados con la capacidad útil válida del `2000-02-01`. Desde `2000-02-01` hasta `2025-12-31` todos los registros se ubican en `[28.56%, 91.88%]`.

### 1.4 Tabla real de cobertura y calidad (`2000-01-01` a `2025-12-31`)

| Variable diaria (`xm_diario.parquet`) | Unidad | Inicio válido | Nulos crudos 2000–2025 (%) | Nulos finales post 2006-12 | Mínimo | Mediana | P90 | Máximo |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spot_price_daily` | COP/kWh | `2000-01-01` | 0 (0.000%) | 0 | 28.84 | 110.64 | 374.29 | 2,498.80 |
| `spot_price_std_h` | COP/kWh | `2000-01-01` | 0 (0.000%) | 0 | 0.00 | 13.52 | 56.81 | 741.97 |
| `spot_price_p90_h` | COP/kWh | `2000-01-01` | 0 (0.000%) | 0 | 31.52 | 125.20 | 450.10 | 2,675.65 |
| `reservoir_useful_pct` | % | `2000-01-01` | 0 (0.000%) | 0 | 28.56 | 69.01 | 83.45 | 91.88 |
| `inflows_pct_mean` | % | `2000-01-01` | 0 (0.000%) | 0 | 28.19 | 90.73 | 147.76 | 433.75 |
| `thermal_gen_gwh` | GWh/día | `2000-01-01` | 0 (0.000%) | 0 | 8.05 | 30.54 | 60.47 | 119.72 |
| `avail_capacity_mw` | MW | `2000-01-01` | 25 (0.263%) | 0 | 8,376.62 | 11,845.35 | 15,394.98 | 18,116.87 |
| `demand_sin_gwh` | GWh/día | `2000-01-01` | 0 (0.000%) | 0 | 86.79 | 163.54 | 217.13 | 249.80 |
| `scarcity_price_daily` | COP/kWh | `2006-12-01` | 2,526 (26.598%) | 0 | 214.57 | 454.41 | 1,019.37 | 1,790.95 |
| `contract_unreg_price_daily` | COP/kWh | `2000-01-01` | 0 (0.000%) | 0 | 40.48 | 110.46 | 275.05 | 339.45 |
| `contract_reg_price_daily` | COP/kWh | `2000-01-01` | 0 (0.000%) | 0 | 42.51 | 135.71 | 285.51 | 327.37 |

**Conclusión de cobertura:** La ventana **`2006-12-01` a `2025-12-31`** (`458` quincenas calendario, `6,971` días) cuenta con **0% de valores faltantes** en todas las variables de XM y captura íntegramente los tres grandes episodios de escasez (El Niño **2009–2010**, **2015–2016** y **2023–2024**).

---

## Sección 2 — Física del MEM, Mercado No Regulado y Caracterización de Saltos

### 2.1 Evidencia de la cadena causal física y umbral no lineal tipo CREG
Los datos reales confirman la transición de régimen por orden de mérito (figuras [fig1_creg_precio_vs_embalse.png](./figures/fig1_creg_precio_vs_embalse.png) y [fig3_cadena_hidro_termica_elnino.png](./figures/fig3_cadena_hidro_termica_elnino.png)):
- En quincenas fuera de ventanas El Niño (`Otro`), los aportes promedian **`102.02%`** de la media histórica, el volumen útil **`68.84%`**, la generación térmica **`492.11 GWh/quincena`** y el precio de bolsa nominal **`146.05 COP/kWh`**.
- Durante **El Niño 2009–10** (`22` quincenas), los aportes caen a **`74.01%`** y la térmica sube a **`932.78 GWh/quincena`**.
- Durante **El Niño 2015–16** (`30` quincenas), el volumen útil promedio baja a **`53.76%`** (mínimo quincenal `39.89%`), la térmica alcanza **`971.70 GWh/quincena`** (máximo `1,477.10 GWh`) y la bolsa promedia **`443.43 COP/kWh`** (máximo quincenal **`1,452.57 COP/kWh`**).
- Durante **El Niño 2023–24** (`26` quincenas), el embalse cae hasta un mínimo quincenal de **`30.34%`** (diario `28.56%` en abril de 2024), la térmica alcanza **`1,605.30 GWh/quincena`** y el precio promedio sube a **`598.55 COP/kWh`** — además, el estrés hidrológico rezagado se extiende hasta septiembre–noviembre de 2024, registrando el máximo diario de la muestra (`2,498.80 COP/kWh`, `1,692.27 COP/kWh` quincenal).
- Al normalizar por el Precio de Escasez ($P_{\text{bolsa}} / P_{\text{escasez}}$, invariante a la inflación), el percentil 90 por tramo de embalse permanece bajo para reservas altas (`>65%`) y supera la unidad (`ratio > 1.0`) cuando el volumen útil desciende hacia la zona crítica de **`40%–50%`**.

### 2.2 Mercado No Regulado frente al Mercado Regulado y la Bolsa
La comparación histórica ([fig2_bolsa_vs_contratos_no_regulado.png](./figures/fig2_bolsa_vs_contratos_no_regulado.png)) respalda directamente enfocar el proyecto en el **Mercado No Regulado**:
- En primeras diferencias quincenales ($\Delta P_{\text{bolsa}}$ vs. $\Delta P_{\text{contrato}}$), los cambios en el **Contrato No Regulado** exhiben una correlación de **`0.5828`** con los cambios en el precio de bolsa, frente a **`0.3542`** en el **Contrato Regulado** (reflejando la rigidez de las convocatorias públicas del mercado regulado frente a la renegociación bilateral del segmento no regulado).
- Asimismo, `contract_unreg_price[t]` presenta una correlación ligeramente superior con `spot_price_mean[t+1]` (`0.5908` vs. `0.5722` del regulado), validando su inclusión como variable candidata principal (y conservando el regulado para evaluar si su diferencial aporta señal adicional).

### 2.3 Caracterización de saltos diarios y justificación empírica de TVTP-MRS
El análisis causal de saltos diarios sin *data leakage* ([xm_jumps_summary.csv](./xm_jumps_summary.csv), [xm_el_nino_streaks.csv](./xm_el_nino_streaks.csv), [xm_markov_transitions_by_reservoir.csv](./xm_markov_transitions_by_reservoir.csv) y [fig4_clustering_rachas_y_transiciones_mrs.png](./figures/fig4_clustering_rachas_y_transiciones_mrs.png)) arroja tres resultados decisivos:

1. **Fuerte sobredispersión respecto a un proceso de Poisson:**
   - Para el umbral estadístico causal (`jump_days_p90`, media `3.27` días/quincena sobre `624` quincenas), la varianza es `26.52`, dando un **índice de sobredispersión $\text{Var}/\text{Media} = 8.11$** (frente a `1.00` de Poisson). El `60.1%` de las quincenas registra 0 días de salto, mientras las crisis saturan los `15–16` días completos.
   - Para el umbral regulatorio (`jump_days_scarcity`, `458` quincenas desde dic-2006), la sobredispersión asciende a **`13.03`** (con `211` días sobre el Precio de Escasez durante El Niño 2015–16 y `16` días dentro de la ventana oficial 2023–24, además de los eventos posteriores de oct–nov 2024).

2. **Persistencia en rachas prolongadas (clustering):**
   - La racha continua más larga bajo umbral P90 duró **`100 días`** consecutivos (`2015-09-19` a `2015-12-27`, El Niño 2015–16, máximo diario `1,942.69 COP/kWh`), seguida por rachas de **`60 días`** en `2023-08-29..2023-10-27` y `2024-09-10..2024-11-08` (máximo diario `2,498.80 COP/kWh`).

3. **Probabilidades de transición dependientes del nivel de embalse:**

| Tramo `% Volumen Útil` | $p_{01}$ (Normal $\to$ P90) | $p_{11}$ (Salto $\to$ P90) | Participación empírica P90 | $p_{01}$ (Normal $\to$ Escasez) | $p_{11}$ (Salto $\to$ Escasez) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `<35%` | 0.0845 | 0.8810 | 38.05% | 0.0183 | 0.5000 |
| `35-45%` | 0.0696 | 0.8726 | 39.20% | 0.0094 | 0.9107 |
| `45-55%` | 0.0429 | 0.8783 | 25.21% | 0.0025 | 0.9836 |
| `55-65%` | 0.0342 | 0.8810 | 23.43% | 0.0007 | 0.9792 |
| `>=65%` | 0.0334 | 0.8529 | 18.12% | 0.0018 | 0.9016 |

La probabilidad diaria de entrar en salto $p_{01}$ bajo umbral P90 **se multiplica por ~2.5x** al caer el embalse por debajo del 35% (`0.0334` $\to$ `0.0845`), mientras que la persistencia en salto $p_{11}$ se mantiene entre **`0.85` y `0.88`** (y `0.90–0.98` en el régimen de Precio de Escasez entre 35% y 65%). Esto valida cuantitativamente el uso de **TVTP-MRS dependiente de embalses** en la Fase 2.

---

## Sección 3 — Frontera de Integración Lista para el Día 11 (Acople con Persona B)

Quedan validados y congelados los artefactos de entrada que recibirá el script conjunto `merge_master_dataset.py` en cuanto Santiago entregue `data/interim/ext_quincenal.parquet`:
1. `data/interim/xm_diario.parquet` (`9,497` días $\times$ `12` columnas exactas de `XM_DIARIO_COLS`).
2. `data/interim/xm_quincenal.parquet` (`624` quincenas $\times$ `20` columnas exactas de `XM_QUINCENAL_COLS`).
3. Módulo parametrizado [src/eda/jumps_extractor.py](../src/eda/jumps_extractor.py): al pasar `ipp_daily` del DANE en el Día 11, recalculará automáticamente los umbrales `P90` y severidades sobre **pesos constantes deflactados por IPP** y regenerará las figuras deflactadas en un solo comando.
