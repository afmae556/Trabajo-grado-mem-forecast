# Auditoría del Catálogo Sinergox (XM) vía `pydataxm`

- **Fecha de ejecución:** 2026-12-03 21:25:10
- **Total de colecciones en catálogo:** 193
- **Métricas candidatas filtradas:** 160
- **Pares `(MetricId, Entity)` sondeados:** 26
- **Años de sondeo probados:** 2000, 2005, 2006, 2008, 2010, 2015, 2020, 2024, 2025 (ventana junio 1–5 o junio completo mensual)

## 1. Resumen de métricas confirmadas con datos reales

| Categoría(s) | MetricId | Entity | Type | MaxDays | Unidades | Primer año sondeado | Último año sondeado | Columnas devueltas |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| 1_precio_bolsa | `PPPrecBolsNaci` | `Sistema` | DailyEntities | 31 | COP/kWh | 2000 | 2025 | `Id,Value,Date` |
| 1_precio_bolsa;4_generacion;9_combustibles_y_oferta_termica | `CERE` | `Sistema` | MonthlyEntities | 731 | COP/kWh | 2000 | 2025 | `Id,Value,Date` |
| 1_precio_bolsa;6_demanda_sin | `PrecBolsNaci` | `Sistema` | HourlyEntities | 31 | COP/kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 2_volumen_util | `CapaUtilDiarEner` | `Sistema` | DailyEntities | 31 | kWh | 2000 | 2025 | `Id,Value,Date` |
| 2_volumen_util | `PorcVoluUtilDiar` | `Sistema` | DailyEntities | 31 | % | 2000 | 2025 | `Id,Value,Date` |
| 2_volumen_util | `VoluUtilDiarEner` | `Sistema` | DailyEntities | 31 | kWh | 2000 | 2025 | `Id,Value,Date` |
| 2_volumen_util;3_aportes_hidricos | `AporEner` | `Sistema` | DailyEntities | 31 | kWh | 2000 | 2025 | `Id,Value,Date` |
| 2_volumen_util;3_aportes_hidricos | `PorcApor` | `Sistema` | DailyEntities | 31 | % | 2000 | 2025 | `Id,Value,Date` |
| 3_aportes_hidricos;5_capacidad_disponible | `AporEnerMediHist` | `Sistema` | DailyEntities | 31 | kWh | 2000 | 2025 | `Id,Value,Date` |
| 4_generacion | `Gene` | `Recurso` | HourlyEntities | 31 | kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 4_generacion | `Gene` | `Sistema` | HourlyEntities | 31 | kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 4_generacion | `ListadoRecursos` | `Agente` | ListsEntities | 731 |  | 2024 | 2024 | `Id,Values_code1,Values_code2,Values_Value,Date` |
| 4_generacion;5_capacidad_disponible | `CapEfecNeta` | `Recurso` | DailyEntities | 31 | kW | 2000 | 2025 | `Id,Code,Value,Date` |
| 4_generacion;5_capacidad_disponible | `DispoCome` | `Recurso` | HourlyEntities | 31 | kW | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 4_generacion;5_capacidad_disponible | `DispoDeclarada` | `Recurso` | HourlyEntities | 31 | kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 4_generacion;5_capacidad_disponible | `DispoReal` | `Recurso` | HourlyEntities | 31 | kW | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 4_generacion;6_demanda_sin | `DemaComeNoReg` | `Sistema` | HourlyEntities | 31 | kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 4_generacion;6_demanda_sin | `DemaSIN` | `Sistema` | DailyEntities | 31 | kWh | 2000 | 2025 | `Id,Value,Date` |
| 6_demanda_sin | `DemaReal` | `Sistema` | HourlyEntities | 31 | kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 7_precio_escasez | `PrecEscaAct` | `Sistema` | DailyEntities | 31 | COP/kWh | 2020 | 2024 | `Id,Value,Date` |
| 7_precio_escasez | `PrecEscaMarg` | `Sistema` | DailyEntities | 31 | COP/kWh | 2020 | 2025 | `Id,Value,Date` |
| 7_precio_escasez | `PrecEscaPon` | `Sistema` | DailyEntities | 31 | COP/kWh | 2020 | 2025 | `Id,Value,Date` |
| 7_precio_escasez;9_combustibles_y_oferta_termica | `PrecEsca` | `Sistema` | DailyEntities | 31 | COP/kWh | 2008 | 2025 | `Id,Value,Date` |
| 8_contratos_no_regulado_y_regulado | `PrecPromCont` | `Sistema` | DailyEntities | 31 | COP/kWh | 2000 | 2025 | `Id,Value,Date` |
| 8_contratos_no_regulado_y_regulado | `PrecPromContNoRegu` | `Sistema` | HourlyEntities | 31 | COP/kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |
| 8_contratos_no_regulado_y_regulado | `PrecPromContRegu` | `Sistema` | HourlyEntities | 31 | COP/kWh | 2000 | 2025 | `Id,Values_code,Values_Hour01,Values_Hour02,Values_Hour03,Value...` |

## 2. Pares sondeados sin respuesta en los años de prueba

| Categoría(s) | MetricId | Entity | Type | Notas |
| :--- | :--- | :--- | :--- | :--- |
| - | - | - | - | Todos los pares sondeados devolvieron datos |

## 3. Archivos generados
- Catálogo completo: `data\raw\xm\xm_collections_catalog.csv`
- Candidatas filtradas: `data\raw\xm\xm_candidate_metrics.csv`
- Resultados de sondas: `data\raw\xm\xm_probe_results.csv`