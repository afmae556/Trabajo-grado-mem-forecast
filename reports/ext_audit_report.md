# Auditoría de Fuentes Externas (Persona B) — NOAA, DANE y Combustibles

**Responsable:** Santiago Galvis Correa (Persona B) · **Rama:** `feat/persona-b-ext-modelos`
**Script:** `src/ingestion/ext_downloader.py` · **Salida:** `data/interim/ext_quincenal.parquet` (13 columnas exactas de `EXT_QUINCENAL_COLS`)
**Tabla detallada:** `reports/ext_coverage_quality_table.csv`

## 1. Resultado

- **498 quincenas, de `2005-04-Q1` a `2025-12-Q2`, con 0 nulos** en las 13 columnas. La ventana arranca en 2005-04 porque el ISE del DANE empieza en enero de 2005 y tiene rezago de publicación. La ventana obligatoria (`2006-12-Q1` a `2025-12-Q2`, 458 quincenas) queda cubierta completa.
- Al unirla con `xm_quincenal.parquet`, la cadena física ya se ve en los datos. Spearman del ONI causal contra los aportes hídricos: **−0.59**; contra la generación térmica: **+0.51**; contra el precio de bolsa: **+0.43**.

## 2. Fuentes y unidades

| Columna | Fuente | Unidad | Cobertura mensual |
|---|---|---|---|
| `oni` | NOAA CPC `oni.ascii.txt` | °C (anomalía Niño 3.4) | 1950 a la fecha |
| `ise_raw`, `ise_lag2m` | DANE ISE, anexo 9 actividades, **Cuadro 2 (ajustado por estacionalidad y calendario)** | índice 2015 = 100 | 2005-01 a 2026-09 |
| `ipp_index` | DANE IPP históricos, **Oferta Interna total** (deflactor que usa la CREG) | índice dic-2014 = 100 | 1999-06 a 2026-11 |
| `gas_price` | Henry Hub spot (FRED `MHHNGSP`) × TRM | **COP/MMBtu** | 1997 a la fecha |
| `coal_price` | Carbón térmico Australia (FRED `PCOALAUUSDM`, IMF/World Bank) × TRM | **COP/t** | 1990 a la fecha |
| TRM (en extras) | FRED `COLCCUSMA02STM` (OECD, promedio mensual) | COP/USD | 1957 a la fecha |

Los combustibles se guardan en **pesos** para que la deflactación por IPP del Día 11 sea coherente, porque el IPP es un índice en COP. Las versiones en USD y la TRM quedan en `data/interim/ext_quincenal_extras.parquet`.

## 3. Reglas de causalidad (anti-leakage)

Cada valor entra en la quincena **solo cuando ya estaba publicado**:

| Variable | Q1 del mes M (días 1–15) | Q2 del mes M (días 16–fin) | Calendario real de publicación |
|---|---|---|---|
| `oni` | trimestre centrado en M−3 | trimestre centrado en M−2 | CPC publica el trimestre centrado en *c* hacia los días 3–10 de *c*+2 |
| `oni_delta_3m` | `oni(t) − oni(t−6 quincenas)` sobre el ONI causal | igual | — |
| `ise_lag2m` | ISE de M−3 | ISE de M−2 | DANE publica el mes *m* hacia el día 15–17 de *m*+2 (p. ej., sep-2026 se publicó el 17-nov-2026) |
| `gas_price`, `coal_price` | promedio de M−1 | promedio de M−1 | El promedio de M solo se conoce al cerrar M |
| `ipp_index` | IPP de M | IPP de M | **Contemporáneo: solo para deflactar** precios ya realizados |
| `ise_raw` | ISE de M | ISE de M | **Contemporáneo: no usar como feature** |

El rezago acordado de 2 meses (4 quincenas) es el **mínimo**. En Q1 se agrega un mes más, porque en los primeros días del mes el dato de M−2 todavía no ha salido. `tests/test_no_leakage.py` lo verifica: si se perturba el futuro, ninguna quincena pasada cambia.

## 4. Puntos para validar con el director

1. **Proxy de combustibles:** se usan referencias internacionales (Henry Hub y carbón australiano) porque no hay una serie pública, continua y nacional de precio de gas para generación desde 2005. Hay que confirmar si basta como proxy del costo térmico marginal o si se prefiere probar más adelante una serie nacional (p. ej., UPME/Gestor del Mercado de Gas, desde 2015).
2. **ISE desestacionalizado vs. original:** se usa el desestacionalizado porque la estacionalidad ya la capturan `sin_season`/`cos_season`.
3. **IPP de Oferta Interna vs. Producción Nacional:** se usa Oferta Interna, el que aplica la regulación CREG.
