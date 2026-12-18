# Pronóstico Physics-Informed del Precio de Bolsa del MEM Colombiano

Proyecto de Grado — Ingeniería en Energía y Sostenibilidad (UNAB, 2026)  
**Autores:** Andrés Felipe Maestre Badillo (Persona A) y Santiago Galvis Correa (Persona B)  
**Director:** Cesar Giovanni Acevedo Arenas

---

## Documentación de Referencia

1. **[reports/AVANCE_1_INFORME_INTEGRADO.md](./reports/AVANCE_1_INFORME_INTEGRADO.md)** — **Informe Técnico Integrado del Primer Avance** (auditoría XM + externas, dataset maestro deflactado por IPP, física del MEM y saltos, selección de variables por horizonte y primeros benchmarks *walk-forward*).
2. **[CONTEXTO_MAESTRO_PROYECTO_GRADO.md](./CONTEXTO_MAESTRO_PROYECTO_GRADO.md)** — Documento maestro autocontenido (*Single Source of Truth*) con el alcance oficial, enfoque en Mercado No Regulado, reglas anti-*leakage* y arquitectura de 4 pilares (PI-LSTM/GRU, TVTP-MRS de saltos, Chronos-2 y selección de variables por horizonte). *(Lectura obligatoria para cualquier persona o IA antes de programar).*
3. **[PLAN_PRIMER_AVANCE_15_DIAS.md](./PLAN_PRIMER_AVANCE_15_DIAS.md)** — División paralela de tareas, Contrato de Datos exacto y checklist de entregables para el Avance 1.
4. **[reports/avance1_parte_a_xm_fisica_y_saltos.md](./reports/avance1_parte_a_xm_fisica_y_saltos.md)** y **[reports/avance1_parte_b_seleccion_y_benchmarks.md](./reports/avance1_parte_b_seleccion_y_benchmarks.md)** — Informes individuales detallados de Persona A y Persona B.
4. **[reports/avance1_parte_b_seleccion_y_benchmarks.md](./reports/avance1_parte_b_seleccion_y_benchmarks.md)** — Resultados de la Parte B con datos reales: fuentes externas causales, dataset maestro deflactado, selección de variables por horizonte, walk-forward de benchmarks (normal y estrés ciego El Niño) y primer prototipo PI-GRU.
5. **[reports/persona_b_guia_modulos.md](./reports/persona_b_guia_modulos.md)** — Guía de una página de los módulos de la Parte B y cómo ejecutarlos.

---

## Guía Rápida de Arranque para Santiago (Persona B)

### 1. Clonar el repositorio y crear tu rama de trabajo
La rama `feat/persona-a-xm-saltos` ya incluye el código completo de Parte A, los tests y las tablas limpias `data/interim/xm_diario.parquet` y `data/interim/xm_quincenal.parquet`:

```powershell
git clone https://github.com/afmae556/Trabajo-grado-mem-forecast.git
cd Trabajo-grado-mem-forecast
git checkout feat/persona-a-xm-saltos
git checkout -b feat/persona-b-ext-modelos
```

### 2. Crear entorno virtual Python 3.12 e instalar dependencias
Se requiere **Python 3.12 (64-bit)** para mantener compatibilidad idéntica en ambos equipos.

Con `uv` (recomendado):
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Alternativa con `venv` + `pip` estándar:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

*(Nota: cuando vayas a probar la meta bonus de `Chronos-2` o el esqueleto PyTorch, descomenta e instala `torch`, `shap` y `chronos-forecasting` en `requirements.txt`.)*

### 3. Verificar que todo funciona igual
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Debe reportar **`7 passed`** (validando el Contrato de Datos, el archivo `data/processed/mock_quincenal.parquet` y los datos reales de XM en `data/interim/`).

---

## Estado de Persona B (rama `feat/persona-b-ext-modelos`)

Completado sobre la rama de Persona A, sin modificar sus archivos:

1. `src/ingestion/ext_downloader.py` → `data/interim/ext_quincenal.parquet` (ONI, ISE, IPP, Henry Hub, carbón y TRM, con rezagos de publicación causales).
2. `src/ingestion/merge_master_dataset.py` (Día 11) → `data/processed/master_quincenal.parquet` (458 quincenas, 2006-12 a 2025-12, deflactado por IPP) y `master_mensual.parquet` (conciliado con XM diario, max|Δ| ≈ 2·10⁻¹³).
3. `src/evaluation/` → walk-forward expansivo con prueba de estrés ciega, métricas (RMSE, MAE, MAPE, Pinball, cobertura, Winkler, Diebold–Mariano), runner de benchmarks y figuras.
4. `src/features/horizon_selection.py` → ADF/KPSS, ACF/PACF, CCF, información mutua, VIF, heatmaps y prueba del contrato No Regulado.
5. `src/models/` → Estacional Ingenuo, Persistencia, SARIMA, SARIMAX causal, Ridge directo, prototipo PI-GRU (pérdida física con `autograd`) y adaptador Chronos-2.

`pytest`: **50 passed** con `torch` instalado; sin `torch`, las pruebas de la red se omiten (1 skipped).
