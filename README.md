# Pronóstico Physics-Informed del Precio de Bolsa del MEM Colombiano

Proyecto de Grado — Ingeniería en Energía y Sostenibilidad (UNAB, 2026)  
**Autores:** Andrés Felipe Maestre Badillo (Persona A) y Santiago Galvis Correa (Persona B)  
**Director:** Cesar Giovanni Acevedo Arenas

---

## Documentación de Referencia

1. **[CONTEXTO_MAESTRO_PROYECTO_GRADO.md](./CONTEXTO_MAESTRO_PROYECTO_GRADO.md)** — Documento maestro autocontenido (*Single Source of Truth*) con el alcance oficial, enfoque en Mercado No Regulado, reglas anti-*leakage* y arquitectura de 4 pilares (PI-LSTM/GRU, TVTP-MRS de saltos, Chronos-2 y selección de variables por horizonte). *(Lectura obligatoria para cualquier persona o IA antes de programar).*
2. **[PLAN_PRIMER_AVANCE_15_DIAS.md](./PLAN_PRIMER_AVANCE_15_DIAS.md)** — División paralela de tareas, Contrato de Datos exacto y checklist de entregables para el Avance 1.
3. **[reports/avance1_parte_a_xm_fisica_y_saltos.md](./reports/avance1_parte_a_xm_fisica_y_saltos.md)** — Resultados ya completados de la Parte A (auditoría XM Sinergox 2000–2025, Mercado No Regulado, caracterización de saltos y figuras a 300 DPI).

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

## Siguientes pasos de Persona B
1. Implementar `src/ingestion/ext_downloader.py` (NOAA ONI, DANE ISE con rezago de 2 meses + IPP deflactor, precios de gas y carbón) y generar `data/interim/ext_quincenal.parquet` cumpliendo `EXT_QUINCENAL_COLS` en `src/utils/data_contract.py`.
2. Construir el motor *walk-forward* (`src/evaluation/`), la selección de variables por horizonte (`src/features/`) y los modelos *baseline* (`Estacional Ingenuo`, `SARIMA`, `SARIMAX`) sobre `data/processed/mock_quincenal.parquet`.
3. Hacer `git push -u origin feat/persona-b-ext-modelos` para el acople conjunto del Día 11 (`merge_master_dataset.py`).
