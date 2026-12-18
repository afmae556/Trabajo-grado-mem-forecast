"""Auditoría real del catálogo y cobertura histórica de Sinergox (XM) vía pydataxm."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
import pandas as pd

try:
    from pydataxm import pydataxm
except ImportError:  # pragma: no cover
    import pydataxm  # type: ignore

CATALOG_PATH = Path("data/raw/xm/xm_collections_catalog.csv")
CANDIDATES_PATH = Path("data/raw/xm/xm_candidate_metrics.csv")
PROBE_CSV_PATH = Path("data/raw/xm/xm_probe_results.csv")
REPORT_PATH = Path("reports/xm_audit_report.md")

CATEGORY_PATTERNS: dict[str, list[str]] = {
    "1_precio_bolsa": ["PrecBols", "bolsa"],
    "2_volumen_util": ["VoluUtil", "PorcVolu", "embals"],
    "3_aportes_hidricos": ["AporEner", "PorcApor", "MediHist", "aportes"],
    "4_generacion": ["Gene", "GeneIdea", "termic", "hidrau"],
    "5_capacidad_disponible": ["Dispo", "CapaEfec", "CapEfec"],
    "6_demanda_sin": ["DemaSIN", "DemaReal", "DemaCome", "Demanda"],
    "7_precio_escasez": ["PrecEsca", "escasez"],
    "8_contratos_no_regulado_y_regulado": ["PrecPromCont", "ContNoRegu", "ContRegu", "CompBols", "contrato"],
    "9_combustibles_y_oferta_termica": ["PrecOfer", "Comb", "CERE", "Gas", "Carb"],
}

PROBE_YEARS = [2000, 2005, 2006, 2008, 2010, 2015, 2020, 2024, 2025]


def classify_metric(metric_id: str, metric_name: str, description: str) -> list[str]:
    """Asigna una o más categorías de interés según ID, nombre y descripción."""
    blob = f"{metric_id} {metric_name} {description}".lower()
    matched: list[str] = []
    for category, patterns in CATEGORY_PATTERNS.items():
        if any(p.lower() in blob for p in patterns):
            matched.append(category)
    return matched


CORE_PROBE_TARGETS: list[tuple[str, str]] = [
    ("PrecBolsNaci", "Sistema"),
    ("PPPrecBolsNaci", "Sistema"),
    ("PorcVoluUtilDiar", "Sistema"),
    ("VoluUtilDiarEner", "Sistema"),
    ("CapaUtilDiarEner", "Sistema"),
    ("PorcApor", "Sistema"),
    ("AporEner", "Sistema"),
    ("AporEnerMediHist", "Sistema"),
    ("Gene", "Sistema"),
    ("Gene", "Recurso"),
    ("DispoReal", "Recurso"),
    ("DispoCome", "Recurso"),
    ("DispoDeclarada", "Recurso"),
    ("CapEfecNeta", "Recurso"),
    ("DemaSIN", "Sistema"),
    ("DemaReal", "Sistema"),
    ("DemaComeNoReg", "Sistema"),
    ("PrecEsca", "Sistema"),
    ("PrecEscaAct", "Sistema"),
    ("PrecEscaPon", "Sistema"),
    ("PrecEscaMarg", "Sistema"),
    ("PrecPromContNoRegu", "Sistema"),
    ("PrecPromContRegu", "Sistema"),
    ("PrecPromCont", "Sistema"),
    ("CERE", "Sistema"),
    ("ListadoRecursos", "Agente"),
]


def select_probe_targets(candidates: pd.DataFrame) -> pd.DataFrame:
    """Selecciona únicamente los pares clave (MetricId, Entity) del núcleo del proyecto."""
    target_set = set(CORE_PROBE_TARGETS)
    mask = [
        (str(m), str(e)) in target_set
        for m, e in zip(candidates["MetricId"], candidates["Entity"])
    ]
    selected = (
        candidates.loc[mask]
        .drop_duplicates(subset=["MetricId", "Entity"])
        .reset_index(drop=True)
    )
    return selected


def probe_metric_year(
    api: pydataxm.ReadDB,
    metric_id: str,
    entity: str,
    metric_type: str,
    max_days: int,
    year: int,
) -> tuple[bool, int, list[str]]:
    """Consulta una ventana corta en un año dado para verificar disponibilidad real."""
    if "Lists" in str(metric_type):
        start_d = dt.date(year, 6, 1)
        end_d = dt.date(year, 6, 5)
    elif "Monthly" in str(metric_type):
        start_d = dt.date(year, 6, 1)
        end_d = dt.date(year, 6, min(30, max(1, int(max_days))))
    else:
        span = min(3, max(1, int(max_days)))
        start_d = dt.date(year, 6, 1)
        end_d = start_d + dt.timedelta(days=span - 1)

    try:
        df = api.request_data(metric_id, entity, start_d, end_d)
        if isinstance(df, pd.DataFrame) and not df.empty:
            return True, len(df), list(df.columns)
        return False, 0, []
    except Exception:
        return False, 0, []


def run_audit() -> None:
    """Ejecuta la auditoría completa del catálogo Sinergox y guarda resultados."""
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    api = pydataxm.ReadDB()
    catalog = api.get_collections()
    catalog.to_csv(CATALOG_PATH, index=False, encoding="utf-8")

    # Filtrar métricas relevantes
    categories_col: list[str] = []
    keep_mask: list[bool] = []
    for _, row in catalog.iterrows():
        cats = classify_metric(
            str(row.get("MetricId", "")),
            str(row.get("MetricName", "")),
            str(row.get("MetricDescription", "")),
        )
        categories_col.append(";".join(cats))
        keep_mask.append(len(cats) > 0)

    candidates = catalog.loc[keep_mask].copy()
    candidates["MatchedCategories"] = [c for c, k in zip(categories_col, keep_mask) if k]
    candidates.to_csv(CANDIDATES_PATH, index=False, encoding="utf-8")

    targets = select_probe_targets(candidates)
    print(f"Sondeando {len(targets)} pares clave en Sinergox...", flush=True)
    probe_rows: list[dict[str, object]] = []

    for idx, row in targets.iterrows():
        metric_id = str(row["MetricId"])
        entity = str(row["Entity"])
        metric_type = str(row["Type"])
        max_days = int(row["MaxDays"]) if pd.notna(row["MaxDays"]) else 31
        units = str(row.get("MetricUnits", ""))
        metric_name = str(row.get("MetricName", ""))
        cats = str(row.get("MatchedCategories", ""))

        available_years: list[int] = []
        sample_cols: list[str] = []
        sample_rows = 0

        years_to_probe = [2024] if "Lists" in metric_type else PROBE_YEARS
        for year in years_to_probe:
            ok, nrows, cols = probe_metric_year(api, metric_id, entity, metric_type, max_days, year)
            if ok:
                available_years.append(year)
                if not sample_cols:
                    sample_cols = cols
                    sample_rows = nrows
            time.sleep(0.05)

        print(f"  [{idx + 1}/{len(targets)}] {metric_id} ({entity}) -> años OK: {available_years}", flush=True)

        probe_rows.append(
            {
                "MetricId": metric_id,
                "MetricName": metric_name,
                "Entity": entity,
                "Type": metric_type,
                "MaxDays": max_days,
                "MetricUnits": units,
                "MatchedCategories": cats,
                "EarliestProbedYear": min(available_years) if available_years else None,
                "LatestProbedYear": max(available_years) if available_years else None,
                "ProbedYearsOk": ",".join(str(y) for y in available_years),
                "SampleRows": sample_rows,
                "ReturnedColumns": ",".join(sample_cols),
            }
        )

    probe_df = pd.DataFrame(probe_rows)
    probe_df.to_csv(PROBE_CSV_PATH, index=False, encoding="utf-8")

    # Generar reporte Markdown
    lines: list[str] = [
        "# Auditoría del Catálogo Sinergox (XM) vía `pydataxm`",
        "",
        f"- **Fecha de ejecución:** {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Total de colecciones en catálogo:** {len(catalog)}",
        f"- **Métricas candidatas filtradas:** {len(candidates)}",
        f"- **Pares `(MetricId, Entity)` sondeados:** {len(probe_df)}",
        f"- **Años de sondeo probados:** {', '.join(str(y) for y in PROBE_YEARS)} (ventana junio 1–5 o junio completo mensual)",
        "",
        "## 1. Resumen de métricas confirmadas con datos reales",
        "",
        "| Categoría(s) | MetricId | Entity | Type | MaxDays | Unidades | Primer año sondeado | Último año sondeado | Columnas devueltas |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |",
    ]

    ok_df = probe_df[probe_df["EarliestProbedYear"].notna()].sort_values(
        ["MatchedCategories", "MetricId", "Entity"]
    )
    for _, r in ok_df.iterrows():
        cols_short = str(r["ReturnedColumns"])
        if len(cols_short) > 65:
            cols_short = cols_short[:62] + "..."
        lines.append(
            f"| {r['MatchedCategories']} | `{r['MetricId']}` | `{r['Entity']}` | {r['Type']} | "
            f"{int(r['MaxDays'])} | {r['MetricUnits']} | {int(r['EarliestProbedYear'])} | "
            f"{int(r['LatestProbedYear'])} | `{cols_short}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Pares sondeados sin respuesta en los años de prueba",
            "",
            "| Categoría(s) | MetricId | Entity | Type | Notas |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    empty_df = probe_df[probe_df["EarliestProbedYear"].isna()]
    if empty_df.empty:
        lines.append("| - | - | - | - | Todos los pares sondeados devolvieron datos |")
    else:
        for _, r in empty_df.iterrows():
            lines.append(
                f"| {r['MatchedCategories']} | `{r['MetricId']}` | `{r['Entity']}` | {r['Type']} | Sin filas en años sondeados (puede requerir filtro o entidad distinta) |"
            )

    lines.extend(
        [
            "",
            "## 3. Archivos generados",
            f"- Catálogo completo: `{CATALOG_PATH}`",
            f"- Candidatas filtradas: `{CANDIDATES_PATH}`",
            f"- Resultados de sondas: `{PROBE_CSV_PATH}`",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Auditoría XM completada: {len(ok_df)} pares con datos de {len(probe_df)} sondeados.")
    print(f"Reporte guardado en: {REPORT_PATH}")


if __name__ == "__main__":
    run_audit()
