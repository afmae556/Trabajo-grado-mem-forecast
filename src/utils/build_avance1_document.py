"""Generador reproducible de los dos informes académicos del Primer Avance (PDF y DOCX).

Produce dos documentos independientes en estética académica monocromática (negro sobre blanco,
tipografía Times New Roman y tablas estilo booktabs), leyendo todas las cifras directamente
desde los archivos CSV, JSON y figuras PNG (300 DPI) verificados en ``reports/``:

1. ``reports/Avance_1_Informe_Detallado_MEM.{pdf,docx}`` — Informe técnico completo.
2. ``reports/Avance_1_Informe_Resumido_MEM.{pdf,docx}`` — Síntesis ejecutiva académica para el director.

Uso::

    python -m src.utils.build_avance1_document --variant all
    python -m src.utils.build_avance1_document --variant detailed
    python -m src.utils.build_avance1_document --variant summary
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
BENCH_DIR = REPORTS_DIR / "benchmarks"
HS_DIR = REPORTS_DIR / "horizon_selection"
HS_DIFF_DIR = REPORTS_DIR / "horizon_selection_diff"

DET_PDF = REPORTS_DIR / "Avance_1_Informe_Detallado_MEM.pdf"
DET_DOCX = REPORTS_DIR / "Avance_1_Informe_Detallado_MEM.docx"
SUM_PDF = REPORTS_DIR / "Avance_1_Informe_Resumido_MEM.pdf"
SUM_DOCX = REPORTS_DIR / "Avance_1_Informe_Resumido_MEM.docx"

EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]

HORIZONS = ["15d", "1m", "2m", "3m", "6m"]
MODEL_ORDER = ["SeasonalNaive", "NaiveLast", "SARIMA", "SARIMAX", "RidgeDirecto", "GRU", "PI-GRU"]
PROBABILISTIC_MODELS = ["SARIMA", "SARIMAX", "GRU", "PI-GRU"]


# ---------------------------------------------------------------------------
# AST declarativo compartido entre HTML/PDF y DOCX
# ---------------------------------------------------------------------------

@dataclass
class CoverPage:
    institution: str
    faculty: str
    program: str
    doc_label: str
    title: str
    subtitle_en: str
    meta_rows: list[tuple[str, str]]
    place_date: str


@dataclass
class SummaryHeader:
    institution: str
    faculty_program: str
    doc_label: str
    title: str
    subtitle_en: str
    meta_rows: list[tuple[str, str]]


@dataclass
class TocBlock:
    title: str
    items: list[str]


@dataclass
class Heading:
    level: Literal[1, 2, 3]
    text: str


@dataclass
class Paragraph:
    text: str
    no_indent: bool = True


@dataclass
class ListBlock:
    items: list[str]
    ordered: bool = False


@dataclass
class Equation:
    number: str
    lines: list[str]


@dataclass
class CodeBlock:
    text: str


@dataclass
class TableBlock:
    caption: str
    headers: list[str]
    rows: list[list[str]]
    alignments: list[Literal["l", "r", "c"]]
    note: str = ""
    font_pt: float = 8.2
    col_widths_pct: list[float] | None = None
    col_widths_in: list[float] | None = None
    section_rows: set[int] = field(default_factory=set)
    bold_rows: set[int] = field(default_factory=set)


@dataclass
class FigureBlock:
    caption: str
    path: Path
    max_h_px: int = 270
    docx_width_in: float = 5.6


@dataclass
class PageBreak:
    pass


Block = (
    CoverPage
    | SummaryHeader
    | TocBlock
    | Heading
    | Paragraph
    | ListBlock
    | Equation
    | CodeBlock
    | TableBlock
    | FigureBlock
    | PageBreak
)


# ---------------------------------------------------------------------------
# Parser de marcado en línea: **negrita**, *cursiva*, `código`, _{sub}, ^{sup}
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"(\*\*[^*]+?\*\*|`[^`]+?`|\*[^*]+?\*|_\{[^}]+?\}|\^\{[^}]+?\})"
)


def _tokenize_inline(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    for match in _TOKEN_RE.finditer(text):
        if match.start() > pos:
            tokens.append(("text", text[pos : match.start()]))
        tok = match.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            tokens.append(("bold", tok[2:-2]))
        elif tok.startswith("`") and tok.endswith("`"):
            tokens.append(("code", tok[1:-1]))
        elif tok.startswith("*") and tok.endswith("*"):
            tokens.append(("italic", tok[1:-1]))
        elif tok.startswith("_{") and tok.endswith("}"):
            tokens.append(("sub", tok[2:-1]))
        elif tok.startswith("^{") and tok.endswith("}"):
            tokens.append(("sup", tok[2:-1]))
        pos = match.end()
    if pos < len(text):
        tokens.append(("text", text[pos:]))
    return tokens


def _to_html(text: str) -> str:
    parts: list[str] = []
    for kind, content in _tokenize_inline(text):
        esc = html.escape(content)
        if kind == "bold":
            parts.append(f"<strong>{esc}</strong>")
        elif kind == "italic":
            parts.append(f"<em>{esc}</em>")
        elif kind == "code":
            parts.append(f"<code>{esc}</code>")
        elif kind == "sub":
            parts.append(f"<sub>{esc}</sub>")
        elif kind == "sup":
            parts.append(f"<sup>{esc}</sup>")
        else:
            parts.append(esc)
    return "".join(parts)


def _set_run_font(run, font_name: str, size_pt: float | None = None, color_rgb: tuple[int, int, int] = (0, 0, 0)) -> None:
    run.font.name = font_name
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    run.font.color.rgb = RGBColor(*color_rgb)
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), font_name)
    r_fonts.set(qn("w:hAnsi"), font_name)
    r_fonts.set(qn("w:cs"), font_name)


def _add_inline_runs(
    paragraph,
    text: str,
    *,
    base_size_pt: float = 10.0,
    base_bold: bool = False,
    base_italic: bool = False,
    color_rgb: tuple[int, int, int] = (0, 0, 0),
) -> None:
    for kind, content in _tokenize_inline(text):
        run = paragraph.add_run(content)
        if kind == "code":
            _set_run_font(run, "Consolas", size_pt=max(base_size_pt - 1.0, 7.2), color_rgb=color_rgb)
            run.bold = base_bold
            run.italic = base_italic
        else:
            _set_run_font(run, "Times New Roman", size_pt=base_size_pt, color_rgb=color_rgb)
            run.bold = base_bold or (kind == "bold")
            run.italic = base_italic or (kind == "italic")
            if kind == "sub":
                run.font.subscript = True
            elif kind == "sup":
                run.font.superscript = True


# ---------------------------------------------------------------------------
# Carga de datos verificados en reports/
# ---------------------------------------------------------------------------

def _fmt_num(val: float, decimals: int = 2) -> str:
    if pd.isna(val):
        return "—"
    return f"{float(val):,.{decimals}f}"


def _fmt_p(val: float) -> str:
    if pd.isna(val):
        return "—"
    v = float(val)
    if v < 0.001:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _load_data() -> dict[str, object]:
    with (HS_DIR / "selected_features_by_horizon.json").open(encoding="utf-8") as f:
        sel_lvl = json.load(f)
    with (HS_DIFF_DIR / "selected_features_by_horizon.json").open(encoding="utf-8") as f:
        sel_diff = json.load(f)
    with (BENCH_DIR / "sarima_order.json").open(encoding="utf-8") as f:
        sarima_order = json.load(f)

    return {
        "xm_cov": pd.read_csv(REPORTS_DIR / "xm_coverage_quality_table.csv"),
        "ext_cov": pd.read_csv(REPORTS_DIR / "ext_coverage_quality_table.csv"),
        "episodes": pd.read_csv(REPORTS_DIR / "xm_episode_comparison_nominal_vs_real.csv"),
        "jumps_real": pd.read_csv(REPORTS_DIR / "xm_jumps_summary_real.csv"),
        "mrs_real": pd.read_csv(REPORTS_DIR / "xm_markov_transitions_by_reservoir_real.csv"),
        "adf_kpss": pd.read_csv(HS_DIR / "stationarity_adf_kpss.csv"),
        "vif": pd.read_csv(HS_DIR / "vif.csv"),
        "ccf": pd.read_csv(HS_DIR / "ccf_by_horizon.csv"),
        "sel_lvl": sel_lvl,
        "sel_diff": sel_diff,
        "unreg_metrics": pd.read_csv(HS_DIR / "contract_unreg_test_metrics.csv"),
        "unreg_dm": pd.read_csv(HS_DIR / "contract_unreg_test_dm.csv"),
        "sarima_order": sarima_order,
        "metrics_norm": pd.read_csv(BENCH_DIR / "metrics_normal.csv"),
        "metrics_ciego": pd.read_csv(BENCH_DIR / "metrics_ciego.csv"),
        "reg_norm": pd.read_csv(BENCH_DIR / "metrics_regime_normal.csv"),
        "reg_ciego": pd.read_csv(BENCH_DIR / "metrics_regime_ciego.csv"),
        "dm_norm": pd.read_csv(BENCH_DIR / "dm_pares_clave_normal.csv"),
        "dm_ciego": pd.read_csv(BENCH_DIR / "dm_pares_clave_ciego.csv"),
        "dm_naive_norm": pd.read_csv(BENCH_DIR / "dm_vs_seasonal_naive_normal.csv"),
        "dm_naive_ciego": pd.read_csv(BENCH_DIR / "dm_vs_seasonal_naive_ciego.csv"),
    }


def _pivot_metric(df: pd.DataFrame, value_col: str, models: list[str] = MODEL_ORDER) -> pd.DataFrame:
    piv = df.pivot(index="model", columns="horizonte", values=value_col)
    return piv.reindex([m for m in models if m in piv.index])[HORIZONS]


# ---------------------------------------------------------------------------
# Construcción de bloques de tablas reutilizables
# ---------------------------------------------------------------------------

def _table_objectives() -> TableBlock:
    return TableBlock(
        caption="**Tabla 1.** Estado de cumplimiento frente a los objetivos específicos de la propuesta.",
        headers=["Objetivo específico", "Actividades ejecutadas en el Avance 1", "Estado"],
        rows=[
            [
                "OE1: Ingesta y preparación de series públicas (XM, NOAA, DANE)",
                "Descarga automatizada de Sinergox (2000–2025, 9,497 días), ONI de NOAA, ISE/IPP del DANE, combustibles internacionales convertidos a COP vía TRM y deflación a pesos de diciembre de 2025. Dataset maestro de 458 quincenas y 229 meses sin nulos.",
                "Completado (100%)",
            ],
            [
                "OE2: Desarrollo de modelos DL (LSTM/GRU) y comparación frente a Naïve y SARIMA/X",
                "Motor walk-forward causal sin fuga temporal; evaluación de SeasonalNaive, NaiveLast, SARIMA(1,1,2), SARIMAX causal, RidgeDirecto, GRU y PI-GRU; adaptador Chronos-2 implementado y validado con pruebas unitarias.",
                "Baselines completados; prototipos neuronales evaluados",
            ],
            [
                "OE3: Validación (RMSE, MAE, MAPE), estrés El Niño e importancia de variables",
                "Métricas globales, submuestra El Niño (2015–16 y 2023–24), prueba ciega sin El Niño, pruebas de Diebold–Mariano y selección de variables por horizonte (15d a 6m) en niveles y primeras diferencias.",
                "En ejecución (pendiente SHAP completo y ajuste TVTP-MRS en Fase 2)",
            ],
        ],
        alignments=["l", "l", "l"],
        font_pt=8.2,
        col_widths_pct=[28.0, 52.0, 20.0],
        col_widths_in=[1.9, 3.6, 1.4],
    )


def _table_episodes(episodes: pd.DataFrame, caption: str) -> TableBlock:
    rows: list[list[str]] = []
    for _, r in episodes.iterrows():
        rows.append([
            str(r["episode"]),
            str(int(r["n_quincenas"])),
            f"{r['spot_mean_nom']:,.1f} / {r['spot_max_nom']:,.1f}",
            f"{r['spot_mean_real_dic2025']:,.1f} / {r['spot_max_real_dic2025']:,.1f}",
            f"{r['contract_unreg_mean_real_dic2025']:,.1f}",
            f"{r['reservoir_mean_pct']:.1f}% ({r['reservoir_min_pct']:.1f}%)",
            f"{r['thermal_gen_mean_gwh']:,.1f}",
            f"{r['jump_days_p90_real_mean']:.2f}",
        ])
    return TableBlock(
        caption=caption,
        headers=[
            "Episodio / régimen",
            "Quinc.",
            "Bolsa nom. prom. / máx.",
            "Bolsa real prom. / máx.",
            "Cont. No Reg. real",
            "Embalse prom. (mín.)",
            "Térmica (GWh/q)",
            "Días salto P90/q",
        ],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r", "r", "r"],
        note="Nota. Precios expresados en COP/kWh; la columna real y el Contrato No Regulado están deflactados por IPP de Oferta Interna base diciembre de 2025. Los saltos P90 corresponden al umbral causal diario en pesos constantes.",
        font_pt=7.7,
        col_widths_pct=[20.0, 6.5, 14.5, 14.5, 10.5, 13.0, 10.5, 10.5],
        col_widths_in=[1.42, 0.45, 1.0, 1.0, 0.72, 0.92, 0.72, 0.72],
    )


def _table_xm_cov(xm_cov: pd.DataFrame) -> TableBlock:
    rows: list[list[str]] = []
    for _, r in xm_cov.iterrows():
        rows.append([
            f"`{r['variable']}`",
            str(r["unit"]),
            str(r["first_valid_date"]),
            f"{int(r['raw_nulls_2000_2025'])} ({r['raw_null_pct_2000_2025']:.2f}%)",
            str(int(r["final_nulls_2006_12_2025"])),
            _fmt_num(r["min_val"], 2),
            _fmt_num(r["median_val"], 2),
            _fmt_num(r["p90_val"], 2),
            _fmt_num(r["max_val"], 2),
        ])
    return TableBlock(
        caption="**Tabla 2.** Auditoría y estadísticas descriptivas de las 11 variables diarias de XM Sinergox (2000-01-01 a 2025-12-31).",
        headers=[
            "Variable diaria (`xm_diario`)",
            "Unidad",
            "Inicio",
            "Nulos crudos 00–25",
            "Nulos 06–25",
            "Mín.",
            "Mediana",
            "P90",
            "Máx.",
        ],
        rows=rows,
        alignments=["l", "l", "c", "r", "r", "r", "r", "r", "r"],
        note="Nota. `scarcity_price_daily` inicia el 2006-12-01 (Res. CREG 071/2006). Los valores monetarios de esta tabla corresponden a pesos nominales del día observado.",
        font_pt=7.3,
        col_widths_in=[1.88, 0.56, 0.72, 0.94, 0.56, 0.55, 0.55, 0.55, 0.64],
    )


def _table_ext_cov(ext_cov: pd.DataFrame) -> TableBlock:
    rows: list[list[str]] = []
    for _, r in ext_cov.iterrows():
        rows.append([
            f"`{r['variable']}`",
            str(r["fuente"]),
            str(r["unidad"]),
            str(r["regla_causal"]),
            f"{r['mensual_inicio']} a {r['mensual_fin']} ({int(r['mensual_n'])})",
            f"{_fmt_num(r['min'], 2)} / {_fmt_num(r['mediana'], 2)} / {_fmt_num(r['max'], 2)}",
        ])
    return TableBlock(
        caption="**Tabla 3.** Fuentes externas consolidadas, reglas de publicación causal y rangos observados (2005-04-Q1 a 2025-12-Q2, 498 quincenas y 0 nulos).",
        headers=["Variable", "Fuente oficial", "Unidad", "Regla causal en el mes M", "Cobertura mensual", "Mín. / Med. / Máx."],
        rows=rows,
        alignments=["l", "l", "l", "l", "l", "r"],
        note="Nota. Las últimas cinco filas corresponden a variables auxiliares guardadas en `ext_quincenal_extras.parquet` para trazabilidad y verificación de deflación.",
        font_pt=7.5,
        col_widths_in=[1.05, 1.55, 0.85, 1.45, 0.95, 1.10],
    )


def _table_jumps(jumps: pd.DataFrame) -> TableBlock:
    rows: list[list[str]] = []
    for _, r in jumps.iterrows():
        label = "P90 real IPP" if str(r["metric"]) == "jump_days_p90_real" else "Precio de Escasez"
        rows.append([
            label,
            str(r["scope"]),
            str(int(r["n_quincenas"])),
            str(int(r["total_jump_days"])),
            _fmt_num(r["mean_days_per_quincena"], 2),
            _fmt_num(r["var_days_per_quincena"], 2),
            _fmt_num(r["overdispersion_index_var_div_mean"], 2),
            f"{r['pct_zero_jump_quincenas']:.1f}%",
            str(int(r["max_jump_days_in_quincena"])),
        ])
    return TableBlock(
        caption="**Tabla 5.** Conteo de días con salto por quincena e índice de sobredispersión sobre precios reales IPP (2006-12 a 2025-12).",
        headers=["Umbral", "Ámbito", "Quinc.", "Días salto", "Media/q", "Var/q", "Var/Media", "% sin salto", "Máx./q"],
        rows=rows,
        alignments=["l", "l", "r", "r", "r", "r", "r", "r", "r"],
        note="Nota. Bajo un proceso de Poisson homogéneo se esperaría Var/Media = 1.00. Durante El Niño 2009–10 no hubo días por encima del Precio de Escasez (media 0.00).",
        font_pt=7.8,
        col_widths_in=[1.02, 1.38, 0.50, 0.65, 0.62, 0.62, 0.68, 0.78, 0.70],
    )


def _table_markov(mrs: pd.DataFrame) -> TableBlock:
    rows: list[list[str]] = []
    for _, r in mrs.iterrows():
        tlabel = "P90 real IPP" if str(r["threshold_type"]) == "P90_real_IPP" else "Precio de Escasez"
        rows.append([
            tlabel,
            str(r["reservoir_bin"]),
            str(int(r["total_transitions"])),
            str(int(r["n_from_normal"])),
            str(int(r["n_from_jump"])),
            f"{r['p01_normal_to_jump']:.4f}",
            f"{r['p11_stay_in_jump']:.4f}",
            f"{r['empirical_jump_share'] * 100:.2f}%",
        ])
    return TableBlock(
        caption="**Tabla 6.** Probabilidades empíricas de transición diaria condicionadas al nivel útil de embalses (pesos constantes dic-2025, 2006-12 a 2025-12).",
        headers=[
            "Umbral de salto",
            "Tramo volumen útil",
            "Transiciones",
            "Desde normal",
            "Desde salto",
            "p_{01} (N → S)",
            "p_{11} (S → S)",
            "% días en salto",
        ],
        rows=rows,
        alignments=["l", "c", "r", "r", "r", "r", "r", "r"],
        note="Nota. p_{01} mide la probabilidad de transitar en un día del régimen normal al régimen de salto; p_{11} mide la probabilidad de permanecer en salto al día siguiente.",
        font_pt=7.9,
        col_widths_in=[1.12, 0.95, 0.78, 0.80, 0.80, 0.82, 0.82, 0.86],
    )


def _table_stationarity(adf_kpss: pd.DataFrame) -> TableBlock:
    sub = adf_kpss[~adf_kpss["variable"].isin(["sin_season", "cos_season"])].copy()
    niv = sub[sub["serie"] == "nivel"].set_index("variable")
    dif = sub[sub["serie"] == "diferencia"].set_index("variable")
    rows: list[list[str]] = []
    for var in niv.index:
        rn = niv.loc[var]
        rd = dif.loc[var]
        rows.append([
            f"`{var}`",
            f"{rn['adf_stat']:.2f} ({_fmt_p(rn['adf_p'])})",
            f"{rn['kpss_stat']:.2f} ({rn['kpss_p']:.2f})",
            str(rn["veredicto"]),
            f"{rd['adf_stat']:.2f} ({_fmt_p(rd['adf_p'])})",
            f"{rd['kpss_stat']:.2f} ({rd['kpss_p']:.2f})",
            str(rd["veredicto"]),
        ])
    return TableBlock(
        caption="**Tabla 7.** Pruebas de estacionariedad ADF y KPSS en niveles y primeras diferencias sobre la ventana inicial de entrenamiento (≤ 2014-11-Q2, n = 192).",
        headers=[
            "Variable",
            "ADF nivel (p)",
            "KPSS nivel (p)",
            "Veredicto nivel",
            "ADF diff. (p)",
            "KPSS diff. (p)",
            "Veredicto diff.",
        ],
        rows=rows,
        alignments=["l", "r", "r", "c", "r", "r", "c"],
        note="Nota. Se excluyen de la tabla los armónicos calendario `sin_season` y `cos_season` por ser funciones determinísticas periódicas exactas.",
        font_pt=7.1,
        col_widths_in=[1.83, 0.91, 0.83, 0.81, 0.91, 0.83, 0.83],
    )


def _table_vif(vif: pd.DataFrame) -> TableBlock:
    rows = [[f"`{r['variable']}`", f"{r['vif']:,.2f}"] for _, r in vif.iterrows()]
    return TableBlock(
        caption="**Tabla 8.** Factor de inflación de la varianza (VIF) de las variables candidatas en niveles (≤ 2014-11-Q2).",
        headers=["Variable candidata", "VIF"],
        rows=rows,
        alignments=["l", "r"],
        note="Nota. Valores superiores a 10 indican colinealidad elevada respecto al resto del bloque explicativo (ej. `inflows_to_demand` frente a `inflows_pct_mean`, o contratos frente a precio rezagado e ISE).",
        font_pt=8.0,
        col_widths_in=[4.2, 2.75],
    )


def _table_spearman_all(ccf: pd.DataFrame) -> TableBlock:
    piv = ccf.pivot(index="variable", columns="h", values="ccf_lag0")[[1, 2, 4, 6, 12]]
    piv = piv.reindex(piv[1].abs().sort_values(ascending=False).index)
    rows: list[list[str]] = []
    for var, r in piv.iterrows():
        rows.append([
            f"`{var}`",
            f"{r[1]:+.3f}",
            f"{r[2]:+.3f}",
            f"{r[4]:+.3f}",
            f"{r[6]:+.3f}",
            f"{r[12]:+.3f}",
        ])
    return TableBlock(
        caption="**Tabla 9.** Correlación de Spearman contemporánea en t frente al precio real de bolsa en t+h (ventana inicial ≤ 2014-11-Q2).",
        headers=["Variable explicativa en t", "15d (h=1)", "1m (h=2)", "2m (h=4)", "3m (h=6)", "6m (h=12)"],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        note="Nota. Calculada con `ccf_lag0` sobre la muestra de entrenamiento inicial para evitar cualquier fuga de información del periodo de prueba.",
        font_pt=7.9,
        col_widths_in=[2.70, 0.85, 0.85, 0.85, 0.85, 0.85],
    )


def _table_selected_features(sel_lvl: dict, sel_diff: dict) -> TableBlock:
    rows: list[list[str]] = []
    for h in HORIZONS:
        lvl_str = ", ".join(f"`{v}`" for v in sel_lvl[h])
        dif_str = ", ".join(f"`{v}`" for v in sel_diff[h])
        rows.append([h, lvl_str, dif_str])
    return TableBlock(
        caption="**Tabla 10.** Subconjunto de las 8 variables con mayor puntuación compuesta por horizonte temporal en niveles y en primeras diferencias.",
        headers=["Horizonte", "Top-8 en niveles (`horizon_selection`)", "Top-8 en primeras diferencias (`horizon_selection_diff`)"],
        rows=rows,
        alignments=["c", "l", "l"],
        note="Nota. El puntaje combinado pondera Información Mutua normalizada y magnitud de Spearman en la ventana inicial de entrenamiento.",
        font_pt=7.7,
        col_widths_in=[0.75, 3.10, 3.10],
    )


def _table_contract_test(unreg_m: pd.DataFrame, unreg_dm: pd.DataFrame) -> TableBlock:
    dm_map = {str(r["horizonte"]): r for _, r in unreg_dm.iterrows()}
    piv_rmse = unreg_m.pivot(index="horizonte", columns="model", values="rmse").reindex(HORIZONS)
    piv_mae = unreg_m.pivot(index="horizonte", columns="model", values="mae").reindex(HORIZONS)
    rows: list[list[str]] = []
    for h in HORIZONS:
        dm_r = dm_map[h]
        rows.append([
            h,
            f"{piv_rmse.loc[h, 'Base']:.2f}",
            f"{piv_rmse.loc[h, 'Base+NoRegulado']:.2f}",
            f"{piv_rmse.loc[h, 'Base+NoRegulado+Diferencial']:.2f}",
            f"{piv_mae.loc[h, 'Base']:.2f} / {piv_mae.loc[h, 'Base+NoRegulado']:.2f}",
            f"{dm_r['dm_stat']:+.3f}",
            f"{dm_r['p_value']:.4f}",
            str(dm_r["mejor"]),
        ])
    return TableBlock(
        caption="**Tabla 11.** Prueba formal sobre el aporte marginal del Contrato No Regulado en `RidgeDirecto` walk-forward (2014-11-Q2 a 2025-12-Q2).",
        headers=[
            "Horiz.",
            "RMSE Base",
            "RMSE +NoReg",
            "RMSE +NoReg+Dif",
            "MAE Base / +NoReg",
            "DM (+NoReg vs. Base)",
            "p-valor",
            "Menor error",
        ],
        rows=rows,
        alignments=["c", "r", "r", "r", "r", "r", "r", "c"],
        note="Nota. Bloque Base: `spot_price_mean_real`, `reservoir_useful_pct`, `inflows_pct_mean`, `oni`, `thermal_gen_gwh` y `gas_price_real`. Estadístico DM positivo indica mayor error cuadrático al añadir `contract_unreg_price_real`.",
        font_pt=7.8,
        col_widths_in=[0.55, 0.78, 0.86, 0.96, 1.25, 1.05, 0.68, 0.82],
    )


def _table_sarima_order(sarima_order: dict) -> TableBlock:
    rows: list[list[str]] = []
    for r in sarima_order["top5_aic"]:
        rows.append([str(r["order"]), str(r["seasonal_order"]), f"{float(r['aic']):.2f}"])
    return TableBlock(
        caption=f"**Tabla 12.** Cinco mejores especificaciones SARIMA seleccionadas por criterio AIC en logaritmos sobre la ventana inicial (hasta {sarima_order['train_hasta']}).",
        headers=["Orden no estacional (p, d, q)", "Orden estacional (P, D, Q, s)", "AIC"],
        rows=rows,
        alignments=["c", "c", "r"],
        note="Nota. Se adoptó el orden (1, 1, 2)(0, 0, 0, 0) para mantener la parsimonia; la estacionalidad anual se incorpora explícitamente mediante armónicos calendario en los modelos multivariados.",
        font_pt=8.2,
        col_widths_in=[2.5, 2.5, 1.95],
    )


def _table_global_point_normal(m_norm: pd.DataFrame) -> TableBlock:
    panels = [("rmse", "Panel A — RMSE global (COP constantes dic-2025/kWh)"),
              ("mae", "Panel B — MAE global (COP constantes dic-2025/kWh)"),
              ("mape", "Panel C — MAPE global (%)")]
    rows: list[list[str]] = []
    sec_rows: set[int] = set()
    for col, title in panels:
        sec_rows.add(len(rows))
        rows.append([f"**{title}**", "", "", "", "", ""])
        piv = _pivot_metric(m_norm, col)
        best_by_h = {h: piv[h].min() for h in HORIZONS}
        for m in piv.index:
            vals = []
            for h in HORIZONS:
                v = piv.loc[m, h]
                txt = f"{v:.2f}" if col != "mape" else f"{v:.2f}%"
                if abs(v - best_by_h[h]) < 1e-6:
                    txt = f"**{txt}**"
                vals.append(txt)
            rows.append([m] + vals)
    return TableBlock(
        caption="**Tabla 13.** Desempeño puntual global en validación walk-forward (entrenamiento normal, 2014-11-Q2 a 2025-12-Q2; n = 266, 265, 263, 261 y 255 quincenas).",
        headers=["Modelo", "15d (h=1)", "1m (h=2)", "2m (h=4)", "3m (h=6)", "6m (h=12)"],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        note="Nota. En negrita se resalta el menor error por horizonte dentro de cada panel. Los prototipos `GRU` y `PI-GRU` corresponden a una sola semilla inicial (seed = 42).",
        font_pt=8.0,
        col_widths_in=[1.95, 1.00, 1.00, 1.00, 1.00, 1.00],
        section_rows=sec_rows,
    )


def _table_global_prob_normal(m_norm: pd.DataFrame) -> TableBlock:
    panels = [("pinball", "Panel A — Pérdida Pinball promedio (P10–P95)"),
              ("coverage_p10_p90", "Panel B — Cobertura empírica del intervalo P10–P90 (objetivo nominal: 80.0%)"),
              ("winkler_80", "Panel C — Puntaje Winkler-80 (COP dic-2025/kWh)")]
    rows: list[list[str]] = []
    sec_rows: set[int] = set()
    for col, title in panels:
        sec_rows.add(len(rows))
        rows.append([f"**{title}**", "", "", "", "", ""])
        piv = _pivot_metric(m_norm, col, PROBABILISTIC_MODELS)
        for m in piv.index:
            vals = []
            for h in HORIZONS:
                v = piv.loc[m, h]
                if col == "coverage_p10_p90":
                    vals.append(f"{v * 100:.1f}%")
                else:
                    vals.append(f"{v:.2f}")
            rows.append([m] + vals)
    return TableBlock(
        caption="**Tabla 14.** Evaluación probabilística global en entrenamiento normal para los modelos con bandas cuantílicas.",
        headers=["Modelo", "15d (h=1)", "1m (h=2)", "2m (h=4)", "3m (h=6)", "6m (h=12)"],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        note="Nota. En `SARIMA` y `SARIMAX`, los cuantiles provienen de intervalos gaussianos en logaritmos; en `GRU` y `PI-GRU`, de la cabeza cuantílica monotónica sin calibración conforme.",
        font_pt=8.0,
        col_widths_in=[1.95, 1.00, 1.00, 1.00, 1.00, 1.00],
        section_rows=sec_rows,
    )


def _table_global_blind(m_ciego: pd.DataFrame) -> TableBlock:
    piv_rmse = _pivot_metric(m_ciego, "rmse")
    piv_mae = _pivot_metric(m_ciego, "mae")
    piv_cov = _pivot_metric(m_ciego, "coverage_p10_p90", PROBABILISTIC_MODELS)
    rows: list[list[str]] = []
    sec_rows: set[int] = set()

    sec_rows.add(len(rows))
    rows.append(["**Panel A — RMSE global en prueba ciega (COP dic-2025/kWh)**", "", "", "", "", ""])
    best_r = {h: piv_rmse[h].min() for h in HORIZONS}
    for m in piv_rmse.index:
        vals = [f"**{piv_rmse.loc[m, h]:.2f}**" if abs(piv_rmse.loc[m, h] - best_r[h]) < 1e-6 else f"{piv_rmse.loc[m, h]:.2f}" for h in HORIZONS]
        rows.append([m] + vals)

    sec_rows.add(len(rows))
    rows.append(["**Panel B — MAE global en prueba ciega (COP dic-2025/kWh)**", "", "", "", "", ""])
    best_m = {h: piv_mae[h].min() for h in HORIZONS}
    for m in piv_mae.index:
        vals = [f"**{piv_mae.loc[m, h]:.2f}**" if abs(piv_mae.loc[m, h] - best_m[h]) < 1e-6 else f"{piv_mae.loc[m, h]:.2f}" for h in HORIZONS]
        rows.append([m] + vals)

    sec_rows.add(len(rows))
    rows.append(["**Panel C — Cobertura P10–P90 en prueba ciega (nominal: 80.0%)**", "", "", "", "", ""])
    for m in piv_cov.index:
        rows.append([m] + [f"{piv_cov.loc[m, h] * 100:.1f}%" for h in HORIZONS])

    return TableBlock(
        caption="**Tabla 15.** Desempeño global en prueba de estrés ciega (episodios El Niño enmascarados durante el entrenamiento).",
        headers=["Modelo", "15d (h=1)", "1m (h=2)", "2m (h=4)", "3m (h=6)", "6m (h=12)"],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        note="Nota. `SeasonalNaive` y `NaiveLast` no ajustan parámetros y producen idénticos resultados al escenario normal.",
        font_pt=8.0,
        col_widths_in=[1.95, 1.00, 1.00, 1.00, 1.00, 1.00],
        section_rows=sec_rows,
    )


def _table_regime_detailed(reg_norm: pd.DataFrame, reg_ciego: pd.DataFrame) -> TableBlock:
    en_n = _pivot_metric(reg_norm[reg_norm["regimen"] == "El Niño"], "rmse")
    en_c = _pivot_metric(reg_ciego[reg_ciego["regimen"] == "El Niño"], "rmse")
    mae_n = _pivot_metric(reg_norm[reg_norm["regimen"] == "El Niño"], "mae")
    mae_c = _pivot_metric(reg_ciego[reg_ciego["regimen"] == "El Niño"], "mae")
    nr_n = _pivot_metric(reg_norm[reg_norm["regimen"] == "Normal"], "rmse")

    rows: list[list[str]] = []
    sec_rows: set[int] = set()

    sec_rows.add(len(rows))
    rows.append(["**Panel A — RMSE solo El Niño (n = 56 en 15d–3m; n = 53 en 6m): Normal / Ciego**", "", "", "", "", ""])
    best_nn = {h: en_n[h].min() for h in HORIZONS}
    best_nc = {h: en_c[h].min() for h in HORIZONS}
    for m in en_n.index:
        vals = []
        for h in HORIZONS:
            s1 = f"**{en_n.loc[m, h]:.2f}**" if abs(en_n.loc[m, h] - best_nn[h]) < 1e-6 else f"{en_n.loc[m, h]:.2f}"
            s2 = f"**{en_c.loc[m, h]:.2f}**" if abs(en_c.loc[m, h] - best_nc[h]) < 1e-6 else f"{en_c.loc[m, h]:.2f}"
            vals.append(f"{s1} / {s2}")
        rows.append([m] + vals)

    sec_rows.add(len(rows))
    rows.append(["**Panel B — MAE solo El Niño (COP dic-2025/kWh): Normal / Ciego**", "", "", "", "", ""])
    for m in mae_n.index:
        rows.append([m] + [f"{mae_n.loc[m, h]:.2f} / {mae_c.loc[m, h]:.2f}" for h in HORIZONS])

    sec_rows.add(len(rows))
    rows.append(["**Panel C — RMSE en periodos normales (fuera de El Niño, escenario normal; n = 210 a 202)**", "", "", "", "", ""])
    best_nr = {h: nr_n[h].min() for h in HORIZONS}
    for m in nr_n.index:
        vals = [f"**{nr_n.loc[m, h]:.2f}**" if abs(nr_n.loc[m, h] - best_nr[h]) < 1e-6 else f"{nr_n.loc[m, h]:.2f}" for h in HORIZONS]
        rows.append([m] + vals)

    return TableBlock(
        caption="**Tabla 16.** Desempeño por régimen hidrológico: episodios El Niño (2015–16 y 2023–24) y periodos normales.",
        headers=["Modelo", "15d (h=1)", "1m (h=2)", "2m (h=4)", "3m (h=6)", "6m (h=12)"],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        note="Nota. En Paneles A y B, el valor izquierdo corresponde al entrenamiento normal y el derecho a la prueba ciega (sin El Niño en entrenamiento).",
        font_pt=7.7,
        col_widths_in=[1.55, 1.08, 1.08, 1.08, 1.08, 1.08],
        section_rows=sec_rows,
    )


def _table_dm_naive(dm_naive_norm: pd.DataFrame) -> TableBlock:
    rows: list[list[str]] = []
    sec_rows: set[int] = set()
    for reg, label in [("Todos", "Panel A — Muestra global (Todos los orígenes)"), ("El Niño", "Panel B — Submuestra El Niño")]:
        sec_rows.add(len(rows))
        rows.append([f"**{label}**", "", "", "", "", ""])
        sub = dm_naive_norm[dm_naive_norm["periodos"] == reg]
        for m in [x for x in MODEL_ORDER if x != "SeasonalNaive"]:
            msub = sub[sub["model_1"] == m].set_index("horizonte")
            vals = []
            for h in HORIZONS:
                r = msub.loc[h]
                p_str = _fmt_p(r["p_value"])
                cell = f"{r['dm_stat']:+.2f} ({p_str})"
                if r["p_value"] < 0.05 and r["dm_stat"] < 0:
                    cell = f"**{cell}**"
                vals.append(cell)
            rows.append([m] + vals)
    return TableBlock(
        caption="**Tabla 17.** Pruebas de Diebold–Mariano contra `SeasonalNaive` en entrenamiento normal: estadístico DM (p-valor).",
        headers=["Modelo vs. SeasonalNaive", "15d", "1m", "2m", "3m", "6m"],
        rows=rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        note="Nota. Valores negativos de DM indican menor error cuadrático que `SeasonalNaive`; en negrita se marcan las reducciones estadísticamente significativas (p < 0.05).",
        font_pt=7.4,
        col_widths_in=[1.45, 1.10, 1.10, 1.10, 1.10, 1.10],
        section_rows=sec_rows,
    )


def _table_dm_pairs(df: pd.DataFrame, caption: str) -> TableBlock:
    rows: list[list[str]] = []
    for _, r in df.iterrows():
        sig = float(r["p_value"]) < 0.05
        p_txt = _fmt_p(r["p_value"])
        if sig:
            p_txt = f"**{p_txt}**"
        mejor = f"**{r['mejor']}**" if sig else str(r["mejor"])
        rows.append([
            f"{r['model_1']} vs. {r['model_2']}",
            str(r["periodos"]),
            str(r["horizonte"]),
            str(int(r["n"])),
            f"{r['dm_stat']:+.3f}",
            p_txt,
            mejor,
        ])
    return TableBlock(
        caption=caption,
        headers=["Par comparado", "Muestra", "Horiz.", "n", "DM", "p-valor", "Menor error"],
        rows=rows,
        alignments=["l", "l", "c", "r", "r", "r", "c"],
        note="Nota. Un estadístico DM negativo favorece al primer modelo del par y uno positivo al segundo; se resaltan en negrita los casos con p < 0.05.",
        font_pt=7.6,
        col_widths_in=[1.75, 0.85, 0.60, 0.45, 0.85, 1.15, 1.30],
    )


def _table_repo_inventory() -> TableBlock:
    rows = [
        ["`src/ingestion/xm_audit.py`", "Andrés (A)", "Auditoría del catálogo Sinergox (`193` colecciones, `26` sondas) y `reports/xm_audit_report.md`."],
        ["`src/ingestion/xm_downloader.py`", "Andrés (A)", "Descarga anual cacheada en Parquet de XM (2000–2025) y mapa de `91` plantas térmicas."],
        ["`src/ingestion/xm_aggregator.py`", "Andrés (A)", "Generación de `xm_diario.parquet` (9,497 días) y `xm_quincenal.parquet` (624 quincenas)."],
        ["`src/eda/jumps_extractor.py`", "Andrés (A)", "Cálculo causal de saltos P90 y Escasez, rachas y matriz de transiciones dependiente del embalse."],
        ["`src/eda/xm_physical_eda.py` / `_real.py`", "Andrés (A)", "Análisis exploratorio físico nominal y deflactado por IPP; figuras a 300 DPI."],
        ["`src/ingestion/ext_downloader.py`", "Santiago (B)", "Descarga e integración anti-anticipación de ONI, ISE, IPP, Henry Hub, carbón y TRM."],
        ["`src/ingestion/merge_master_dataset.py`", "Ambos", "Construcción de `master_quincenal.parquet` (458×43) y `master_mensual.parquet` (229 meses)."],
        ["`src/features/horizon_selection.py`", "Santiago (B)", "Pruebas ADF/KPSS, VIF, Spearman, CCF, Información Mutua y test DM del Contrato No Regulado."],
        ["`src/evaluation/walk_forward.py` / `metrics.py`", "Santiago (B)", "Motor walk-forward expansivo, máscara ciega El Niño y métricas determinísticas y probabilísticas."],
        ["`src/models/*.py`", "Santiago (B)", "`SeasonalNaive`, `NaiveLast`, `SarimaxModel`, `DirectLinearModel`, `PhysicsInformedRNNModel`, `Chronos2Model`."],
        ["`src/evaluation/run_benchmarks.py` / `plot_results.py`", "Santiago (B)", "Ejecución completa de benchmarks en escenarios normal y ciego y generación de gráficas."],
        ["`tests/test_*.py` (9 archivos)", "Ambos", "Contrato de datos, ausencia de fuga temporal, ingesta XM/externas, dataset maestro, SARIMA, selección y métricas."],
    ]
    return TableBlock(
        caption="**Tabla 20.** Inventario de módulos implementados en `src/` y cobertura de pruebas en `tests/`.",
        headers=["Módulo / carpeta", "Responsable", "Función principal verificada"],
        rows=rows,
        alignments=["l", "c", "l"],
        font_pt=7.8,
        col_widths_in=[2.48, 0.85, 3.62],
    )


# ---------------------------------------------------------------------------
# Documento 1: Informe Técnico Detallado
# ---------------------------------------------------------------------------

def build_detailed_blocks(data: dict[str, object]) -> list[Block]:
    jumps: pd.DataFrame = data["jumps_real"]  # type: ignore[assignment]
    mrs: pd.DataFrame = data["mrs_real"]  # type: ignore[assignment]
    episodes: pd.DataFrame = data["episodes"]  # type: ignore[assignment]
    dm_norm: pd.DataFrame = data["dm_norm"]  # type: ignore[assignment]
    dm_ciego: pd.DataFrame = data["dm_ciego"]  # type: ignore[assignment]
    dm_unreg: pd.DataFrame = data["unreg_dm"]  # type: ignore[assignment]

    p90_glob = jumps[(jumps["metric"] == "jump_days_p90_real") & (jumps["scope"].str.startswith("Global"))].iloc[0]
    esc_glob = jumps[(jumps["metric"] == "jump_days_scarcity") & (jumps["scope"].str.startswith("Global"))].iloc[0]

    # Estadísticos rápidos de episodios y transiciones
    nino15 = episodes[episodes["episode"] == "El Niño 2015-16"].iloc[0]
    nino23 = episodes[episodes["episode"] == "El Niño 2023-24"].iloc[0]
    seq24 = episodes[episodes["episode"] == "Sequía tardía 2024 (sep-nov)"].iloc[0]
    norm_ep = episodes[episodes["episode"] == "Normal / Otros periodos"].iloc[0]

    mrs_p90 = mrs[mrs["threshold_type"] == "P90_real_IPP"].set_index("reservoir_bin")

    blocks: list[Block] = [
        CoverPage(
            institution="UNIVERSIDAD AUTÓNOMA DE BUCARAMANGA (UNAB)",
            faculty="Facultad de Ingeniería",
            program="Programa de Ingeniería en Energía y Sostenibilidad",
            doc_label="PRIMER AVANCE DE PROYECTO DE GRADO — INFORME TÉCNICO DETALLADO",
            title="Modelo de aprendizaje profundo informado por física para el pronóstico multitemporal del precio de la electricidad en el Mercado de Energía Mayorista colombiano (MEM)",
            subtitle_en="Propuesta base: A Physics-Informed Deep Learning Model for Monthly Electricity Price Forecasting in the Colombian Wholesale Electricity Market (MEM)",
            meta_rows=[
                ("Estudiantes", "Andrés Felipe Maestre Badillo (Cód. U00071243, amaestre422@unab.edu.co) y Santiago Galvis Correa (sgalvis710@unab.edu.co)"),
                ("Director de proyecto", "Cesar Giovanni Acevedo Arenas"),
                ("Identificador académico", "Degree_Project_Proposal.pdf · NRC 60816 · Periodo 202610"),
                ("Repositorio de código", "github.com/afmae556/Trabajo-grado-mem-forecast (rama main)"),
                ("Fecha de entrega", "Diciembre de 2026"),
            ],
            place_date="Bucaramanga, Colombia · Diciembre de 2026",
        ),
        TocBlock(
            title="Contenido",
            items=[
                "1. Introducción, delimitación y objetivos de la propuesta",
                "2. Decisiones metodológicas y formulación matemática",
                "3. Auditoría de fuentes públicas e integración del dataset maestro",
                "4. Análisis exploratorio físico, Mercado No Regulado y saltos diarios",
                "5. Selección de variables por horizonte temporal (15 días a 6 meses)",
                "6. Evaluación cuantitativa en validación walk-forward",
                "7. Organización del repositorio, pruebas automáticas y reproducibilidad",
                "8. Limitaciones, puntos de validación con el director y plan de Fase 2",
            ],
        ),
        Heading(1, "Resumen"),
        Paragraph(
            "Este informe documenta en detalle el trabajo técnico desarrollado para el primer avance del proyecto de grado. "
            "Se construyó un conjunto de datos maestro quincenal calendario (458 quincenas entre diciembre de 2006 y diciembre de 2025, equivalentes a 229 meses, sin valores faltantes), "
            "integrando series operativas de XM Sinergox (2000–2025) con variables climáticas y macroeconómicas de la NOAA, el DANE y referencias internacionales de combustibles convertidas a pesos colombianos "
            "y deflactadas por el IPP de Oferta Interna a precios constantes de diciembre de 2025. Todas las fuentes externas respetan sus rezagos reales de publicación para evitar cualquier sesgo de anticipación. "
            "El análisis exploratorio sobre precios deflactados muestra una relación marcadamente no lineal frente al volumen útil de embalses, una sobredispersión de saltos diarios P90 de Var/Media = "
            f"{p90_glob['overdispersion_index_var_div_mean']:.2f} (13.03 bajo el Precio de Escasez) y una mayor sensibilidad a corto plazo en los contratos del Mercado No Regulado (r = 0.5828 en primeras diferencias frente a 0.3542 del regulado). "
            "Posteriormente, se evaluaron siete modelos bajo un protocolo walk-forward de ventana expansiva con 266 orígenes (2014-11-Q2 a 2025-12-Q2), tanto en entrenamiento cronológico normal como en una prueba ciega que excluye los episodios El Niño del ajuste. "
            "Los resultados preliminares confirman que la información física mejora significativamente la precisión de SARIMAX frente a SARIMA durante El Niño a 3 y 6 meses, y que la regularización física de la red PI-GRU mejora la generalización frente a la GRU estándar en la prueba ciega a 15 días, 1 mes y 6 meses en El Niño."
        ),

        # ---------------- SECCIÓN 1 ----------------
        Heading(1, "1. Introducción, delimitación y objetivos de la propuesta"),
        Paragraph(
            "El Mercado de Energía Mayorista colombiano (MEM) opera bajo un esquema de despacho económico centralizado basado en costos marginales declarados y posee una matriz de generación predominantemente hidroeléctrica (cercana al 70% de la capacidad efectiva). "
            "Esta estructura convierte al precio de bolsa nacional en una serie altamente asimétrica y no lineal: durante periodos de hidrología normal o húmeda el despacho marginal hidráulico mantiene precios bajos y relativamente estables, "
            "mientras que durante eventos cálidos del fenómeno El Niño–Oscilación del Sur (ENSO) la reducción sostenida de aportes agota los embalses agregados y obliga a despachar plantas térmicas de mayor costo variable, provocando incrementos abruptos y rachas persistentes de precios altos."
        ),
        Paragraph(
            "Para preservar la viabilidad académica y el estricto rigor experimental dentro del cronograma del trabajo de grado, se mantuvo una delimitación rigurosa respecto a trabajos futuros de gestión comercial. "
            "La tesis utiliza exclusivamente información pública (XM Sinergox, NOAA CPC, DANE y precios internacionales de combustibles con TRM), sin incorporar datos privados de comercializadoras (curvas de demanda propia, portafolio vigente de contratos bilaterales ni restricciones de liquidez). "
            "El alcance del proyecto entrega pronósticos puntuales multitemporales, bandas probabilísticas por cuantiles, caracterización de días y severidad de saltos y análisis de importancia de variables por horizonte, dejando el diseño de motores de optimización de cobertura de portafolios como aplicación posterior independiente."
        ),
        _table_objectives(),

        # ---------------- SECCIÓN 2 ----------------
        Heading(1, "2. Decisiones metodológicas y formulación matemática"),
        Heading(2, "2.1 Resolución quincenal calendario y conciliación mensual"),
        Paragraph(
            "La serie mensual entre diciembre de 2006 y diciembre de 2025 cuenta con 229 observaciones, un tamaño limitado para entrenar y validar modelos recurrentes y multivariados sin riesgo de sobreajuste. "
            "Al mismo tiempo, la planeación operativa de los agentes en el MEM requiere señales de corto plazo desde quince días hasta varios meses. "
            "Por estas dos razones se adoptó como unidad temporal base la quincena calendario: cada mes calendario se divide en Q1 (días 1 a 15) y Q2 (día 16 al último día del mes), generando exactamente 24 quincenas por año y duplicando la muestra efectiva a 458 observaciones."
        ),
        Paragraph(
            "Esta grilla habilita de manera natural cinco horizontes directos de pronóstico: 15 días (h = 1 quincena), 1 mes (h = 2), 2 meses (h = 4), 3 meses (h = 6) y 6 meses (h = 12). "
            "Adicionalmente, dado que la propuesta formal exige consistencia con el pronóstico mensual, cada quincena conserva el campo `days_in_period` (entre 13 y 16 días), lo cual permite reconstruir el promedio mensual oficial ponderando por días; "
            "la verificación sobre los 229 meses integrados arroja una discrepancia máxima de 2.3×10^{-13} COP/kWh frente al promedio diario directo de XM."
        ),
        Heading(2, "2.2 Deflación por IPP a pesos constantes de diciembre de 2025"),
        Paragraph(
            "Entre diciembre de 2006 y diciembre de 2025, la inflación acumulada medida por el Índice de Precios del Productor (IPP de Oferta Interna del DANE, índice de referencia empleado en la regulación de la CREG) incrementó el nivel nominal de precios en más de 2.4 veces. "
            "Modelar series monetarias nominales a lo largo de dos décadas induce una tendencia artificial que distorsiona la comparación histórica entre episodios de escasez y confunde a los algoritmos basados en niveles. "
            "En consecuencia, todas las variables monetarias (precio de bolsa medio, desviación y P90 horarios, Precio de Escasez, contratos regulados y no regulados, gas y carbón) se expresan en pesos constantes de diciembre de 2025 mediante el factor `ipp_factor = IPP(2025-12) / IPP(t)`, manteniendo la versión nominal únicamente para trazabilidad exploratoria."
        ),
        Heading(2, "2.3 Mercado No Regulado y precisión regulatoria del Precio de Escasez"),
        Paragraph(
            "Se priorizó la señal contractual del Mercado No Regulado (`PrecPromContNoRegu`) sobre la del Mercado Regulado (`PrecPromContRegu`), puesto que los contratos bilaterales no regulados se negocian directamente sin los plazos fijos de las convocatorias públicas reguladas y reflejan de forma más oportuna las expectativas del mercado ante cambios hidrológicos. "
            "De manera análoga, se precisa el papel regulatorio del Precio de Escasez: este umbral no constituye un techo físico o regulatorio que impida al precio de bolsa superarlo, sino el precio máximo al que se liquidan las Obligaciones de Energía Firme (OEF) respaldadas por el Cargo por Confiabilidad; "
            "en los hechos históricos (por ejemplo durante El Niño 2015–16), la bolsa supera ampliamente el Precio de Escasez, convirtiéndolo en un marcador estructural del régimen de estrés."
        ),
        Heading(2, "2.4 Formulación del modelo neuronal informado por física y función de pérdida"),
        Paragraph(
            "Los referentes estadísticos abarcan dos modelos ingenuos (`SeasonalNaive` a 24 quincenas y persistencia `NaiveLast`), un `SARIMA(1,1,2)` univariado sobre logaritmos del precio real, un `SARIMAX` causal con regresores exógenos conocidos en el instante del pronóstico *x*_{t−h} "
            "(embalse, aportes, ONI, generación térmica y precio real del gas), y una regresión lineal regularizada `RidgeDirecto` ajustada de manera independiente por horizonte."
        ),
        Paragraph(
            "El prototipo neuronal (`PhysicsInformedRNNModel` en `src/models/pi_rnn.py`, evaluado aquí en arquitectura `GRU` con una capa oculta de 32 unidades, ventana de contexto L = 24 quincenas, `dropout = 0.1`, `lr = 1e-3`, `weight_decay = 1e-4`, `batch_size = 32`, máximo 300 épocas y parada temprana con paciencia 25 sobre el 15% final del entrenamiento) "
            "predice de manera conjunta cinco cuantiles τ ∈ {0.10, 0.50, 0.75, 0.90, 0.95} para los cinco horizontes. "
            "Para impedir el cruce entre cuantiles y asegurar precios estrictamente positivos, la red estima en escala logarítmica estandarizada el cuantil base q_{0.10} y cuatro incrementos no negativos mediante activación `softplus`, garantizando q_{0.10} ≤ q_{0.50} ≤ … ≤ q_{0.95} por construcción. "
            "La función de pérdida compuesta combina la pérdida Pinball sobre datos observados con dos términos de regularización física:"
        ),
        Equation("1", ["L_{total} = L_{datos} + λ_{mono} · L_{mono} + λ_{escasez} · L_{escasez}"]),
        Equation("2", ["L_{datos} = (1 / |Ω|) Σ_{(i,h,τ)∈Ω} max( τ(y_{i,h} − q̂_{i,h,τ}), (τ − 1)(y_{i,h} − q̂_{i,h,τ}) )"]),
        Equation("3", ["L_{mono} = mean( ReLU(∂q̂_{50}/∂V)² + ReLU(∂q̂_{50}/∂A)² + ReLU(−∂q̂_{50}/∂F)² )"]),
        Equation("4", ["L_{escasez} = mean( I(V_{t} ≤ q_{0.15}(V_{train})) · ReLU(y_{i,h} − q̂_{i,h,0.50})² )"]),
        Paragraph(
            "En la Ecuación (3), las derivadas parciales de la mediana logarítmica predicha *q̂*_{50} en el último paso temporal de la ventana respecto al volumen útil de embalses y los aportes hídricos (`V` = `reservoir_useful_pct`, `A` = `inflows_pct_mean`, `inflows_to_demand`) penalizan signos positivos físicamente inconsistentes, "
            "mientras que la derivada respecto a los costos de combustibles térmicos (`F` = `gas_price_real`, `coal_price_real`) penaliza signos negativos, calculándose los gradientes exactos mediante diferenciación automática (`torch.autograd.grad`). "
            "En la Ecuación (4), cuando el embalse al momento de emitir el pronóstico cae por debajo del percentil 15 histórico de la ventana de entrenamiento, se incrementa la penalización cuadrática por subestimar el precio mediano (λ_{mono} = 1.0, λ_{escasez} = 0.5). "
            "Al fijar `physics = False` se obtiene el modelo `GRU` estándar entrenado exclusivamente con *L*_{datos}, lo que permite aislar el efecto de las restricciones físicas en condiciones idénticas."
        ),

        # ---------------- SECCIÓN 3 ----------------
        Heading(1, "3. Auditoría de fuentes públicas e integración del dataset maestro"),
        Heading(2, "3.1 Descarga, clasificación térmica y correcciones en XM Sinergox (2000–2025)"),
        Paragraph(
            "A través de `src/ingestion/xm_audit.py` se inspeccionó el catálogo completo de la API Sinergox (`pydataxm 0.3.19`), compuesto por 193 colecciones, filtrando 160 métricas candidatas y sondeando 26 pares `(MetricId, Entity)` con 100% de respuesta positiva en años representativos entre 2000 y 2025. "
            "Posteriormente, `src/ingestion/xm_downloader.py` descargó 26 años diarios completos (9,497 días entre el 1 de enero de 2000 y el 31 de diciembre de 2025), almacenándolos en caché anual en formato Parquet."
        ),
        Paragraph(
            "Para obtener una serie continua de generación térmica (`thermal_gen_gwh`) sin sesgo de supervivencia por plantas retiradas desde el año 2000, se cruzó la generación horaria por recurso (`Gene / Recurso`) frente al listado maestro `ListadoRecursos` (2,530 registros) y frente a muestras anuales de `ConsCombustibleMBTU (Recurso)` entre 2005 y 2025. "
            "Este procedimiento permitió clasificar 2,537 códigos únicos e identificar 91 recursos térmicos, rescatando unidades históricas retiradas del listado vigente (entre ellas `CTM1`, `CTM2`, `TFL2` y `TFL3`). "
            "Para el Precio de Escasez (`scarcity_price_daily`) se empalmó la serie regulatoria aplicable en cada tramo normativo: `PrecEsca` entre diciembre de 2006 y noviembre de 2017 (Res. CREG 071/2006), `PrecEscaAct` entre diciembre de 2017 y febrero de 2025 (Res. CREG 140/2017), y `PrecEscaMarg` desde marzo de 2025 en adelante, alcanzando cero datos faltantes desde el 1 de diciembre de 2006."
        ),
        Paragraph(
            "La auditoría de calidad identificó únicamente dos anomalías en el tramo crudo 2000–2006: 25 días faltantes en `DispoDeclarada` (resueltos mediante interpolación lineal acotada dentro del periodo temprano previo a diciembre de 2006) "
            "y un error manifiesto de registro en `CapaUtilDiarEner` durante los 31 días de enero de 2000, donde XM reporta 7.25 TWh frente a 13.75 TWh a partir del 1 de febrero de 2000 pese a que `VoluUtilDiarEner` permaneció continuo (10.19 TWh el 31 de enero frente a 10.12 TWh el 10 de febrero). "
            "Siguiendo el criterio de corregir únicamente errores de registro verificables sin alterar picos hidrológicos ni de precios reales, dichos 31 días se reescalaron con la capacidad válida del 1 de febrero de 2000, manteniendo todo el histórico 2000–2025 dentro del intervalo [28.56%, 91.88%]."
        ),
        _table_xm_cov(data["xm_cov"]),  # type: ignore[arg-type]

        Heading(2, "3.2 Series externas y reglas estrictas contra fuga temporal"),
        Paragraph(
            "En paralelo, `src/ingestion/ext_downloader.py` consolidó las series macroeconómicas, climáticas y de combustibles internacionales desde 2005-04-Q1 hasta 2025-12-Q2 (498 quincenas completas, cero valores nulos). "
            "La Tabla 3 detalla las fuentes oficiales y las reglas de rezago causal implementadas según el calendario real de publicación de cada entidad: el Índice Oceánico de El Niño (ONI) de la NOAA se publica en los primeros días del mes posterior al trimestre móvil, mientras que el Indicador de Seguimiento a la Economía (ISE) del DANE se divulga hacia los días 15–17 con dos meses de rezago. "
            "Por ello, en la primera quincena Q1 del mes M ambas variables ingresan con rezago de M−3 (y en Q2 con M−2). Los combustibles en USD convertidos a COP vía TRM ingresan con el promedio cerrado de M−1, mientras que el IPP contemporáneo y el `ise_raw` quedan restringidos a deflación y trazabilidad, verificándose su invariancia frente a perturbaciones futuras mediante la prueba automática `tests/test_no_leakage.py`."
        ),
        _table_ext_cov(data["ext_cov"]),  # type: ignore[arg-type]

        Heading(2, "3.3 Integración del dataset maestro y variables derivadas"),
        Paragraph(
            "La unión estricta entre las tablas quincenales de XM y las series externas (`src/ingestion/merge_master_dataset.py`) produce `data/processed/master_quincenal.parquet` con 458 quincenas completas (desde 2006-12-Q1 hasta 2025-12-Q2), 43 columnas y cero valores nulos, delimitada al inicio por la entrada en vigencia del Precio de Escasez en diciembre de 2006. "
            "Se genera paralelamente `data/processed/master_mensual.parquet` (229 meses) como agregación ponderada por días. Dentro del mismo módulo se derivan cuatro variables compuestas de cálculo causal: "
            "`reservoir_deficit` (desviación del volumen útil respecto a la mediana expansiva histórica de la misma quincena calendario en años anteriores), `inflows_to_demand` (razón entre aportes relativos a su media móvil previa de 24 quincenas y demanda relativa a su media móvil previa), `spread_spot_unreg_lag1` y `ratio_spot_scarcity`."
        ),

        # ---------------- SECCIÓN 4 ----------------
        Heading(1, "4. Análisis exploratorio físico, Mercado No Regulado y saltos diarios"),
        Heading(2, "4.1 Comparación de episodios históricos en pesos nominales y constantes"),
        Paragraph(
            "La Tabla 4 contrasta las condiciones físicas y los niveles de precio en pesos nominales frente a pesos constantes de diciembre de 2025 para los tres eventos El Niño oficiales (ventanas ONI 2009–10, 2015–16 y 2023–24), la sequía tardía de septiembre a noviembre de 2024 y los periodos normales. "
            "Mientras en pesos nominales El Niño 2023–24 registraba una media superior a la de 2015–16 (598.5 frente a 443.4 COP/kWh), la deflación por IPP invierte el ordenamiento: en términos reales El Niño 2015–16 promedió "
            f"{nino15['spot_mean_real_dic2025']:,.1f} COP/kWh (máximo quincenal de {nino15['spot_max_real_dic2025']:,.1f} COP/kWh) frente a {nino23['spot_mean_real_dic2025']:,.1f} COP/kWh en la ventana oficial 2023–24. "
            f"Asimismo, debido al rezago hidrológico entre el máximo del ONI y el vaciado de los embalses, la sequía tardía de septiembre–noviembre de 2024 (6 quincenas) alcanzó un promedio real de {seq24['spot_mean_real_dic2025']:,.1f} COP/kWh, más de cuatro veces el promedio de los periodos normales ({norm_ep['spot_mean_real_dic2025']:,.1f} COP/kWh)."
        ),
        _table_episodes(episodes, "**Tabla 4.** Comparación de episodios históricos en pesos nominales frente a pesos constantes de diciembre de 2025 (2006-12 a 2025-12)."),
        FigureBlock(
            caption="**Figura 1.** Efecto de la deflación por IPP (Oferta Interna, base diciembre de 2025) sobre la serie quincenal del precio de bolsa, contratos del Mercado No Regulado y Precio de Escasez.",
            path=FIGURES_DIR / "fig5_nominal_vs_real_ipp_bolsa.png",
            max_h_px=275,
            docx_width_in=6.1,
        ),

        Heading(2, "4.2 Curva no lineal tipo CREG y cadena causal física"),
        Paragraph(
            "Los datos históricos confirman la cadena física de transmisión climática del MEM: sobre la serie integrada, la correlación de Spearman del `oni` causal es −0.59 con los aportes hídricos y +0.51 con la generación térmica. "
            "Durante los episodios de estrés térmico, el despacho promedio pasa de 522.6 GWh/quincena en periodos normales a 932.8–1,162.4 GWh/quincena. "
            "Como ilustran las Figuras 2 y 3, tanto la mediana como el percentil 90 del precio real de bolsa permanecen contenidos cuando el volumen útil agregado supera el 60%, pero presentan una pendiente no lineal pronunciada a medida que el embalse desciende por debajo de la zona de referencia del 45%."
        ),
        FigureBlock(
            caption="**Figura 2.** Curva empírica no lineal tipo CREG en pesos constantes (diciembre de 2025): precio real de bolsa frente al volumen útil agregado de embalses.",
            path=FIGURES_DIR / "fig6_creg_precio_real_vs_embalse.png",
            max_h_px=265,
            docx_width_in=5.8,
        ),
        FigureBlock(
            caption="**Figura 3.** Cadena causal física del MEM (2000–2025): aportes hídricos, volumen útil de embalses, generación térmica, precio de bolsa y días con salto por quincena.",
            path=FIGURES_DIR / "fig3_cadena_hidro_termica_elnino.png",
            max_h_px=275,
            docx_width_in=5.9,
        ),

        Heading(2, "4.3 Relación entre precios de bolsa y contratos del Mercado No Regulado"),
        Paragraph(
            "La comparación entre segmentos contractuales (Figura 4) aporta evidencia cuantitativa para enfocar el modelo en el Mercado No Regulado. "
            "En primeras diferencias quincenales sobre el periodo 2000–2025, la variación del precio promedio de contratos no regulados (`contract_unreg_price`) alcanza una correlación lineal de r = 0.5828 con la variación del precio de bolsa, frente a r = 0.3542 en el Mercado Regulado. "
            "Al evaluar la correlación entre el precio contractual en t y el precio de bolsa en t+1, el segmento no regulado mantiene una asociación ligeramente superior (0.5908 frente a 0.5722)."
        ),
        FigureBlock(
            caption="**Figura 4.** Dinámica comparada del precio de bolsa frente a contratos del Mercado No Regulado, Mercado Regulado y Precio de Escasez (2000–2025).",
            path=FIGURES_DIR / "fig2_bolsa_vs_contratos_no_regulado.png",
            max_h_px=270,
            docx_width_in=5.9,
        ),

        Heading(2, "4.4 Dinámica de saltos diarios en precios reales y fundamento de TVTP-MRS"),
        Paragraph(
            "Para caracterizar la severidad intramensual que queda oculta en un promedio mensual sin incurrir en fuga temporal, el módulo `src/eda/jumps_extractor.py` define cada día como salto si su precio real IPP supera el percentil 90 expansivo acumulado hasta la víspera (`expanding().quantile(0.90).shift(1)`), "
            "o de manera complementaria si excede el Precio de Escasez regulatorio vigente. En las 458 quincenas reales (Tabla 5), el conteo de días P90 reales presenta una media de "
            f"{p90_glob['mean_days_per_quincena']:.2f} días/quincena y una varianza de {p90_glob['var_days_per_quincena']:.2f}, arrojando un índice de sobredispersión Var/Media = {p90_glob['overdispersion_index_var_div_mean']:.2f} "
            f"(con {p90_glob['pct_zero_jump_quincenas']:.1f}% de quincenas sin saltos y saturación hasta 16 días durante crisis). Para el umbral del Precio de Escasez se registraron {int(esc_glob['total_jump_days'])} días en total (211 durante El Niño 2015–16) con sobredispersión de {esc_glob['overdispersion_index_var_div_mean']:.2f}. "
            "Los eventos extremos muestran además un marcado agrupamiento en rachas consecutivas: la racha P90 más extensa duró 100 días continuos (del 19 de septiembre al 27 de diciembre de 2015, alcanzando 1,942.69 COP/kWh nominales diarios), seguida por rachas de 60 días en agosto–octubre de 2023 y septiembre–noviembre de 2024 (máximo diario de 2,498.80 COP/kWh)."
        ),
        _table_jumps(jumps),
        Paragraph(
            "La Tabla 6 y la Figura 5 documentan que las probabilidades de transición diaria entre régimen normal y salto dependen del nivel del embalse: para el umbral P90 real, la probabilidad de entrada p_{01} pasa de "
            f"{mrs_p90.loc['>=65%', 'p01_normal_to_jump']:.4f} con embalses altos (≥ 65%) a {mrs_p90.loc['35-45%', 'p01_normal_to_jump']:.4f} en el tramo 35–45%, "
            f"mientras que la persistencia en salto p_{{11}} asciende a {mrs_p90.loc['<35%', 'p11_stay_in_jump']:.4f} por debajo del 35% de volumen útil (donde el {mrs_p90.loc['<35%', 'empirical_jump_share']*100:.2f}% de los días permanece en régimen de salto). "
            "Esta combinación de sobredispersión severa y persistencia dependiente del estado hidrológico descarta supuestos de Poisson homogéneo y respalda la formulación de un modelo Markov Regime-Switching con probabilidades de transición variantes en el tiempo (TVTP-MRS) acoplado a severidad de cola para la Fase 2."
        ),
        _table_markov(mrs),
        FigureBlock(
            caption="**Figura 5.** Validación en pesos constantes (diciembre de 2025) del módulo TVTP-MRS: probabilidades empíricas de transición condicionadas al embalse y comparación de la distribución empírica de días con salto frente al modelo Poisson teórico.",
            path=FIGURES_DIR / "fig7_transiciones_mrs_real_vs_poisson.png",
            max_h_px=270,
            docx_width_in=6.0,
        ),

        # ---------------- SECCIÓN 5 ----------------
        Heading(1, "5. Selección de variables por horizonte temporal (15 días a 6 meses)"),
        Heading(2, "5.1 Análisis de estacionariedad, colinealidad y autocorrelación"),
        Paragraph(
            "Todo el análisis de selección de características (`src/features/horizon_selection.py`) se restringió estrictamente a las 192 quincenas del bloque inicial de entrenamiento (2006-12-Q1 a 2014-11-Q2), antes del primer origen de validación. "
            "Las pruebas ADF y KPSS (Tabla 7) evidencian que `reservoir_useful_pct`, `inflows_pct_mean`, `inflows_to_demand`, `coal_price_real`, `ratio_spot_scarcity` y `jump_days_p90` son estacionarias en niveles, "
            "mientras que `demand_sin_gwh`, `ise_lag2m`, `gas_price_real`, `scarcity_price_real`, `avail_capacity_mw`, `thermal_gen_gwh` y ambos precios de contratos exhiben raíz unitaria en niveles y se tornan estacionarias al diferenciarlas (con resultado ambiguo únicamente para el ISE diferenciado). "
            "A su vez, los valores VIF (Tabla 8) confirman una fuerte redundancia entre pares estructurales como `inflows_to_demand` frente a `inflows_pct_mean` (VIF > 327) y entre las series de precios en niveles (`spot_price_mean_real`, `contract_reg_price_real`, `contract_unreg_price_real`)."
        ),
        _table_stationarity(data["adf_kpss"]),  # type: ignore[arg-type]
        _table_vif(data["vif"]),  # type: ignore[arg-type]
        FigureBlock(
            caption="**Figura 6.** Funciones de autocorrelación simple (ACF) y parcial (PACF) del precio real de bolsa en la ventana inicial de entrenamiento (≤ 2014-11-Q2).",
            path=HS_DIR / "figures" / "fig_hs3_acf_pacf_target.png",
            max_h_px=215,
            docx_width_in=5.6,
        ),

        Heading(2, "5.2 Peso relativo de las variables según el horizonte de pronóstico"),
        Paragraph(
            "La Tabla 9 y las Figuras 7 a 9 muestran cómo evoluciona la fuerza predictiva de cada variable entre 15 días y 6 meses. "
            "En niveles, la inercia del propio precio de bolsa (`spot_price_mean_real`) domina en el corto plazo (Spearman ρ = +0.889 a 15 días) pero decae de manera sostenida hacia ρ = +0.622 a 3 meses y +0.514 a 6 meses. "
            "En contraste, el índice `oni` mantiene casi intacta su señal desde 15 días hasta 3 meses (ρ = +0.565 → +0.512) y los precios de combustibles internacionales adquieren mayor peso relativo entre 2 y 6 meses. "
            "Al repetir el análisis en primeras diferencias (`horizon_selection_diff`, Figura 9 y Tabla 10) para eliminar correlaciones espurias inducidas por tendencias comunes en demanda, ISE y contratos, emergen en los primeros lugares los aportes hídricos, el déficit de embalse, el diferencial bolsa–contrato no regulado y la razón bolsa/escasez."
        ),
        _table_spearman_all(data["ccf"]),  # type: ignore[arg-type]
        _table_selected_features(data["sel_lvl"], data["sel_diff"]),  # type: ignore[arg-type]
        FigureBlock(
            caption="**Figura 7.** Mapa de calor de correlación de Spearman entre variables en t y el precio real de bolsa en t+h (niveles, entrenamiento ≤ 2014-11-Q2).",
            path=HS_DIR / "figures" / "fig_hs2_ccf_heatmap.png",
            max_h_px=275,
            docx_width_in=4.7,
        ),
        FigureBlock(
            caption="**Figura 8.** Información mutua normalizada por horizonte temporal en niveles (≤ 2014-11-Q2).",
            path=HS_DIR / "figures" / "fig_hs1_mutual_info_heatmap.png",
            max_h_px=275,
            docx_width_in=4.7,
        ),
        FigureBlock(
            caption="**Figura 9.** Correlación de Spearman por horizonte evaluada en primeras diferencias (≤ 2014-11-Q2), controlando tendencias compartidas.",
            path=HS_DIFF_DIR / "figures" / "fig_hs2_ccf_heatmap.png",
            max_h_px=275,
            docx_width_in=4.7,
        ),

        Heading(2, "5.3 Prueba formal de valor predictivo del Contrato No Regulado"),
        Paragraph(
            "Para verificar si la elevada correlación observada en niveles del Contrato No Regulado (ρ = 0.553–0.683 entre 15 días y 3 meses) se traduce en menor error fuera de muestra, se evaluó un modelo `RidgeDirecto` en validación walk-forward comparando el bloque físico base frente a especificaciones incrementales con `contract_unreg_price_real` y `spread_spot_unreg_lag1` (Tabla 11). "
            "Los resultados muestran que el bloque base obtiene menor RMSE en los cinco horizontes y que la diferencia frente a `Base+NoRegulado` no es estadísticamente significativa en ningún horizonte (p = "
            f"{dm_unreg['p_value'].min():.4f} a {dm_unreg['p_value'].max():.4f}), confirmando que la información del contrato ya se encuentra colinealmente contenida en el precio rezagado y los fundamentos hidrológicos."
        ),
        _table_contract_test(data["unreg_metrics"], dm_unreg),  # type: ignore[arg-type]

        # ---------------- SECCIÓN 6 ----------------
        Heading(1, "6. Evaluación cuantitativa en validación walk-forward"),
        Heading(2, "6.1 Protocolo experimental y configuración de los referentes"),
        Paragraph(
            "El motor `src/evaluation/walk_forward.py` implementa validación cronológica de ventana expansiva partiendo de 192 quincenas iniciales (hasta 2014-11-Q2) y avanzando de a una quincena hasta completar 266 orígenes de evaluación (con reajuste completo de parámetros cada 6 quincenas para modelos iterativos). "
            "Toda transformación de escala (estandarización z y parámetros de pérdida) se ajusta exclusivamente con la información disponible hasta cada origen. "
            "Además del protocolo cronológico estándar (escenario normal), se ejecutó una prueba de estrés ciega en la que se enmascaran los objetivos y ventanas pertenecientes a El Niño 2009–10, 2015–16 y 2023–24 dentro del conjunto de entrenamiento de cada origen, evaluando así la capacidad de extrapolación física ante escasez no observada."
        ),
        Paragraph(
            "El orden del referente `SARIMA` univariado en logaritmos del precio real se seleccionó exclusivamente sobre las primeras 192 quincenas por criterio AIC (Tabla 12), eligiendo `(1, 1, 2)(0, 0, 0, 0)`. "
            "Para `SARIMAX` y `RidgeDirecto`, cada horizonte h utiliza regresores estrictamente causales observados en el origen (`reservoir_useful_pct`, `inflows_pct_mean`, `oni`, `thermal_gen_gwh` y `gas_price_real`, junto con armónicos `sin_season` y `cos_season` determinísticos). "
            "Los modelos `GRU` y `PI-GRU` se ejecutaron como prototipos iniciales de una sola semilla (`seed = 42`, sin búsqueda de hiperparámetros ni calibración conforme) con la configuración base descrita en la Sección 2.4."
        ),
        _table_sarima_order(data["sarima_order"]),  # type: ignore[arg-type]

        Heading(2, "6.2 Resultados globales (escenarios normal y ciego)"),
        _table_global_point_normal(data["metrics_norm"]),  # type: ignore[arg-type]
        _table_global_prob_normal(data["metrics_norm"]),  # type: ignore[arg-type]
        _table_global_blind(data["metrics_ciego"]),  # type: ignore[arg-type]

        Heading(2, "6.3 Resultados segmentados por régimen hidrológico (El Niño vs. Normal)"),
        _table_regime_detailed(data["reg_norm"], data["reg_ciego"]),  # type: ignore[arg-type]

        Heading(2, "6.4 Pruebas estadísticas de Diebold–Mariano"),
        _table_dm_naive(data["dm_naive_norm"]),  # type: ignore[arg-type]
        _table_dm_pairs(dm_norm, "**Tabla 18.** Pruebas de Diebold–Mariano entre pares clave en entrenamiento normal."),
        _table_dm_pairs(dm_ciego, "**Tabla 19.** Pruebas de Diebold–Mariano entre pares clave en prueba de estrés ciega."),

        Heading(2, "6.5 Análisis visual y lectura crítica de resultados"),
        FigureBlock(
            caption="**Figura 10.** Pronóstico walk-forward a 1 mes (h = 2) de `SARIMAX` con banda cuantílica P10–P90 en pesos constantes de diciembre de 2025 (2014–2025).",
            path=BENCH_DIR / "figures" / "fig_b1_pronostico_1m_sarimax_normal.png",
            max_h_px=245,
            docx_width_in=6.0,
        ),
        FigureBlock(
            caption="**Figura 11.** Comparación de RMSE por horizonte temporal (15d a 6m) entre referentes clásicos y prototipos neuronales bajo entrenamiento normal (global y solo El Niño).",
            path=BENCH_DIR / "figures" / "fig_b2_rmse_por_horizonte_normal.png",
            max_h_px=235,
            docx_width_in=6.1,
        ),
        FigureBlock(
            caption="**Figura 12.** Comparación de RMSE por horizonte temporal (15d a 6m) en prueba de estrés ciega (episodios El Niño excluidos del entrenamiento).",
            path=BENCH_DIR / "figures" / "fig_b2_rmse_por_horizonte_ciego.png",
            max_h_px=235,
            docx_width_in=6.1,
        ),
        Paragraph(
            "La lectura conjunta de las Tablas 13 a 19 y las Figuras 10 a 12 arroja cuatro conclusiones concretas. En primer lugar, todos los modelos informados superan ampliamente a `SeasonalNaive` en los horizontes cortos de 15 días (p ≤ 1.4×10^{-5} global y p ≤ 7.1×10^{-4} en El Niño bajo entrenamiento normal) y 1 mes en muestra global (p ≤ 0.011), confirmando que el precio colombiano no sigue una repetición anual simple. "
            "En segundo lugar, la incorporación de variables físicas en `SARIMAX` no altera de forma significativa el error promedio frente a `SARIMA` en la muestra global, pero produce reducciones estadísticamente significativas durante los episodios El Niño a 3 meses (DM = −2.030, p = 0.0472 normal; DM = −2.272, p = 0.0270 ciego) y a 6 meses en escenario normal (DM = −3.491, p = 0.0010)."
        ),
        Paragraph(
            "En tercer lugar, al enmascarar los episodios El Niño durante el entrenamiento (prueba ciega), la red `PI-GRU` con regularización física supera significativamente a la `GRU` estándar en 15 días (global DM = −4.360, p = 1.86×10^{-5}; El Niño DM = −3.743, p = 4.36×10^{-4}), en 1 mes (global DM = −2.147, p = 0.0327; El Niño DM = −2.029, p = 0.0473) y en 6 meses sobre El Niño (DM = −2.351, p = 0.0225, logrando el menor RMSE del experimento en ese horizonte: 530.45 COP/kWh). En entrenamiento normal también supera a `GRU` sobre El Niño a 3 meses (DM = −2.528, p = 0.0144). "
            "No obstante, en cuarto lugar, estos resultados neuronales deben interpretarse con cautela: en 15 días y 1 mes global, los prototipos `GRU` y `PI-GRU` sin optimización de hiperparámetros aún registran errores significativamente mayores que `SARIMAX` (por ejemplo `PI-GRU` vs. `SARIMAX` a 15 días normal: DM = +3.899, p = 1.2×10^{-4}; a 1 mes normal: DM = +2.575, p = 0.0106) y exhiben subcobertura en los intervalos P10–P90 (47.1%–61.5% en `GRU` y 32.9%–51.7% en `PI-GRU`, frente al 61.2%–74.3% de `SARIMAX` y al 80% nominal)."
        ),

        # ---------------- SECCIÓN 7 ----------------
        Heading(1, "7. Organización del repositorio, pruebas automáticas y reproducibilidad"),
        Paragraph(
            "El trabajo se organizó en paralelo mediante dos ramas de desarrollo ya integradas en la rama `main`: Andrés Felipe Maestre Badillo (Persona A) ejecutó la auditoría de Sinergox, descarga e integración de XM, deflación exploratoria y caracterización física y de saltos; Santiago Galvis Correa (Persona B) ejecutó la ingesta causal de fuentes externas, la selección de variables por horizonte, el motor walk-forward y la evaluación de modelos de referencia y prototipos neuronales; el acoplamiento del dataset maestro (Día 11) y la suite de validación se consolidaron en conjunto."
        ),
        _table_repo_inventory(),
        Paragraph(
            "La verificación automatizada en el entorno local (`pytest -v` sobre los 9 archivos en `tests/`) registra 45 pruebas aprobadas y 1 prueba omitida (`tests/test_pi_rnn_and_chronos.py` se omite en el entorno base cuando la dependencia opcional `torch` de Fase 2 no está instalada en `.venv`; las corridas completas con redes se ejecutaron con PyTorch y sus salidas verificadas residen en `reports/benchmarks/`). Todo el flujo de datos y resultados se reproduce con los comandos siguientes:"
        ),
        CodeBlock(
            ".venv\\Scripts\\python.exe -m src.ingestion.xm_downloader\n"
            ".venv\\Scripts\\python.exe -m src.ingestion.xm_aggregator\n"
            ".venv\\Scripts\\python.exe -m src.eda.xm_physical_eda\n"
            ".venv\\Scripts\\python.exe -m src.ingestion.ext_downloader\n"
            ".venv\\Scripts\\python.exe -m src.ingestion.merge_master_dataset\n"
            ".venv\\Scripts\\python.exe -m src.eda.xm_physical_eda_real\n"
            ".venv\\Scripts\\python.exe -m src.features.horizon_selection\n"
            ".venv\\Scripts\\python.exe -m src.features.horizon_selection --transform diff --out reports/horizon_selection_diff\n"
            ".venv\\Scripts\\python.exe -m src.evaluation.run_benchmarks --with-nn\n"
            ".venv\\Scripts\\python.exe -m src.evaluation.plot_results --mode normal\n"
            ".venv\\Scripts\\python.exe -m src.evaluation.plot_results --mode ciego\n"
            ".venv\\Scripts\\python.exe -m pytest -v"
        ),

        # ---------------- SECCIÓN 8 ----------------
        Heading(1, "8. Limitaciones, puntos de validación con el director y plan de Fase 2"),
        Paragraph(
            "Antes de iniciar el ajuste definitivo de hiperparámetros y los módulos pendientes de la Fase 2, se presentan cinco decisiones metodológicas para validar con el director del proyecto:"
        ),
        ListBlock(
            [
                "**Inicio de la ventana histórica común (2006-12 a 2025-12):** Confirmar este punto de corte (458 quincenas y 229 meses sin datos faltantes), determinado por el inicio del registro oficial del Precio de Escasez en Sinergox.",
                "**Representación de combustibles térmicos:** Confirmar la validez de usar Henry Hub y carbón térmico australiano convertidos a COP vía TRM para cubrir todo el horizonte 2006–2025, o definir si en Fase 2 se incluye un análisis de sensibilidad con series nacionales disponibles desde 2015 (UPME / Gestor del Mercado de Gas).",
                "**Inclusión de la sequía tardía de septiembre–noviembre de 2024:** Definir si se reporta formalmente como subrégimen de estrés hidrológico adicional junto a las ventanas oficiales ONI de El Niño, dado su promedio real de 1,148.7 COP/kWh.",
                "**Selección de variables en niveles frente a primeras diferencias:** Confirmar el uso complementario de ambas transformaciones para controlar correlaciones espurias de tendencia en la definición final de predictores.",
                "**Evaluación zero-shot de Chronos-2:** Confirmar el visto bueno para ejecutar la corrida completa con los pesos reales de `amazon/chronos-2` mediante el adaptador causal ya probado, dejando documentada la salvedad sobre la fecha de corte de preentrenamiento del modelo fundacional.",
            ],
            ordered=True,
        ),
        Paragraph(
            "Para las semanas 3 a 6 (Fase 2), el plan de trabajo contempla cuatro tareas prioritarias: (i) optimización sistemática de hiperparámetros y evaluación multi-semilla para `PI-GRU` y `PI-LSTM` (arquitectura, ventana L, pesos físicos λ_{mono} y λ_{escasez}) junto con calibración de intervalos por Predicción Conforme para llevar la cobertura P10–P90 hacia el 80% nominal; "
            "(ii) ejecución oficial del referente `Chronos-2` (univariado y con covariables físicas pasadas); "
            "(iii) estimación por máxima verosimilitud del módulo `TVTP-MRS + POT/GPD` sobre la serie diaria real para proyectar el número esperado de días con salto y su severidad condicionada al nivel de embalse; y "
            "(iv) estudio completo de explicabilidad mediante Permutation Importance, ablación de términos físicos y mapas de valores SHAP desde 15 días hasta 6 meses."
        ),
    ]
    return blocks


# ---------------------------------------------------------------------------
# Documento 2: Informe Resumido para el Director (~4–5 páginas)
# ---------------------------------------------------------------------------

def build_summary_blocks(data: dict[str, object]) -> list[Block]:
    episodes: pd.DataFrame = data["episodes"]  # type: ignore[assignment]
    jumps: pd.DataFrame = data["jumps_real"]  # type: ignore[assignment]
    m_norm: pd.DataFrame = data["metrics_norm"]  # type: ignore[assignment]
    reg_norm: pd.DataFrame = data["reg_norm"]  # type: ignore[assignment]
    reg_ciego: pd.DataFrame = data["reg_ciego"]  # type: ignore[assignment]
    dm_norm: pd.DataFrame = data["dm_norm"]  # type: ignore[assignment]
    dm_ciego: pd.DataFrame = data["dm_ciego"]  # type: ignore[assignment]

    p90_glob = jumps[(jumps["metric"] == "jump_days_p90_real") & (jumps["scope"].str.startswith("Global"))].iloc[0]

    # Tabla 3 resumida combinada: RMSE global + RMSE El Niño Normal/Ciego (15d, 1m, 3m, 6m) + Cob P10-P90 1m/3m
    g_rmse = _pivot_metric(m_norm, "rmse")
    g_cov = _pivot_metric(m_norm, "coverage_p10_p90")
    e_n = _pivot_metric(reg_norm[reg_norm["regimen"] == "El Niño"], "rmse")
    e_c = _pivot_metric(reg_ciego[reg_ciego["regimen"] == "El Niño"], "rmse")

    best_g = {h: g_rmse[h].min() for h in ["15d", "1m", "3m", "6m"]}
    best_en = {h: e_n[h].min() for h in ["15d", "1m", "3m", "6m"]}
    best_ec = {h: e_c[h].min() for h in ["15d", "1m", "3m", "6m"]}

    res_rows: list[list[str]] = []
    for m in MODEL_ORDER:
        g_cells = [
            f"**{g_rmse.loc[m, h]:.1f}**" if abs(g_rmse.loc[m, h] - best_g[h]) < 1e-6 else f"{g_rmse.loc[m, h]:.1f}"
            for h in ["15d", "1m", "3m", "6m"]
        ]
        nino_cells = []
        for h in ["15d", "1m", "3m", "6m"]:
            vn = e_n.loc[m, h]
            vc = e_c.loc[m, h]
            sn = f"**{vn:.1f}**" if abs(vn - best_en[h]) < 1e-6 else f"{vn:.1f}"
            sc = f"**{vc:.1f}**" if abs(vc - best_ec[h]) < 1e-6 else f"{vc:.1f}"
            nino_cells.append(f"{sn} / {sc}")
        if pd.notna(g_cov.loc[m, "1m"]):
            cov_cell = f"{g_cov.loc[m, '1m']*100:.1f}% / {g_cov.loc[m, '3m']*100:.1f}%"
        else:
            cov_cell = "— / —"
        res_rows.append([m] + g_cells + nino_cells + [cov_cell])

    t_summary_results = TableBlock(
        caption="**Tabla 3.** Resumen de desempeño en validación walk-forward (266 orígenes, pesos constantes dic-2025): RMSE global, RMSE solo en El Niño (Normal / Ciego) y cobertura P10–P90.",
        headers=[
            "Modelo",
            "Glob. 15d",
            "Glob. 1m",
            "Glob. 3m",
            "Glob. 6m",
            "Niño 15d (N/C)",
            "Niño 1m (N/C)",
            "Niño 3m (N/C)",
            "Niño 6m (N/C)",
            "Cob. 1m / 3m",
        ],
        rows=res_rows,
        alignments=["l", "r", "r", "r", "r", "r", "r", "r", "r", "c"],
        note="Nota. Valores en COP constantes de dic-2025/kWh. En El Niño (n = 56 hasta 3m; n = 53 en 6m), N corresponde a entrenamiento normal y C a prueba ciega sin El Niño.",
        font_pt=7.2,
        col_widths_in=[0.95, 0.56, 0.56, 0.56, 0.56, 0.78, 0.78, 0.78, 0.78, 0.64],
    )

    dm_sarimax_3m = dm_norm[(dm_norm["model_1"] == "SARIMAX") & (dm_norm["model_2"] == "SARIMA") & (dm_norm["periodos"] == "El Niño") & (dm_norm["horizonte"] == "3m")].iloc[0]
    dm_sarimax_6m = dm_norm[(dm_norm["model_1"] == "SARIMAX") & (dm_norm["model_2"] == "SARIMA") & (dm_norm["periodos"] == "El Niño") & (dm_norm["horizonte"] == "6m")].iloc[0]
    dm_pi_15d_c = dm_ciego[(dm_ciego["model_1"] == "PI-GRU") & (dm_ciego["model_2"] == "GRU") & (dm_ciego["periodos"] == "Todos") & (dm_ciego["horizonte"] == "15d")].iloc[0]
    dm_pi_1m_c = dm_ciego[(dm_ciego["model_1"] == "PI-GRU") & (dm_ciego["model_2"] == "GRU") & (dm_ciego["periodos"] == "Todos") & (dm_ciego["horizonte"] == "1m")].iloc[0]
    dm_pi_6m_nc = dm_ciego[(dm_ciego["model_1"] == "PI-GRU") & (dm_ciego["model_2"] == "GRU") & (dm_ciego["periodos"] == "El Niño") & (dm_ciego["horizonte"] == "6m")].iloc[0]

    blocks: list[Block] = [
        SummaryHeader(
            institution="UNIVERSIDAD AUTÓNOMA DE BUCARAMANGA (UNAB)",
            faculty_program="Facultad de Ingeniería · Programa de Ingeniería en Energía y Sostenibilidad",
            doc_label="PRIMER AVANCE DE PROYECTO DE GRADO — INFORME RESUMIDO",
            title="Pronóstico multitemporal informado por física del precio de bolsa en el MEM colombiano",
            subtitle_en="Basado en Degree_Project_Proposal.pdf (NRC 60816 · Periodo 202610)",
            meta_rows=[
                ("Estudiantes", "Andrés Felipe Maestre Badillo (U00071243) y Santiago Galvis Correa"),
                ("Director", "Cesar Giovanni Acevedo Arenas · Repositorio: github.com/afmae556/Trabajo-grado-mem-forecast (main)"),
                ("Fecha", "Diciembre de 2026"),
            ],
        ),

        Heading(1, "1. Propósito y estado general"),
        Paragraph(
            "Este primer avance consolida la infraestructura reproducible en Python, el conjunto de datos histórico auditado del Mercado de Energía Mayorista (MEM) y la primera batería comparativa de modelos de pronóstico desde 15 días hasta 6 meses. "
            "De acuerdo con la delimitación fijada en la propuesta, todo el modelado se apoya exclusivamente en fuentes públicas (XM Sinergox, NOAA, DANE y precios internacionales de combustibles con TRM), dejando cualquier módulo privado de optimización de portafolios fuera de la tesis como trabajo futuro."
        ),
        _table_objectives(),

        Heading(1, "2. Base de datos construida y decisiones metodológicas"),
        Paragraph(
            "Para resolver el tamaño acotado de la serie mensual (~229 meses desde diciembre de 2006) y atender el horizonte mínimo de 15 días requerido por la operación comercial, el modelado trabaja sobre quincenas calendario (Q1: días 1–15; Q2: días 16–fin, 24 quincenas/año). "
            "Esto genera exactamente 458 quincenas completas sin datos faltantes (2006-12-Q1 a 2025-12-Q2), habilita los horizontes de 15 días (h = 1), 1 mes (h = 2), 2 meses (h = 4), 3 meses (h = 6) y 6 meses (h = 12) y reconstruye los promedios mensuales oficiales ponderando por días (error máximo de conciliación: 2.3×10^{-13} COP/kWh). "
            "Durante la descarga de Sinergox (2000–2025, 9,497 días) se clasificaron 91 plantas térmicas incluyendo unidades históricas retiradas, se empalmó el Precio de Escasez vigente desde diciembre de 2006 y se corrigió un error de escala en la capacidad útil de enero de 2000."
        ),
        Paragraph(
            "Todas las series monetarias fueron deflactadas con el IPP de Oferta Interna del DANE a pesos constantes de diciembre de 2025 para corregir el efecto acumulado de la inflación (superior a 2.4x en el periodo), mientras que las fuentes externas (ONI de NOAA, ISE desestacionalizado del DANE y gas/carbón internacionales) ingresan respetando sus calendarios reales de divulgación (rezagos M−3 en Q1 y M−2 en Q2 para ONI e ISE; M−1 para combustibles). "
            "Como muestra la Tabla 2, la corrección inflacionaria modifica la lectura histórica: en términos reales El Niño 2015–16 alcanzó una media superior (741.0 COP/kWh) a la ventana oficial de 2023–24 (613.4 COP/kWh), aunque el estrés hidrológico posterior prolongó la crisis hacia septiembre–noviembre de 2024 (1,148.7 COP/kWh)."
        ),
        _table_episodes(episodes, "**Tabla 2.** Síntesis histórica en pesos nominales y constantes de diciembre de 2025 por episodio."),

        Heading(1, "3. Comportamiento físico, contratos y saltos diarios"),
        Paragraph(
            "Los datos reales confirman la cadena causal física del sistema: en entrenamiento inicial (≤ 2014-11-Q2), el ONI causal presenta correlación de Spearman de −0.59 con los aportes hídricos y +0.51 con la generación térmica, mientras el precio real crece de forma no lineal cuando el volumen útil de embalses desciende hacia el 45%. "
            "Respecto a la señal contractual, en primeras diferencias quincenales los contratos del Mercado No Regulado exhiben mayor acoplamiento con la bolsa (r = 0.5828) que los del Mercado Regulado (r = 0.3542). "
            "En el plano intrames, el conteo diario causal de saltos P90 en pesos reales muestra fuerte sobredispersión respecto a un proceso de Poisson (Var/Media = "
            f"{p90_glob['overdispersion_index_var_div_mean']:.2f}, y 13.03 sobre el Precio de Escasez), con rachas continuas de hasta 100 días en 2015–16 y probabilidades de transición diaria que crecen al bajar el embalse, justificando el desarrollo del módulo TVTP-MRS en Fase 2."
        ),
        FigureBlock(
            caption="**Figura 1.** Contraste entre series nominales y reales deflactadas por IPP (diciembre de 2025) para el precio de bolsa y los contratos del Mercado No Regulado.",
            path=FIGURES_DIR / "fig5_nominal_vs_real_ipp_bolsa.png",
            max_h_px=210,
            docx_width_in=5.8,
        ),

        Heading(1, "4. Primeros resultados de selección y pronóstico"),
        Paragraph(
            "En la muestra de entrenamiento inicial se observó que la importancia relativa de las variables cambia con el horizonte: la inercia del precio cae rápidamente entre 15 días y 3 meses (Spearman de +0.89 a +0.62), en tanto el ONI conserva casi toda su señal hasta los 3 meses (+0.57 a +0.51). "
            "Aunque el Contrato No Regulado muestra correlación alta en niveles, añadirlo al bloque físico en un modelo `RidgeDirecto` walk-forward no redujo el RMSE en ningún horizonte (Diebold–Mariano: p = 0.24 a 0.64) por redundancia con el precio rezagado y la tendencia compartida."
        ),
        Paragraph(
            "La Tabla 3 y la Figura 2 resumen la evaluación walk-forward sobre 266 orígenes (2014-11-Q2 a 2025-12-Q2), ejecutada tanto en entrenamiento normal como en prueba ciega (excluyendo los episodios El Niño del entrenamiento). "
            "Todos los modelos superan significativamente a `SeasonalNaive` en 15 días y 1 mes global (p ≤ 0.011). "
            "Durante El Niño, las variables físicas permiten que `SARIMAX` supere estadísticamente a `SARIMA` a 3 meses (p = "
            f"{dm_sarimax_3m['p_value']:.4f} normal) y a 6 meses (p = {dm_sarimax_6m['p_value']:.4f} normal). "
            "En la prueba ciega, el prototipo `PI-GRU` con regularización física supera significativamente a la `GRU` estándar a 15 días (p = "
            f"{dm_pi_15d_c['p_value']:.2e}), a 1 mes (p = {dm_pi_1m_c['p_value']:.4f}) y a 6 meses sobre El Niño (p = {dm_pi_6m_nc['p_value']:.4f}), alcanzando el menor error del grupo en ese horizonte (530.5 COP/kWh). "
            "Sin embargo, al tratarse de un prototipo de una sola semilla sin ajuste fino, `PI-GRU` aún queda por detrás de `SARIMAX` y `RidgeDirecto` en el corto plazo (15 días a 2 meses) y presenta subcobertura en sus intervalos P10–P90 (32.9%–51.7% frente a 61.2%–74.3% de `SARIMAX` y el 80% nominal)."
        ),
        t_summary_results,
        FigureBlock(
            caption="**Figura 2.** Pronóstico walk-forward a 1 mes (h = 2) de `SARIMAX` con banda P10–P90 en pesos constantes (2014–2025).",
            path=BENCH_DIR / "figures" / "fig_b1_pronostico_1m_sarimax_normal.png",
            max_h_px=195,
            docx_width_in=5.8,
        ),

        Heading(1, "5. Puntos para validar con el director y próximos pasos"),
        ListBlock(
            [
                "**Ventana común (2006-12 a 2025-12):** Confirmar este rango de 458 quincenas sin nulos fijado por el inicio del Precio de Escasez.",
                "**Proxy de combustibles:** Validar el uso de Henry Hub y carbón australiano en COP para cubrir todo 2006–2025, o agregar sensibilidad desde 2015 con series locales (UPME / Gestor del Mercado de Gas).",
                "**Sequía tardía de 2024 (sep–nov):** Definir si se analiza explícitamente como régimen adicional de estrés junto a las ventanas ONI de El Niño.",
                "**Selección en niveles vs. cambios:** Confirmar mantener ambas vistas para evitar correlaciones espurias de tendencia.",
                "**Corrida de Chronos-2:** Confirmar autorización para ejecutar los pesos reales de `amazon/chronos-2` con el adaptador causal ya probado, documentando la salvedad de fecha de corte.",
            ],
            ordered=True,
        ),
        Paragraph(
            "**Próximos pasos (Semanas 3–6) y verificación:** Optimización multi-semilla de `PI-GRU` y `PI-LSTM`, calibración conforme para alcanzar 80% de cobertura P10–P90, corrida oficial de `Chronos-2`, ajuste por máxima verosimilitud del módulo de saltos `TVTP-MRS + POT/GPD` y análisis SHAP completo de 15 días a 6 meses. La suite automatizada sobre los 9 archivos de prueba reporta 45 pruebas aprobadas y 1 omitida (prueba de redes/Chronos que requiere instalar `torch` opcional de Fase 2 en este entorno)."
        ),
    ]
    return blocks


# ---------------------------------------------------------------------------
# Renderizador HTML -> PDF (Microsoft Edge Headless, blanco y negro)
# ---------------------------------------------------------------------------

def _render_block_html(blk: Block, *, in_cover: bool = False) -> str:
    if isinstance(blk, CoverPage):
        meta_html = "\n".join(
            f"<tr><th>{html.escape(k)}</th><td>{_to_html(v)}</td></tr>"
            for k, v in blk.meta_rows
        )
        return (
            '<div class="cover-page">'
            f'  <div class="cover-top">'
            f'    <div class="inst">{html.escape(blk.institution)}</div>'
            f'    <div class="fac">{html.escape(blk.faculty)}</div>'
            f'    <div class="prog">{html.escape(blk.program)}</div>'
            '  </div>'
            '  <div class="cover-center">'
            f'    <div class="doc-label">{html.escape(blk.doc_label)}</div>'
            f'    <h1 class="cover-title">{html.escape(blk.title)}</h1>'
            f'    <div class="cover-sub">{html.escape(blk.subtitle_en)}</div>'
            '    <div class="cover-rule"></div>'
            f'    <table class="cover-meta">{meta_html}</table>'
            '  </div>'
            f'  <div class="cover-bottom">{html.escape(blk.place_date)}</div>'
            '</div>'
        )
    if isinstance(blk, SummaryHeader):
        meta_html = "\n".join(
            f"<div><strong>{html.escape(k)}:</strong> {_to_html(v)}</div>"
            for k, v in blk.meta_rows
        )
        return (
            '<div class="summary-header">'
            f'  <div class="inst">{html.escape(blk.institution)} · {html.escape(blk.faculty_program)}</div>'
            f'  <div class="doc-label">{html.escape(blk.doc_label)}</div>'
            f'  <h1 class="sum-title">{html.escape(blk.title)}</h1>'
            f'  <div class="sum-sub">{html.escape(blk.subtitle_en)}</div>'
            f'  <div class="sum-meta">{meta_html}</div>'
            '</div>'
        )
    if isinstance(blk, TocBlock):
        items = "\n".join(f"<li>{html.escape(item)}</li>" for item in blk.items)
        return f'<div class="toc"><h2>{html.escape(blk.title)}</h2><ul class="toc-list">{items}</ul></div>'
    if isinstance(blk, Heading):
        tag = f"h{blk.level}"
        return f"<{tag}>{_to_html(blk.text)}</{tag}>"
    if isinstance(blk, Paragraph):
        return f"<p>{_to_html(blk.text)}</p>"
    if isinstance(blk, ListBlock):
        tag = "ol" if blk.ordered else "ul"
        items = "\n".join(f"<li>{_to_html(it)}</li>" for it in blk.items)
        return f"<{tag}>{items}</{tag}>"
    if isinstance(blk, Equation):
        eq_lines = "<br/>".join(_to_html(line) for line in blk.lines)
        return (
            '<div class="eq-row">'
            f'  <div class="eq-expr">{eq_lines}</div>'
            f'  <div class="eq-num">({html.escape(blk.number)})</div>'
            '</div>'
        )
    if isinstance(blk, CodeBlock):
        return f'<pre class="code-block"><code>{html.escape(blk.text)}</code></pre>'
    if isinstance(blk, TableBlock):
        align_css = {"l": "left", "r": "right", "c": "center"}
        colgroup = ""
        if blk.col_widths_in:
            tot = sum(blk.col_widths_in)
            cols = "".join(f'<col style="width: {w / tot * 100:.2f}%"/>' for w in blk.col_widths_in)
            colgroup = f"<colgroup>{cols}</colgroup>"
        elif blk.col_widths_pct:
            cols = "".join(f'<col style="width: {w:.2f}%"/>' for w in blk.col_widths_pct)
            colgroup = f"<colgroup>{cols}</colgroup>"

        ths = "".join(
            f'<th style="text-align: {align_css[a]};">{_to_html(h)}</th>'
            for h, a in zip(blk.headers, blk.alignments)
        )
        trs: list[str] = []
        ncols = len(blk.headers)
        for r_idx, row in enumerate(blk.rows):
            if r_idx in blk.section_rows:
                trs.append(
                    f'<tr class="panel-row"><td colspan="{ncols}" style="text-align: left;">{_to_html(row[0])}</td></tr>'
                )
            else:
                cls = ' class="bold-row"' if r_idx in blk.bold_rows else ""
                tds = "".join(
                    f'<td style="text-align: {align_css[a]};">{_to_html(c)}</td>'
                    for c, a in zip(row, blk.alignments)
                )
                trs.append(f"<tr{cls}>{tds}</tr>")
        note_html = f'<div class="table-note">{_to_html(blk.note)}</div>' if blk.note else ""
        return (
            '<div class="table-wrap">'
            f'  <div class="table-caption">{_to_html(blk.caption)}</div>'
            f'  <table class="booktabs" style="font-size: {blk.font_pt:.1f}pt;">{colgroup}'
            f'    <thead><tr>{ths}</tr></thead>'
            f'    <tbody>{"".join(trs)}</tbody>'
            '  </table>'
            f'  {note_html}'
            '</div>'
        )
    if isinstance(blk, FigureBlock):
        uri = blk.path.resolve().as_uri()
        return (
            '<figure class="acad-fig">'
            f'  <img src="{uri}" style="max-height: {blk.max_h_px}px;" alt="{html.escape(blk.caption)}"/>'
            f'  <figcaption>{_to_html(blk.caption)}</figcaption>'
            '</figure>'
        )
    if isinstance(blk, PageBreak):
        return '<div class="page-break"></div>'
    return ""


def render_html_to_pdf(
    blocks: list[Block],
    out_pdf: Path,
    *,
    is_detailed: bool,
) -> None:
    body_pt = "9.8pt" if is_detailed else "9.9pt"
    body_lh = "1.38" if is_detailed else "1.38"
    margins = "2.0cm 1.9cm 2.0cm 1.9cm" if is_detailed else "1.8cm 1.8cm 1.85cm 1.8cm"
    first_page_css = "@page :first { @bottom-center { content: none; } }" if is_detailed else ""

    body_html = "\n".join(_render_block_html(b) for b in blocks)
    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Primer Avance de Proyecto de Grado — MEM Colombia</title>
<style>
  @page {{
    size: letter;
    margin: {margins};
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #000000;
    }}
  }}
  {first_page_css}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Georgia, serif;
    color: #000000;
    background: #FFFFFF;
    font-size: {body_pt};
    line-height: {body_lh};
    margin: 0;
  }}
  code, pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.3pt;
    color: #000000;
    background: #FFFFFF;
  }}
  sub, sup {{
    line-height: 0;
    font-size: 75%;
  }}
  .page-break {{ break-before: page; page-break-before: always; }}

  /* Portada académica monocromática */
  .cover-page {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 23.6cm;
    text-align: center;
    break-after: page;
    page-break-after: always;
  }}
  .cover-top {{ padding-top: 10px; }}
  .cover-top .inst {{ font-size: 12.5pt; font-weight: bold; letter-spacing: 0.4px; }}
  .cover-top .fac {{ font-size: 11pt; margin-top: 4px; }}
  .cover-top .prog {{ font-size: 11pt; margin-top: 2px; }}
  .cover-center {{ margin: auto 0; padding: 18px 8px; }}
  .cover-center .doc-label {{
    font-size: 10pt;
    font-weight: bold;
    letter-spacing: 0.6px;
    margin-bottom: 18px;
  }}
  .cover-title {{
    font-size: 16.5pt;
    font-weight: bold;
    line-height: 1.28;
    margin: 0 0 12px 0;
    text-align: center;
    border: none;
    padding: 0;
  }}
  .cover-sub {{
    font-size: 10.5pt;
    font-style: italic;
    color: #222222;
    margin: 0 auto 20px auto;
    max-width: 90%;
  }}
  .cover-rule {{
    border-top: 1pt solid #000000;
    width: 65%;
    margin: 16px auto 20px auto;
  }}
  .cover-meta {{
    width: 88%;
    margin: 0 auto;
    border-collapse: collapse;
    text-align: left;
    font-size: 10pt;
  }}
  .cover-meta th, .cover-meta td {{
    padding: 5px 8px;
    vertical-align: top;
    border-bottom: 0.4pt solid #CCCCCC;
  }}
  .cover-meta th {{ width: 32%; font-weight: bold; }}
  .cover-meta tr:last-child th, .cover-meta tr:last-child td {{ border-bottom: none; }}
  .cover-bottom {{ font-size: 10.5pt; font-weight: bold; padding-bottom: 6px; }}

  /* Encabezado compacto del informe resumido */
  .summary-header {{
    border-bottom: 1.2pt solid #000000;
    padding-bottom: 8px;
    margin-bottom: 10px;
  }}
  .summary-header .inst {{ font-size: 9pt; font-weight: bold; letter-spacing: 0.3px; }}
  .summary-header .doc-label {{ font-size: 8.5pt; font-weight: bold; margin-top: 2px; color: #222222; }}
  .summary-header .sum-title {{
    font-size: 13.5pt;
    font-weight: bold;
    line-height: 1.22;
    margin: 5px 0 3px 0;
    border: none;
    padding: 0;
    text-align: left;
  }}
  .summary-header .sum-sub {{ font-size: 9pt; font-style: italic; color: #222222; margin-bottom: 5px; }}
  .summary-header .sum-meta {{ font-size: 8.8pt; line-height: 1.32; }}

  /* Tabla de contenido simple */
  .toc {{
    border-top: 0.8pt solid #000000;
    border-bottom: 0.8pt solid #000000;
    padding: 8px 4px 10px 4px;
    margin-bottom: 14px;
  }}
  .toc h2 {{ margin: 0 0 6px 0; border: none; padding: 0; font-size: 11.5pt; }}
  .toc-list {{ list-style: none; padding-left: 0; margin: 0; font-size: 9.5pt; line-height: 1.45; }}

  /* Encabezados de sección */
  h1 {{
    font-size: 12.5pt;
    font-weight: bold;
    color: #000000;
    border-bottom: 0.9pt solid #000000;
    padding-bottom: 2px;
    margin: 14px 0 6px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 10.8pt;
    font-weight: bold;
    color: #000000;
    margin: 10px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    font-weight: bold;
    font-style: italic;
    margin: 8px 0 3px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 3px 0 7px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 2.5px;
    text-align: justify;
  }}

  /* Ecuaciones numeradas */
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5px 0 7px 0;
    padding: 3px 6px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .eq-expr {{
    flex: 1;
    text-align: center;
    font-style: italic;
    font-size: 9.6pt;
  }}
  .eq-num {{
    width: 38px;
    text-align: right;
    font-size: 9.4pt;
  }}

  /* Bloque de código */
  pre.code-block {{
    border-top: 0.6pt solid #000000;
    border-bottom: 0.6pt solid #000000;
    padding: 6px 8px;
    margin: 6px 0 8px 0;
    white-space: pre-wrap;
    line-height: 1.32;
    font-size: 8pt;
    break-inside: avoid;
  }}

  /* Tablas estilo booktabs */
  .table-wrap {{
    margin: 8px 0 10px 0;
  }}
  .table-caption {{
    font-size: 8.8pt;
    line-height: 1.32;
    margin-bottom: 4px;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }}
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    border-top: 1.2pt solid #000000;
    border-bottom: 1.2pt solid #000000;
    background: #FFFFFF;
  }}
  table.booktabs thead {{ display: table-header-group; }}
  table.booktabs th {{
    background: #FFFFFF;
    color: #000000;
    font-weight: bold;
    border-bottom: 0.75pt solid #000000;
    padding: 3.5px 4px;
    vertical-align: bottom;
    word-wrap: break-word;
  }}
  table.booktabs td {{
    padding: 2.5px 4px;
    vertical-align: top;
    border-bottom: 0.35pt solid #CCCCCC;
    word-wrap: break-word;
  }}
  table.booktabs tbody tr:last-child td {{ border-bottom: none; }}
  table.booktabs tr {{ break-inside: avoid; page-break-inside: avoid; }}
  table.booktabs tr.panel-row {{
    break-after: avoid;
    page-break-after: avoid;
  }}
  table.booktabs tr.panel-row td {{
    background: #FFFFFF;
    font-weight: bold;
    border-top: 0.6pt solid #000000;
    border-bottom: 0.45pt solid #666666;
    padding-top: 5px;
    padding-bottom: 3px;
  }}
  table.booktabs tr.bold-row td {{ font-weight: bold; }}
  .table-note {{
    font-size: 8pt;
    color: #333333;
    line-height: 1.3;
    margin-top: 3px;
    text-align: justify;
  }}

  /* Figuras */
  figure.acad-fig {{
    margin: 8px 0 10px 0;
    padding: 0;
    text-align: center;
    background: #FFFFFF;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.acad-fig img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto 4px auto;
  }}
  figure.acad-fig figcaption {{
    font-size: 8.4pt;
    color: #222222;
    line-height: 1.32;
    text-align: justify;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""

    tmp_html = out_pdf.with_suffix(".tmp.html")
    tmp_html.write_text(html_doc, encoding="utf-8")
    try:
        browser = next((p for p in EDGE_PATHS if p.exists()), None)
        if browser is None:
            raise FileNotFoundError("No se encontró Microsoft Edge ni Chrome para renderizar el PDF.")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_pdf.exists() or out_pdf.stat().st_size == 0:
            raise RuntimeError(f"Falló la generación de PDF (rc={proc.returncode}): {proc.stderr}")
    finally:
        tmp_html.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Renderizador DOCX monocromático (python-docx)
# ---------------------------------------------------------------------------

def _set_cell_borders(cell, *, top: str | None = None, bottom: str | None = None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    existing = tc_pr.find(qn("w:tcBorders"))
    if existing is not None:
        tc_pr.remove(existing)
    borders = OxmlElement("w:tcBorders")
    spec = {
        "top": top or "none",
        "bottom": bottom or "none",
        "left": "none",
        "right": "none",
    }
    for edge, style in spec.items():
        el = OxmlElement(f"w:{edge}")
        if style == "none":
            el.set(qn("w:val"), "none")
        else:
            sz, color = style.split(":")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        borders.append(el)
    tc_pr.append(borders)


def _set_table_no_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tbl_pr.append(borders)


def _set_cell_margins(cell, top_dxa: int = 55, bottom_dxa: int = 55, left_dxa: int = 65, right_dxa: int = 65) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    existing = tc_pr.find(qn("w:tcMar"))
    if existing is not None:
        tc_pr.remove(existing)
    mar = OxmlElement("w:tcMar")
    for side, val in [("top", top_dxa), ("bottom", bottom_dxa), ("left", left_dxa), ("right", right_dxa)]:
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tc_pr.append(mar)


def _set_row_cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def _add_bottom_border_p(paragraph, sz: str = "6", color: str = "000000") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="3" w:color="{color}"/></w:pBdr>'
    )
    p_pr.append(p_bdr)


def _add_top_bottom_border_p(paragraph, sz_top: str = "6", sz_bot: str = "6") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz_top}" w:space="4" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="{sz_bot}" w:space="4" w:color="000000"/>'
        '</w:pBdr>'
    )
    p_pr.append(p_bdr)


def _add_page_number_footer(section, *, suppress_first: bool) -> None:
    section.different_first_page_header_footer = suppress_first
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    _set_run_font(run, "Times New Roman", size_pt=9.0)
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def render_docx(blocks: list[Block], out_docx: Path, *, is_detailed: bool) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    if is_detailed:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(1.9)
        sec.right_margin = Cm(1.9)
    else:
        sec.top_margin = Cm(1.8)
        sec.bottom_margin = Cm(1.85)
        sec.left_margin = Cm(1.8)
        sec.right_margin = Cm(1.8)

    _add_page_number_footer(sec, suppress_first=is_detailed)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    r_pr = normal._element.get_or_add_rPr()
    r_fonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "cs"):
        r_fonts.set(qn(f"w:{attr}"), "Times New Roman")
    r_pr.insert(0, r_fonts)

    align_map = {"l": WD_ALIGN_PARAGRAPH.LEFT, "r": WD_ALIGN_PARAGRAPH.RIGHT, "c": WD_ALIGN_PARAGRAPH.CENTER}
    body_pt = 10.0

    for blk in blocks:
        if isinstance(blk, CoverPage):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p, f"**{blk.institution}**", base_size_pt=12.5)

            p2 = doc.add_paragraph()
            p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p2.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p2, blk.faculty, base_size_pt=11.0)

            p3 = doc.add_paragraph()
            p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p3.paragraph_format.space_after = Pt(72)
            _add_inline_runs(p3, blk.program, base_size_pt=11.0)

            pl = doc.add_paragraph()
            pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pl.paragraph_format.space_after = Pt(14)
            _add_inline_runs(pl, f"**{blk.doc_label}**", base_size_pt=10.0)

            pt = doc.add_paragraph()
            pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pt.paragraph_format.space_after = Pt(10)
            _add_inline_runs(pt, f"**{blk.title}**", base_size_pt=16.0)

            ps = doc.add_paragraph()
            ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ps.paragraph_format.space_after = Pt(24)
            _add_inline_runs(ps, f"*{blk.subtitle_en}*", base_size_pt=10.5, color_rgb=(34, 34, 34))
            _add_bottom_border_p(ps, sz="6")

            tbl = doc.add_table(rows=len(blk.meta_rows), cols=2)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_no_borders(tbl)
            for idx, (k, v) in enumerate(blk.meta_rows):
                row = tbl.rows[idx]
                _set_row_cant_split(row)
                c0, c1 = row.cells[0], row.cells[1]
                c0.width, c1.width = Inches(1.9), Inches(4.6)
                bot = "3:CCCCCC" if idx < len(blk.meta_rows) - 1 else None
                _set_cell_borders(c0, bottom=bot)
                _set_cell_borders(c1, bottom=bot)
                _set_cell_margins(c0, 60, 60, 80, 80)
                _set_cell_margins(c1, 60, 60, 80, 80)
                p_k = c0.paragraphs[0]
                p_k.paragraph_format.space_after = Pt(0)
                _add_inline_runs(p_k, f"**{k}**", base_size_pt=10.0)
                p_v = c1.paragraphs[0]
                p_v.paragraph_format.space_after = Pt(0)
                _add_inline_runs(p_v, v, base_size_pt=10.0)

            pb = doc.add_paragraph()
            pb.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pb.paragraph_format.space_before = Pt(90)
            _add_inline_runs(pb, f"**{blk.place_date}**", base_size_pt=10.5)
            doc.add_page_break()

        elif isinstance(blk, SummaryHeader):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p, f"**{blk.institution} · {blk.faculty_program}**", base_size_pt=9.0)

            p_lbl = doc.add_paragraph()
            p_lbl.paragraph_format.space_after = Pt(3)
            _add_inline_runs(p_lbl, f"**{blk.doc_label}**", base_size_pt=8.5, color_rgb=(34, 34, 34))

            p_t = doc.add_paragraph()
            p_t.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p_t, f"**{blk.title}**", base_size_pt=13.5)

            p_sub = doc.add_paragraph()
            p_sub.paragraph_format.space_after = Pt(4)
            _add_inline_runs(p_sub, f"*{blk.subtitle_en}*", base_size_pt=9.0, color_rgb=(34, 34, 34))

            for idx, (k, v) in enumerate(blk.meta_rows):
                pm = doc.add_paragraph()
                pm.paragraph_format.space_after = Pt(4 if idx == len(blk.meta_rows) - 1 else 1)
                _add_inline_runs(pm, f"**{k}:** {v}", base_size_pt=8.8)
                if idx == len(blk.meta_rows) - 1:
                    _add_bottom_border_p(pm, sz="10")

        elif isinstance(blk, TocBlock):
            ph = doc.add_paragraph()
            ph.paragraph_format.space_before = Pt(4)
            ph.paragraph_format.space_after = Pt(4)
            ph.paragraph_format.keep_with_next = True
            _add_inline_runs(ph, f"**{blk.title}**", base_size_pt=11.5)
            for idx, item in enumerate(blk.items):
                ptoc = doc.add_paragraph()
                ptoc.paragraph_format.space_after = Pt(6 if idx == len(blk.items) - 1 else 1)
                _add_inline_runs(ptoc, item, base_size_pt=9.5)
                if idx == len(blk.items) - 1:
                    _add_bottom_border_p(ptoc, sz="6")

        elif isinstance(blk, Heading):
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            if blk.level == 1:
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(5)
                _add_inline_runs(p, f"**{blk.text}**", base_size_pt=12.5)
                _add_bottom_border_p(p, sz="6")
            elif blk.level == 2:
                p.paragraph_format.space_before = Pt(9)
                p.paragraph_format.space_after = Pt(3)
                _add_inline_runs(p, f"**{blk.text}**", base_size_pt=10.8)
            else:
                p.paragraph_format.space_before = Pt(7)
                p.paragraph_format.space_after = Pt(2)
                _add_inline_runs(p, f"***{blk.text}***", base_size_pt=10.0)

        elif isinstance(blk, Paragraph):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.15
            _add_inline_runs(p, blk.text, base_size_pt=body_pt)

        elif isinstance(blk, ListBlock):
            for idx, item in enumerate(blk.items, start=1):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Inches(0.28)
                p.paragraph_format.first_line_indent = Inches(-0.18)
                p.paragraph_format.space_after = Pt(3)
                prefix = f"{idx}. " if blk.ordered else "• "
                _add_inline_runs(p, prefix + item, base_size_pt=body_pt)

        elif isinstance(blk, Equation):
            tbl = doc.add_table(rows=1, cols=2)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_no_borders(tbl)
            row = tbl.rows[0]
            _set_row_cant_split(row)
            c0, c1 = row.cells[0], row.cells[1]
            c0.width, c1.width = Inches(6.25), Inches(0.70)
            _set_cell_borders(c0)
            _set_cell_borders(c1)
            p0 = c0.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p0.paragraph_format.space_before = Pt(3)
            p0.paragraph_format.space_after = Pt(3)
            for idx, ln in enumerate(blk.lines):
                if idx > 0:
                    p0.add_run("\n")
                _add_inline_runs(p0, f"*{ln}*", base_size_pt=9.8)
            p1 = c1.paragraphs[0]
            p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p1.paragraph_format.space_before = Pt(3)
            p1.paragraph_format.space_after = Pt(3)
            _add_inline_runs(p1, f"({blk.number})", base_size_pt=9.5)

        elif isinstance(blk, CodeBlock):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.left_indent = Inches(0.1)
            _add_top_bottom_border_p(p, sz_top="4", sz_bot="4")
            r = p.add_run(blk.text)
            _set_run_font(r, "Consolas", size_pt=8.0)

        elif isinstance(blk, TableBlock):
            pc = doc.add_paragraph()
            pc.paragraph_format.space_before = Pt(6)
            pc.paragraph_format.space_after = Pt(3)
            pc.paragraph_format.keep_with_next = True
            _add_inline_runs(pc, blk.caption, base_size_pt=8.8)

            ncols = len(blk.headers)
            tbl = doc.add_table(rows=1 + len(blk.rows), cols=ncols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            _set_table_no_borders(tbl)

            widths = [Inches(w) for w in blk.col_widths_in] if blk.col_widths_in else None
            hdr_row = tbl.rows[0]
            _set_row_cant_split(hdr_row)
            _set_row_header(hdr_row)
            for c_idx, (h_txt, al) in enumerate(zip(blk.headers, blk.alignments)):
                cell = hdr_row.cells[c_idx]
                if widths:
                    cell.width = widths[c_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
                _set_cell_borders(cell, top="10:000000", bottom="6:000000")
                _set_cell_margins(cell, 45, 45, 45, 45)
                cp = cell.paragraphs[0]
                cp.alignment = align_map[al]
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
                _add_inline_runs(cp, h_txt, base_size_pt=blk.font_pt, base_bold=True)

            n_body = len(blk.rows)
            for r_idx, row_vals in enumerate(blk.rows):
                row = tbl.rows[r_idx + 1]
                _set_row_cant_split(row)
                is_last = r_idx == (n_body - 1)
                if r_idx in blk.section_rows:
                    merged = row.cells[0].merge(row.cells[-1])
                    _set_cell_borders(merged, top="5:000000", bottom="10:000000" if is_last else "4:666666")
                    _set_cell_margins(merged, 60, 40, 45, 45)
                    mp = merged.paragraphs[0]
                    mp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    mp.paragraph_format.space_before = Pt(0)
                    mp.paragraph_format.space_after = Pt(0)
                    mp.paragraph_format.keep_with_next = True
                    _add_inline_runs(mp, row_vals[0], base_size_pt=blk.font_pt, base_bold=True)
                else:
                    bot = "10:000000" if is_last else "3:CCCCCC"
                    for c_idx, (val, al) in enumerate(zip(row_vals, blk.alignments)):
                        cell = row.cells[c_idx]
                        if widths:
                            cell.width = widths[c_idx]
                        cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
                        _set_cell_borders(cell, bottom=bot)
                        _set_cell_margins(cell, 38, 38, 45, 45)
                        cp = cell.paragraphs[0]
                        cp.alignment = align_map[al]
                        cp.paragraph_format.space_before = Pt(0)
                        cp.paragraph_format.space_after = Pt(0)
                        _add_inline_runs(
                            cp,
                            val,
                            base_size_pt=blk.font_pt,
                            base_bold=(r_idx in blk.bold_rows),
                        )

            if blk.note:
                pn = doc.add_paragraph()
                pn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pn.paragraph_format.space_before = Pt(2)
                pn.paragraph_format.space_after = Pt(6)
                _add_inline_runs(pn, blk.note, base_size_pt=8.0, color_rgb=(51, 51, 51))
            else:
                sp = doc.add_paragraph()
                sp.paragraph_format.space_before = Pt(0)
                sp.paragraph_format.space_after = Pt(4)

        elif isinstance(blk, FigureBlock):
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(str(blk.path), width=Inches(blk.docx_width_in))

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_cap.paragraph_format.space_after = Pt(7)
            _add_inline_runs(p_cap, blk.caption, base_size_pt=8.4, color_rgb=(34, 34, 34))

        elif isinstance(blk, PageBreak):
            doc.add_page_break()

    doc.save(out_docx)


# ---------------------------------------------------------------------------
# Punto de entrada CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Genera los informes académicos del Primer Avance (PDF y DOCX).")
    parser.add_argument(
        "--variant",
        choices=("all", "detailed", "summary"),
        default="all",
        help="Variante de informe a generar.",
    )
    args = parser.parse_args()

    data = _load_data()

    if args.variant in ("all", "detailed"):
        det_blocks = build_detailed_blocks(data)
        render_html_to_pdf(det_blocks, DET_PDF, is_detailed=True)
        render_docx(det_blocks, DET_DOCX, is_detailed=True)
        print(f"Detallado PDF : {DET_PDF} ({DET_PDF.stat().st_size} bytes)")
        print(f"Detallado DOCX: {DET_DOCX} ({DET_DOCX.stat().st_size} bytes)")

    if args.variant in ("all", "summary"):
        sum_blocks = build_summary_blocks(data)
        render_html_to_pdf(sum_blocks, SUM_PDF, is_detailed=False)
        render_docx(sum_blocks, SUM_DOCX, is_detailed=False)
        print(f"Resumido PDF  : {SUM_PDF} ({SUM_PDF.stat().st_size} bytes)")
        print(f"Resumido DOCX : {SUM_DOCX} ({SUM_DOCX.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
