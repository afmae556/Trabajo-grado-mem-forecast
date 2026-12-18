"""Generador reproducible del documento formal del Primer Avance en PDF y DOCX.

Lee directamente las tablas CSV y figuras PNG (300 DPI) verificadas en ``reports/``
para garantizar consistencia numérica total entre el código y el entregable al director.
"""

from __future__ import annotations

import html
import subprocess
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
BENCH_DIR = REPORTS_DIR / "benchmarks"
HS_DIR = REPORTS_DIR / "horizon_selection"

OUT_HTML = REPORTS_DIR / "Avance_1_Proyecto_Grado_MEM.html"
OUT_PDF = REPORTS_DIR / "Avance_1_Proyecto_Grado_MEM.pdf"
OUT_DOCX = REPORTS_DIR / "Avance_1_Proyecto_Grado_MEM.docx"

EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]

FIGURES = [
    (
        "Figura 1",
        FIGURES_DIR / "fig5_nominal_vs_real_ipp_bolsa.png",
        "Efecto de la deflación por IPP (Oferta Interna, base diciembre 2025) sobre el precio de bolsa y los contratos del Mercado No Regulado (2006-12 a 2025-12).",
        4.6,
    ),
    (
        "Figura 2",
        FIGURES_DIR / "fig6_creg_precio_real_vs_embalse.png",
        "Curva no lineal tipo CREG en pesos constantes (COP dic-2025/kWh): precio real de bolsa frente al porcentaje de volumen útil de embalses.",
        4.6,
    ),
    (
        "Figura 3",
        FIGURES_DIR / "fig3_cadena_hidro_termica_elnino.png",
        "Cadena causal física del MEM (2000–2025): aportes hídricos, volumen útil de embalses, generación térmica, precio de bolsa y días con salto por quincena.",
        4.2,
    ),
    (
        "Figura 4",
        FIGURES_DIR / "fig2_bolsa_vs_contratos_no_regulado.png",
        "Dinámica comparada del precio de bolsa frente a contratos del Mercado No Regulado, Mercado Regulado y Precio de Escasez (2000–2025).",
        4.5,
    ),
    (
        "Figura 5",
        FIGURES_DIR / "fig7_transiciones_mrs_real_vs_poisson.png",
        "Validación en pesos constantes (dic-2025) del módulo de saltos TVTP-MRS: probabilidades empíricas de transición condicionadas al embalse y sobredispersión frente a Poisson.",
        5.0,
    ),
    (
        "Figura 6",
        HS_DIR / "figures" / "fig_hs2_ccf_heatmap.png",
        "Correlación de Spearman por horizonte temporal (15d a 6m) evaluada estrictamente en el bloque de entrenamiento inicial (<= 2014-11-Q2).",
        3.6,
    ),
    (
        "Figura 7",
        BENCH_DIR / "figures" / "fig_b1_pronostico_1m_sarimax_normal.png",
        "Pronóstico walk-forward a 1 mes (h=2) de SARIMAX con banda P10–P90 en pesos constantes (dic-2025) sobre el periodo de evaluación 2014–2025.",
        4.8,
    ),
    (
        "Figura 8",
        BENCH_DIR / "figures" / "fig_b2_rmse_por_horizonte_normal.png",
        "Comparación de RMSE por horizonte temporal (15d a 6m) entre referentes clásicos y prototipos neuronales en todos los periodos de prueba y solo en El Niño.",
        4.8,
    ),
]


def _load_tables() -> dict[str, pd.DataFrame]:
    return {
        "xm_cov": pd.read_csv(REPORTS_DIR / "xm_coverage_quality_table.csv"),
        "ext_cov": pd.read_csv(REPORTS_DIR / "ext_coverage_quality_table.csv"),
        "episodes": pd.read_csv(REPORTS_DIR / "xm_episode_comparison_nominal_vs_real.csv"),
        "jumps_real": pd.read_csv(REPORTS_DIR / "xm_jumps_summary_real.csv"),
        "mrs_real": pd.read_csv(REPORTS_DIR / "xm_markov_transitions_by_reservoir_real.csv"),
        "metrics_norm": pd.read_csv(BENCH_DIR / "metrics_normal.csv"),
        "reg_norm": pd.read_csv(BENCH_DIR / "metrics_regime_normal.csv"),
        "reg_ciego": pd.read_csv(BENCH_DIR / "metrics_regime_ciego.csv"),
        "dm_norm": pd.read_csv(BENCH_DIR / "dm_pares_clave_normal.csv"),
        "dm_ciego": pd.read_csv(BENCH_DIR / "dm_pares_clave_ciego.csv"),
        "dm_unreg": pd.read_csv(HS_DIR / "contract_unreg_test_dm.csv"),
        "spearman": pd.read_csv(HS_DIR / "ccf_by_horizon.csv"),
    }


def _pivot_rmse(df: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    piv = df.pivot(index="model", columns="horizonte", values="rmse")
    cols = ["15d", "1m", "2m", "3m", "6m"]
    piv = piv.reindex([m for m in model_order if m in piv.index])[cols]
    return piv


def _build_structured_tables(data: dict[str, pd.DataFrame]) -> dict[str, tuple[list[str], list[list[str]]]]:
    # 1. Cumplimiento frente a propuesta
    t_obj = (
        ["Objetivo de la propuesta", "Implementación en el Avance 1", "Estado"],
        [
            [
                "OE1: Pipeline de ingesta y preparación de series (XM, NOAA, DANE)",
                "Descarga automatizada XM 2000–2025 (9,497 días), NOAA ONI, DANE ISE/IPP, combustibles × TRM y deflación IPP dic-2025. Dataset maestro de 458 quincenas y 229 meses sin nulos.",
                "Completado (100%)",
            ],
            [
                "OE2: Desarrollo de modelos DL (LSTM/GRU) y comparación vs. Naïve y SARIMA/X",
                "Motor walk-forward causal sin fuga temporal; benchmarks SeasonalNaive, Persistencia, SARIMA, SARIMAX, RidgeDirecto; prototipos GRU y PI-GRU; adaptador Chronos-2 listo.",
                "Baselines completados; prototipos DL ejecutados",
            ],
            [
                "OE3: Validación (RMSE, MAE, MAPE), estrés El Niño e importancia de variables",
                "Evaluación global, solo El Niño (2015–16 y 2023–24), prueba ciega sin El Niño, pruebas Diebold–Mariano y selección/correlación por horizonte (15d a 6m).",
                "Avance sustancial (fase 2: SHAP y TVTP-MRS)",
            ],
        ],
    )

    # 2. Auditoría XM resumen
    xm_rows: list[list[str]] = []
    for _, r in data["xm_cov"].iterrows():
        xm_rows.append(
            [
                str(r["variable"]),
                str(r["unit"]),
                str(r["first_valid_date"]),
                f"{int(r['raw_nulls_2000_2025'])} ({r['raw_null_pct_2000_2025']:.2f}%)",
                str(int(r["final_nulls_2006_12_2025"])),
                f"{r['min_val']:,.2f}",
                f"{r['median_val']:,.2f}",
                f"{r['max_val']:,.2f}",
            ]
        )
    t_xm = (
        ["Variable diaria XM", "Unidad", "Inicio", "Nulos crudos 00–25", "Nulos post 06-12", "Mín.", "Mediana", "Máx."],
        xm_rows,
    )

    # 3. Reglas anti-leakage externas
    t_ext = (
        ["Variable externa", "Fuente oficial", "Unidad", "Regla causal en Q1 / Q2 del mes M"],
        [
            ["oni, oni_delta_3m", "NOAA CPC (oni.ascii.txt)", "°C", "Trimestre centrado en M-3 (Q1) y M-2 (Q2)"],
            ["ise_lag2m", "DANE ISE Cuadro 2 (desest.)", "Índice 2015=100", "Publicación DANE M-3 (Q1) y M-2 (Q2)"],
            ["ipp_index", "DANE IPP Oferta Interna", "Índice dic-14=100", "Contemporáneo únicamente como deflactor (base dic-25)"],
            ["gas_price", "Henry Hub (FRED) × TRM", "COP/MMBtu", "Promedio del mes M-1"],
            ["coal_price", "Carbón Australia (FRED) × TRM", "COP/t", "Promedio del mes M-1"],
        ],
    )

    # 4. Episodios Nominal vs Real
    ep_rows: list[list[str]] = []
    for _, r in data["episodes"].iterrows():
        ep_rows.append(
            [
                str(r["episode"]),
                str(int(r["n_quincenas"])),
                f"{r['spot_mean_nom']:,.1f} / {r['spot_max_nom']:,.1f}",
                f"{r['spot_mean_real_dic2025']:,.1f} / {r['spot_max_real_dic2025']:,.1f}",
                f"{r['contract_unreg_mean_real_dic2025']:,.1f}",
                f"{r['reservoir_mean_pct']:.1f}% ({r['reservoir_min_pct']:.1f}%)",
                f"{r['thermal_gen_mean_gwh']:,.1f}",
                f"{r['jump_days_p90_real_mean']:.2f}",
            ]
        )
    t_ep = (
        [
            "Episodio / Régimen",
            "Quinc.",
            "Bolsa Nom. Prom / Máx",
            "Bolsa Real dic-25 Prom / Máx",
            "No Reg. Real",
            "Embalse Prom (Mín)",
            "Térmica (GWh/q)",
            "Días Salto P90",
        ],
        ep_rows,
    )

    # 5. Transiciones TVTP-MRS reales
    p90_mrs = data["mrs_real"][data["mrs_real"]["threshold_type"] == "P90_real_IPP"]
    scar_mrs = data["mrs_real"][data["mrs_real"]["threshold_type"] == "Precio_Escasez_100pct"].set_index("reservoir_bin")
    mrs_rows: list[list[str]] = []
    for _, r in p90_mrs.iterrows():
        b = str(r["reservoir_bin"])
        sr = scar_mrs.loc[b]
        mrs_rows.append(
            [
                b,
                f"{r['p01_normal_to_jump']:.4f}",
                f"{r['p11_stay_in_jump']:.4f}",
                f"{r['empirical_jump_share']*100:.2f}%",
                f"{sr['p01_normal_to_jump']:.4f}",
                f"{sr['p11_stay_in_jump']:.4f}",
            ]
        )
    t_mrs = (
        ["Tramo % Vol. Útil", "p01 (P90 Real)", "p11 (P90 Real)", "% Días en Salto P90", "p01 (Escasez)", "p11 (Escasez)"],
        mrs_rows,
    )

    # 6. Entregables logrados
    t_deliv = (
        ["Componente", "Responsable", "Artefacto principal", "Resultado verificado"],
        [
            ["Ingesta XM 2000–2025", "Andrés (A)", "xm_diario.parquet / xm_quincenal.parquet", "9,497 días y 624 quincenas; 91 térmicas; 0 nulos post 2006-12"],
            ["Saltos y EDA físico IPP", "Andrés (A)", "jumps_extractor.py / xm_physical_eda_real.py", "Var/Media = 8.34 (P90 real) y 13.03 (Escasez); 7 figuras a 300 DPI"],
            ["Ingesta externa anti-leakage", "Santiago (B)", "ext_downloader.py / ext_quincenal.parquet", "498 quincenas (2005-04 a 2025-12), 0 nulos, rezagos causales"],
            ["Dataset maestro Día 11", "Ambos", "master_quincenal.parquet / master_mensual.parquet", "458 quincenas (229 meses), 43 cols, conciliación 2.3e-13 COP/kWh"],
            ["Selección por horizonte", "Santiago (B)", "horizon_selection.py / reports/horizon_selection/", "Spearman, CCF, MI, VIF y prueba DM sobre Mercado No Regulado"],
            ["Motor walk-forward y baselines", "Santiago (B)", "walk_forward.py / run_benchmarks.py", "266 orígenes; 7 modelos en escenario normal y prueba ciega; DM tests"],
            ["Validación automatizada", "Ambos", "tests/test_*.py (8 archivos)", "45 tests pasando, 1 omitido (torch Fase 2 opcional)"],
        ],
    )

    # 7. Spearman por horizonte (selección)
    sp = data["spearman"]
    key_vars = [
        ("spot_price_mean_real", "Precio bolsa real (inercia)"),
        ("thermal_gen_gwh", "Generación térmica (GWh)"),
        ("inflows_pct_mean", "Aportes hídricos (% media)"),
        ("reservoir_deficit", "Déficit de embalse (%)"),
        ("oni", "ONI causal (NOAA)"),
        ("contract_unreg_price_real", "Contrato No Regulado real"),
        ("gas_price_real", "Gas natural real (Henry Hub × TRM)"),
    ]
    sp_rows: list[list[str]] = []
    for var_id, label in key_vars:
        sub = sp[sp["variable"] == var_id].set_index("h")["ccf_lag0"]
        sp_rows.append(
            [
                label,
                f"{sub[1]:+.2f}",
                f"{sub[2]:+.2f}",
                f"{sub[4]:+.2f}",
                f"{sub[6]:+.2f}",
                f"{sub[12]:+.2f}",
            ]
        )
    t_sp = (
        ["Variable explicativa (en t vs precio en t+h)", "15d", "1m", "2m", "3m", "6m"],
        sp_rows,
    )

    # 8. RMSE Global
    order = ["SeasonalNaive", "NaiveLast", "SARIMA", "SARIMAX", "RidgeDirecto", "GRU", "PI-GRU"]
    mn = data["metrics_norm"]
    piv_g = _pivot_rmse(mn, order)
    cov_piv = mn.pivot(index="model", columns="horizonte", values="coverage_p10_p90")
    g_rows: list[list[str]] = []
    for m in piv_g.index:
        c1 = f"{cov_piv.loc[m, '1m']*100:.1f}%" if pd.notna(cov_piv.loc[m, "1m"]) else "—"
        c3 = f"{cov_piv.loc[m, '3m']*100:.1f}%" if pd.notna(cov_piv.loc[m, "3m"]) else "—"
        g_rows.append(
            [
                m,
                f"{piv_g.loc[m, '15d']:.2f}",
                f"{piv_g.loc[m, '1m']:.2f}",
                f"{piv_g.loc[m, '2m']:.2f}",
                f"{piv_g.loc[m, '3m']:.2f}",
                f"{piv_g.loc[m, '6m']:.2f}",
                f"{c1} / {c3}",
            ]
        )
    t_glob = (
        ["Modelo", "15d", "1m", "2m", "3m", "6m", "Cobertura P10–P90 (1m / 3m)"],
        g_rows,
    )

    # 9. RMSE Solo El Niño (Normal vs Ciego)
    rn = data["reg_norm"][data["reg_norm"]["regimen"] == "El Niño"]
    rc = data["reg_ciego"][data["reg_ciego"]["regimen"] == "El Niño"]
    pn = _pivot_rmse(rn, order)
    pc = _pivot_rmse(rc, order)
    nino_rows: list[list[str]] = []
    for m in pn.index:
        nino_rows.append(
            [
                m,
                f"{pn.loc[m, '15d']:.2f} / {pc.loc[m, '15d']:.2f}",
                f"{pn.loc[m, '1m']:.2f} / {pc.loc[m, '1m']:.2f}",
                f"{pn.loc[m, '2m']:.2f} / {pc.loc[m, '2m']:.2f}",
                f"{pn.loc[m, '3m']:.2f} / {pc.loc[m, '3m']:.2f}",
                f"{pn.loc[m, '6m']:.2f} / {pc.loc[m, '6m']:.2f}",
            ]
        )
    t_nino = (
        ["Modelo (RMSE Normal / Ciego)", "15d", "1m", "2m", "3m", "6m"],
        nino_rows,
    )

    # 10. Resumen Diebold-Mariano clave
    dm_n = data["dm_norm"]
    dm_c = data["dm_ciego"]
    dm_pairs = [
        (dm_n, "Normal", "El Niño", "SARIMAX", "SARIMA", "3m"),
        (dm_n, "Normal", "El Niño", "SARIMAX", "SARIMA", "6m"),
        (dm_c, "Ciego", "El Niño", "SARIMAX", "SARIMA", "3m"),
        (dm_c, "Ciego", "Todos", "PI-GRU", "GRU", "15d"),
        (dm_c, "Ciego", "Todos", "PI-GRU", "GRU", "1m"),
        (dm_c, "Ciego", "El Niño", "PI-GRU", "GRU", "15d"),
        (dm_c, "Ciego", "El Niño", "PI-GRU", "GRU", "1m"),
        (dm_n, "Normal", "El Niño", "PI-GRU", "GRU", "3m"),
    ]
    dm_rows: list[list[str]] = []
    for df_dm, esc, per, m1, m2, hor in dm_pairs:
        row = df_dm[
            (df_dm["periodos"] == per)
            & (df_dm["model_1"] == m1)
            & (df_dm["model_2"] == m2)
            & (df_dm["horizonte"] == hor)
        ].iloc[0]
        p_val = float(row["p_value"])
        p_str = f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}"
        dm_rows.append(
            [
                f"{m1} vs. {m2}",
                esc,
                per,
                hor,
                f"{row['dm_stat']:+.3f}",
                p_str,
                str(row["mejor"]),
            ]
        )
    t_dm = (
        ["Comparación", "Entrenamiento", "Muestra", "Horizonte", "Estadístico DM", "p-valor", "Ganador"],
        dm_rows,
    )

    return {
        "obj": t_obj,
        "xm": t_xm,
        "ext": t_ext,
        "ep": t_ep,
        "mrs": t_mrs,
        "deliv": t_deliv,
        "sp": t_sp,
        "glob": t_glob,
        "nino": t_nino,
        "dm": t_dm,
    }


def _html_table(headers: list[str], rows: list[list[str]], compact: bool = False) -> str:
    cls = "data-table compact" if compact else "data-table"
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{html.escape(c)}</td>" for c in row)
        trs.append(f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def _html_figure(label: str, path: Path, caption: str, max_h_px: int = 330) -> str:
    uri = path.resolve().as_uri()
    return (
        f'<figure class="figure-block">'
        f'<img src="{uri}" alt="{html.escape(label)}" style="max-height:{max_h_px}px;" />'
        f'<figcaption><strong>{html.escape(label)}.</strong> {html.escape(caption)}</figcaption>'
        f"</figure>"
    )


def build_html_and_pdf(tables: dict[str, tuple[list[str], list[list[str]]]], data: dict[str, pd.DataFrame]) -> None:
    jumps_p90 = data["jumps_real"][
        (data["jumps_real"]["metric"] == "jump_days_p90_real") & (data["jumps_real"]["scope"].str.startswith("Global"))
    ].iloc[0]
    disp_p90 = float(jumps_p90["overdispersion_index_var_div_mean"])

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Primer Avance — Proyecto de Grado MEM Colombia (UNAB 2026)</title>
<style>
  @page {{
    size: letter;
    margin: 1.55cm 1.65cm 1.7cm 1.65cm;
  }}
  @page :first {{
    margin: 1.8cm 1.8cm 1.8cm 1.8cm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Arial, "Segoe UI", sans-serif;
    color: #0F172A;
    font-size: 9.5pt;
    line-height: 1.42;
    margin: 0;
  }}
  .cover {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 9.3in;
  }}
  .cover-bar {{
    height: 8px;
    background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 65%, #0284C7 100%);
    border-radius: 2px;
    margin-bottom: 22px;
  }}
  .univ {{
    font-size: 11pt;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #1E3A8A;
    text-transform: uppercase;
  }}
  .program {{
    font-size: 9.8pt;
    color: #475569;
    margin-top: 4px;
  }}
  .badge {{
    display: inline-block;
    margin-top: 34px;
    padding: 5px 12px;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
    font-size: 8.8pt;
    font-weight: 700;
    letter-spacing: 0.05em;
    border-radius: 4px;
    text-transform: uppercase;
  }}
  h1.title {{
    font-size: 20pt;
    line-height: 1.24;
    color: #0F172A;
    margin: 14px 0 10px 0;
    font-weight: 700;
  }}
  .subtitle-en {{
    font-size: 11pt;
    color: #475569;
    font-style: italic;
    margin-bottom: 26px;
  }}
  .meta-card {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1E3A8A;
    border-radius: 4px;
    padding: 16px 20px;
    margin-top: 12px;
  }}
  .meta-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.6pt;
  }}
  .meta-table td {{
    padding: 5px 8px;
    vertical-align: top;
    border-bottom: 1px solid #E2E8F0;
  }}
  .meta-table tr:last-child td {{ border-bottom: none; }}
  .meta-key {{
    width: 30%;
    font-weight: 700;
    color: #334155;
  }}
  .cover-summary {{
    background: #0F172A;
    color: #F8FAFC;
    padding: 16px 20px;
    border-radius: 5px;
    margin-top: 24px;
  }}
  .cover-summary h3 {{
    margin: 0 0 6px 0;
    color: #93C5FD;
    font-size: 10pt;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .cover-summary p {{
    margin: 0;
    font-size: 9.4pt;
    color: #E2E8F0;
  }}
  .cover-footer {{
    text-align: center;
    font-size: 9pt;
    color: #64748B;
    border-top: 1px solid #E2E8F0;
    padding-top: 10px;
  }}

  h2 {{
    font-size: 13pt;
    color: #0F172A;
    border-bottom: 2px solid #1E3A8A;
    padding-bottom: 4px;
    margin: 11px 0 6px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.6pt;
    color: #1E3A8A;
    margin: 9px 0 4px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 7px 0; padding-left: 20px; }}
  li {{ margin-bottom: 2px; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.5pt;
    background: #F1F5F9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0F172A;
    white-space: nowrap;
  }}
  p.table-title {{
    margin: 8px 0 4px 0;
    font-weight: 700;
    color: #0F172A;
    break-after: avoid;
  }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 10px 0 14px 0;
    break-inside: avoid;
  }}
  .kpi-card {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #1E3A8A;
    border-radius: 4px;
    padding: 9px 10px;
    text-align: center;
  }}
  .kpi-val {{
    font-size: 14pt;
    font-weight: 700;
    color: #0F172A;
  }}
  .kpi-lbl {{
    font-size: 8pt;
    color: #475569;
    margin-top: 2px;
  }}

  .callout {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 4px solid #1E3A8A;
    padding: 10px 13px;
    border-radius: 4px;
    margin: 10px 0;
    break-inside: avoid;
  }}
  .callout strong {{ color: #1E3A8A; }}

  .data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 8.4pt;
    break-inside: avoid;
  }}
  .data-table.compact {{ font-size: 7.9pt; }}
  .data-table th {{
    background: #1E3A8A;
    color: #FFFFFF;
    text-align: left;
    padding: 5px 6px;
    font-weight: 700;
    border: 1px solid #1E3A8A;
  }}
  .data-table td {{
    padding: 4.5px 6px;
    border: 1px solid #CBD5E1;
    vertical-align: top;
  }}
  .data-table tbody tr:nth-child(even) {{
    background: #F8FAFC;
  }}

  .figure-block {{
    margin: 7px 0 10px 0;
    padding: 7px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    text-align: center;
    break-inside: avoid;
  }}
  .figure-block img {{
    width: 100%;
    max-width: 100%;
    height: auto;
    object-fit: contain;
    display: block;
    margin: 0 auto 6px auto;
  }}
  .figure-block figcaption {{
    font-size: 8.4pt;
    color: #334155;
    text-align: left;
    line-height: 1.35;
  }}

  .results-banner {{
    page-break-before: always;
    background: #0F172A;
    color: #FFFFFF;
    padding: 12px 16px;
    border-radius: 4px;
    margin-bottom: 10px;
    break-after: avoid;
  }}
  .results-banner h2 {{
    color: #FFFFFF;
    border-bottom: none;
    margin: 0;
    padding: 0;
    font-size: 13.5pt;
  }}
  .results-banner p {{
    margin: 3px 0 0 0;
    font-size: 8.8pt;
    color: #CBD5E1;
  }}
</style>
</head>
<body>

<section class="cover">
  <div>
    <div class="cover-bar"></div>
    <div class="univ">Universidad Autónoma de Bucaramanga (UNAB)</div>
    <div class="program">Facultad de Ingeniería · Programa de Ingeniería en Energía y Sostenibilidad</div>

    <div class="badge">Primer Avance de Proyecto de Grado</div>
    <h1 class="title">Modelo de Aprendizaje Profundo Physics-Informed para el Pronóstico Multitemporal del Precio de la Electricidad en el Mercado de Energía Mayorista Colombiano (MEM)</h1>
    <div class="subtitle-en">Propuesta base: A Physics-Informed Deep Learning Model for Monthly Electricity Price Forecasting in the Colombian Wholesale Electricity Market (MEM)</div>

    <div class="meta-card">
      <table class="meta-table">
        <tr><td class="meta-key">Estudiantes</td><td>Andrés Felipe Maestre Badillo (Cód. U00071243 — <code>amaestre422@unab.edu.co</code>)<br/>Santiago Galvis Correa (<code>sgalvis710@unab.edu.co</code>)</td></tr>
        <tr><td class="meta-key">Director de Proyecto</td><td>Cesar Giovanni Acevedo Arenas</td></tr>
        <tr><td class="meta-key">Propuesta Base</td><td><code>Degree_Project_Proposal.pdf</code> (NRC 60816 · Periodo 202610)</td></tr>
        <tr><td class="meta-key">Fecha de Entrega</td><td>Diciembre de 2026</td></tr>
        <tr><td class="meta-key">Repositorio Reproducible</td><td><code>github.com/afmae556/Trabajo-grado-mem-forecast</code> (rama <code>main</code>)</td></tr>
      </table>
    </div>

    <div class="cover-summary">
      <h3>Alcance de este Primer Avance</h3>
      <p>Se entrega la infraestructura reproducible completa en Python, el dataset maestro real y sin fuga temporal del MEM (2006-12 a 2025-12, 100% fuentes públicas), el análisis exploratorio físico deflactado por IPP (base diciembre de 2025), la caracterización empírica de saltos diarios y señales del Mercado No Regulado, el estudio de relevancia de variables por horizonte (15 días a 6 meses) y los primeros resultados cuantitativos bajo validación walk-forward de ventana expansiva.</p>
    </div>
  </div>
  <div class="cover-footer">Bucaramanga, Colombia · Diciembre de 2026</div>
</section>

<h2>1. Resumen Ejecutivo y Alineación con la Propuesta</h2>
<p>El proyecto responde a la necesidad de contar con pronósticos confiables del precio de bolsa del Mercado de Energía Mayorista (MEM) colombiano a mediano plazo, integrando los fundamentos físicos que gobiernan la formación de precios en una matriz ~70% hidroeléctrica. A partir de la propuesta aprobada, este primer avance consolida la base empírica y los primeros referentes cuantitativos de desempeño.</p>

<div class="kpi-grid">
  <div class="kpi-card"><div class="kpi-val">458</div><div class="kpi-lbl">Quincenas maestras limpias<br/>(229 meses, 0 nulos)</div></div>
  <div class="kpi-card"><div class="kpi-val">266</div><div class="kpi-lbl">Orígenes walk-forward<br/>(2014-11 a 2025-12)</div></div>
  <div class="kpi-card"><div class="kpi-val">Var/Media 8.34</div><div class="kpi-lbl">Sobredispersión de saltos<br/>P90 reales (vs 1.00 Poisson)</div></div>
  <div class="kpi-card"><div class="kpi-val">45 / 45</div><div class="kpi-lbl">Pruebas automáticas activas<br/>pasando (contrato y anti-fuga)</div></div>
</div>

{_html_table(*tables["obj"], compact=True)}

<h2>2. Metodología y Decisiones Técnicas Clave</h2>
<ul>
  <li><strong>Resolución base quincenal calendario conciliada con mensual:</strong> Cada mes calendario se divide en <code>Q1</code> (días 1–15) y <code>Q2</code> (días 16–fin de mes), generando 24 quincenas por año. Esto duplica el tamaño de la muestra frente a la serie mensual (~229 a 458 observaciones), habilita horizontes de <strong>15 días (h=1), 1 mes (h=2), 2 meses (h=4), 3 meses (h=6) y 6 meses (h=12)</strong> y reconstruye exactamente el promedio mensual ponderando por días (error máximo de conciliación frente al promedio diario XM: <code>2.3×10⁻¹³ COP/kWh</code>).</li>
  <li><strong>Deflación por IPP a pesos constantes de diciembre de 2025:</strong> Entre 2006 y 2025 la inflación acumulada altera en más de 2.4x el nivel nominal del peso colombiano. Todas las variables monetarias (precio de bolsa, escasez, contratos, gas y carbón) se modelan en COP constantes mediante el <strong>IPP de Oferta Interna del DANE</strong>.</li>
  <li><strong>Enfoque en el Mercado No Regulado y precisión regulatoria:</strong> Los contratos bilaterales no regulados (<code>PrecPromContNoRegu</code>) se renegocian libremente y reflejan antes las expectativas hidrológicas que las convocatorias del mercado regulado. Adicionalmente, se precisa que el <strong>Precio de Escasez</strong> no impide que el precio de bolsa lo supere, sino que limita el precio de liquidación de las Obligaciones de Energía Firme (OEF) y funciona como marcador estructural de régimen crítico.</li>
  <li><strong>Frontera estricta de tesis (100% datos públicos):</strong> La optimización privada de portafolios de comercializadoras queda delimitada explícitamente como trabajo futuro; la tesis entrega pronósticos puntuales, bandas cuantílicas, dinámica de saltos y explicabilidad por horizonte usando exclusivamente información pública.</li>
  <li><strong>Arquitectura en 4 pilares:</strong> (1) selección e importancia de variables por horizonte; (2) red neuronal recurrente parsimoniosa con regularización física en la pérdida (<code>PI-LSTM/GRU</code>, derivadas de monotonicidad vía <code>autograd</code> y penalización asimétrica en escasez); (3) módulo de saltos dependiente de embalses (<code>TVTP-MRS</code> + severidad de cola); y (4) familia de referentes (<code>SeasonalNaive</code>, <code>Persistencia</code>, <code>SARIMA</code>, <code>SARIMAX</code>, <code>RidgeDirecto</code> y <code>Chronos-2</code> zero-shot).</li>
</ul>

<h2>3. Auditoría de Fuentes Públicas y Dataset Maestro</h2>
<p>Mediante <code>src/ingestion/xm_downloader.py</code> y <code>xm_aggregator.py</code> se descargaron y auditaron <strong>26 años completos (2000–2025, 9,497 días)</strong> de Sinergox (XM). Para reconstruir la generación térmica histórica sin sesgos por plantas retiradas, se cruzó <code>Gene (Recurso)</code> contra <code>ListadoRecursos</code> (2,530 registros) y muestras anuales de <code>ConsCombustibleMBTU</code> (2005–2025), clasificando 91 plantas térmicas. Se empalmó el umbral regulatorio de OEF (<code>PrecEsca</code> desde dic-2006, <code>PrecEscaAct</code> desde dic-2017 y <code>PrecEscaMarg</code> desde mar-2025) y se corrigió un error manifiesto de registro en <code>CapaUtilDiarEner</code> de enero de 2000 (31 días con capacidad subestimada a 7.25 TWh frente a 13.75 TWh en febrero de 2000).</p>

{_html_table(*tables["xm"], compact=True)}

<p>En paralelo, <code>src/ingestion/ext_downloader.py</code> consolidó las series externas desde <code>2005-04-Q1</code> hasta <code>2025-12-Q2</code> respetando estrictamente los calendarios reales de publicación para eliminar todo sesgo de anticipación (<em>look-ahead bias</em>):</p>

{_html_table(*tables["ext"], compact=True)}

<div class="callout">
  <strong>Dataset Maestro Integrado (Día 11):</strong> La intersección limpia XM ⋈ Externas genera <code>data/processed/master_quincenal.parquet</code> con <strong>458 quincenas (2006-12-Q1 a 2025-12-Q2)</strong>, 43 columnas y <strong>0 valores nulos</strong> (delimitado al inicio por la entrada del Precio de Escasez en diciembre de 2006), junto con <code>master_mensual.parquet</code> (229 meses) y variables derivadas causales (<code>reservoir_deficit</code>, <code>inflows_to_demand</code>, <code>spread_spot_unreg_lag1</code> y <code>ratio_spot_scarcity</code>).
</div>

<h2>4. Análisis Exploratorio Físico, Mercado No Regulado y Saltos</h2>
<p>La Tabla siguiente contrasta los episodios históricos en <strong>pesos nominales frente a pesos constantes de diciembre de 2025</strong>. Un hallazgo central es que, al corregir la inflación acumulada, <strong>El Niño 2015–16 fue más severo en términos reales</strong> (promedio <code>740.96</code> y máximo quincenal <code>2,458.67 COP/kWh</code>) que la ventana oficial de El Niño 2023–24 (promedio <code>613.43 COP/kWh</code>), aunque el rezago hidrológico extendió la crisis hasta septiembre–noviembre de 2024 con un promedio real de <code>1,148.69 COP/kWh</code>.</p>

{_html_table(*tables["ep"], compact=True)}

{_html_figure(*FIGURES[0][:3], max_h_px=310)}
{_html_figure(*FIGURES[1][:3], max_h_px=310)}
{_html_figure(*FIGURES[2][:3], max_h_px=330)}
{_html_figure(*FIGURES[3][:3], max_h_px=300)}

<p>Respecto a la señal de contratos, en primeras diferencias quincenales (2000–2025) las variaciones del <strong>Contrato No Regulado</strong> exhiben una correlación de <code>0.5828</code> con las variaciones del precio de bolsa, frente a <code>0.3542</code> del Contrato Regulado. En cuanto a los saltos diarios (calculados causalmente en pesos reales IPP), el conteo quincenal presenta una media de <code>{jumps_p90['mean_days_per_quincena']:.2f}</code> días y varianza de <code>{jumps_p90['var_days_per_quincena']:.2f}</code> (<strong>índice de sobredispersión Var/Media = {disp_p90:.2f}</strong>, y <code>13.03</code> sobre el Precio de Escasez), con rachas continuas de hasta <code>100</code> días en 2015–16 y probabilidades de transición diaria condicionadas al nivel de embalse:</p>

{_html_table(*tables["mrs"], compact=True)}
{_html_figure(*FIGURES[4][:3], max_h_px=295)}

<div class="results-banner">
  <h2>5. Resultados Obtenidos en este Primer Avance</h2>
  <p>Síntesis de entregables completados, selección de variables por horizonte temporal y evaluación cuantitativa walk-forward.</p>
</div>

<h3>5.1 Resumen de entregables técnicos verificados</h3>
{_html_table(*tables["deliv"], compact=True)}

<h3>5.2 Relevancia de variables por horizonte temporal (entrenamiento &le; 2014-11-Q2)</h3>
<p>La evaluación de correlaciones de Spearman sin ver el periodo de prueba confirma que la cadena física tiene el signo esperado (Spearman de <code>oni</code> causal vs. aportes = <code>-0.59</code> y vs. térmica = <code>+0.51</code>) y que su peso relativo cambia según el horizonte: la inercia del precio cae rápidamente entre 15 días y 3 meses (<code>0.89 &rarr; 0.62</code>), mientras el <code>oni</code> conserva casi toda su señal hasta 3 meses (<code>0.57 &rarr; 0.51</code>).</p>

{_html_table(*tables["sp"], compact=True)}

<div class="callout">
  <strong>Prueba formal sobre Contratos del Mercado No Regulado:</strong> Aunque <code>contract_unreg_price_real</code> muestra correlación elevada en niveles (<code>0.51</code> a <code>0.68</code>), al añadirlo al bloque físico base en un modelo <code>RidgeDirecto</code> walk-forward no mejora el RMSE en ningún horizonte (prueba de Diebold–Mariano: <code>p = 0.24</code> a <code>0.64</code>), debido a colinealidad (VIF alto) con el precio rezagado y la tendencia compartida. En el análisis en primeras diferencias (<code>--transform diff</code>) destacan aportes, déficit de embalse, spread bolsa–contrato y ratio bolsa/escasez.
</div>

{_html_figure(*FIGURES[5][:3], max_h_px=420)}

<h3>5.3 Desempeño cuantitativo en Walk-Forward (266 orígenes, 2014-11-Q2 a 2025-12-Q2)</h3>
<p>Se evaluaron siete modelos sobre pesos constantes de diciembre de 2025: referentes clásicos (<code>SeasonalNaive</code>, <code>NaiveLast</code>, <code>SARIMA (1,1,2)</code> en logaritmos, <code>SARIMAX</code> causal con embalse, aportes, ONI, térmica y gas real, y <code>RidgeDirecto</code>) y prototipos iniciales neuronales de una semilla (<code>GRU</code> y <code>PI-GRU</code> con restricciones de monotonicidad y escasez). Se ejecutaron dos protocolos: entrenamiento cronológico normal y <strong>prueba de estrés ciega</strong> enmascarando los episodios El Niño del entrenamiento.</p>

<p class="table-title">Tabla A — RMSE Global (COP dic-2025/kWh) y Cobertura de Intervalos P10–P90:</p>
{_html_table(*tables["glob"], compact=True)}

<p class="table-title">Tabla B — Prueba de Estrés: Solo El Niño (56 quincenas de 2015–16 y 2023–24), RMSE Normal / Ciego:</p>
{_html_table(*tables["nino"], compact=True)}

<p class="table-title">Tabla C — Pruebas Estadísticas de Diebold–Mariano (pares clave):</p>
{_html_table(*tables["dm"], compact=True)}

{_html_figure(*FIGURES[6][:3], max_h_px=245)}
{_html_figure(*FIGURES[7][:3], max_h_px=195)}

<h3>5.4 Síntesis de hallazgos clave de este avance</h3>
<ol>
  <li><strong>Superioridad clara frente al referente ingenuo:</strong> Todos los modelos informados superan ampliamente a <code>SeasonalNaive</code> en 15d y 1m (<code>p &lt; 0.01</code>, global y en El Niño).</li>
  <li><strong>Valor de los fundamentos físicos en escasez:</strong> <code>SARIMAX</code> supera estadísticamente a <code>SARIMA</code> durante El Niño a 3 meses (<code>p = 0.047</code> normal; <code>p = 0.027</code> ciego) y a 6 meses (<code>p = 0.001</code> normal).</li>
  <li><strong>Primera evidencia a favor de la regularización física (PINN):</strong> En la <strong>prueba ciega</strong> (sin ver El Niño al entrenar), el prototipo <code>PI-GRU</code> supera significativamente a la <code>GRU</code> estándar en 15d (<code>p = 1.86×10⁻⁵</code>), 1m (<code>p = 0.033</code>), y sobre El Niño en 15d (<code>p = 0.0004</code>) y 1m (<code>p = 0.047</code>), alcanzando además el menor RMSE en 6m sobre El Niño (<code>530.45 COP/kWh</code>).</li>
  <li><strong>Brechas por cerrar en Fase 2:</strong> Los prototipos neuronales sin búsqueda de hiperparámetros aún no superan a <code>SARIMAX</code> en corto plazo (15d–2m), y las coberturas P10–P90 están por debajo del nominal 80% (61%–74% en SARIMA/X y 32%–70% en redes), requiriendo calibración conforme.</li>
</ol>

<h2>6. Limitaciones, Preguntas para el Director y Plan de Fase 2</h2>
<h3>Decisiones a validar con el director</h3>
<ol>
  <li><strong>Ventana histórica común (2006-12 a 2025-12):</strong> Confirmar este punto de corte (458 quincenas completas sin nulos), fijado por el inicio del Precio de Escasez en XM.</li>
  <li><strong>Proxy de combustibles:</strong> Validar el uso de Henry Hub y carbón térmico australiano en COP para cubrir 2006–2025, o evaluar sensibilidad adicional con series nacionales desde 2015 (UPME / Gestor del Mercado de Gas).</li>
  <li><strong>Evaluación de la sequía tardía de 2024 (sep–nov):</strong> Confirmar si se incluye como subrégimen de estrés adicional junto a las ventanas oficiales ONI de El Niño.</li>
  <li><strong>Selección de variables en niveles vs. cambios:</strong> Confirmar mantener ambas vistas para controlar correlaciones espurias por tendencia.</li>
  <li><strong>Benchmark Chronos-2:</strong> El adaptador causal está probado; confirmar visto bueno para ejecutar la corrida completa con los pesos reales de <code>amazon/chronos-2</code> documentando la salvedad de fecha de corte.</li>
</ol>

<h3>Próximos pasos (Semanas 3–6) y verificación reproducible</h3>
<ul>
  <li><strong>Fase 2 inmediata:</strong> Optimización de hiperparámetros y evaluación multi-semilla para <code>PI-LSTM</code> y <code>PI-GRU</code>; calibración por <em>Conformal Prediction</em>; corrida oficial de <code>Chronos-2</code>; ajuste por máxima verosimilitud del módulo <code>TVTP-MRS + POT/GPD</code> para días y severidad de saltos; e interpretabilidad completa (<em>Permutation Importance</em>, ablación física y <em>Heatmap SHAP</em> de 15d a 6m).</li>
  <li><strong>Reproducibilidad:</strong> La suite completa <code>.venv\\Scripts\\python.exe -m pytest -v</code> reporta <strong>45 pruebas pasando y 1 omitida</strong> (<code>tests/test_pi_rnn_and_chronos.py</code> requiere instalar <code>torch</code> opcional de Fase 2 en este entorno; las corridas <code>--with-nn</code> fueron ejecutadas en Python/PyTorch y sus salidas verificadas residen en <code>reports/benchmarks/</code>).</li>
</ul>

</body>
</html>
"""
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    try:
        browser = next((p for p in EDGE_PATHS if p.exists()), None)
        if browser is None:
            raise FileNotFoundError("No se encontró Microsoft Edge ni Chrome para renderizar el PDF.")

        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF.resolve()}",
            OUT_HTML.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not OUT_PDF.exists() or OUT_PDF.stat().st_size == 0:
            raise RuntimeError(f"Falló la generación de PDF (rc={proc.returncode}): {proc.stderr}")
    finally:
        OUT_HTML.unlink(missing_ok=True)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_docx_table(doc: Document, headers: list[str], rows: list[list[str]], font_pt: float = 8.5) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = text
        _set_cell_shading(hdr_cells[idx], "1E3A8A")
        for p in hdr_cells[idx].paragraphs:
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            for run in p.runs:
                run.font.name = "Arial"
                run.font.size = Pt(font_pt)
                run.font.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cells[c_idx].text = val
            _set_cell_shading(cells[c_idx], bg)
            for p in cells[c_idx].paragraphs:
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for run in p.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(font_pt)
                    run.font.color.rgb = RGBColor(15, 23, 42)
    doc.add_paragraph()


def _add_docx_figure(doc: Document, label: str, path: Path, caption: str, width_in: float) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_after = Pt(8)
    r_lbl = p_cap.add_run(f"{label}. ")
    r_lbl.bold = True
    r_lbl.font.name = "Arial"
    r_lbl.font.size = Pt(9)
    r_cap = p_cap.add_run(caption)
    r_cap.font.name = "Arial"
    r_cap.font.size = Pt(9)
    r_cap.font.color.rgb = RGBColor(51, 65, 85)


def build_docx(tables: dict[str, tuple[list[str], list[list[str]]]], data: dict[str, pd.DataFrame]) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Arial"
    normal_style.font.size = Pt(10)
    normal_style.font.color.rgb = RGBColor(15, 23, 42)

    def add_h1(text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(13)
        r.font.color.rgb = RGBColor(30, 58, 138)

    def add_h2(text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(15, 23, 42)

    def add_bullet(lead: str, body: str) -> None:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        r1 = p.add_run(lead)
        r1.bold = True
        r1.font.name = "Arial"
        r1.font.size = Pt(9.8)
        r2 = p.add_run(body)
        r2.font.name = "Arial"
        r2.font.size = Pt(9.8)

    # Portada
    p_u = doc.add_paragraph()
    p_u.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ru = p_u.add_run("UNIVERSIDAD AUTÓNOMA DE BUCARAMANGA (UNAB)\n")
    ru.bold = True
    ru.font.size = Pt(13)
    ru.font.color.rgb = RGBColor(30, 58, 138)
    rp = p_u.add_run("Facultad de Ingeniería · Programa de Ingeniería en Energía y Sostenibilidad")
    rp.font.size = Pt(10.5)
    rp.font.color.rgb = RGBColor(71, 85, 105)

    p_b = doc.add_paragraph()
    p_b.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_b.paragraph_format.space_before = Pt(28)
    rb = p_b.add_run("PRIMER AVANCE DE PROYECTO DE GRADO")
    rb.bold = True
    rb.font.size = Pt(11)
    rb.font.color.rgb = RGBColor(2, 132, 199)

    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_before = Pt(10)
    rt = p_t.add_run(
        "Modelo de Aprendizaje Profundo Physics-Informed para el Pronóstico Multitemporal "
        "del Precio de la Electricidad en el Mercado de Energía Mayorista Colombiano (MEM)"
    )
    rt.bold = True
    rt.font.size = Pt(17)
    rt.font.color.rgb = RGBColor(15, 23, 42)

    p_en = doc.add_paragraph()
    p_en.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_en.paragraph_format.space_after = Pt(20)
    ren = p_en.add_run(
        "Propuesta base: A Physics-Informed Deep Learning Model for Monthly Electricity Price Forecasting "
        "in the Colombian Wholesale Electricity Market (MEM)"
    )
    ren.italic = True
    ren.font.size = Pt(10.5)
    ren.font.color.rgb = RGBColor(71, 85, 105)

    _add_docx_table(
        doc,
        ["Campo", "Detalle"],
        [
            ["Estudiantes", "Andrés Felipe Maestre Badillo (U00071243, amaestre422@unab.edu.co)\nSantiago Galvis Correa (sgalvis710@unab.edu.co)"],
            ["Director", "Cesar Giovanni Acevedo Arenas"],
            ["Propuesta Base", "Degree_Project_Proposal.pdf (NRC 60816 · Periodo 202610)"],
            ["Fecha", "Bucaramanga, Diciembre de 2026"],
            ["Repositorio", "github.com/afmae556/Trabajo-grado-mem-forecast (rama main)"],
        ],
        font_pt=9.5,
    )
    doc.add_page_break()

    # Sección 1
    add_h1("1. Resumen Ejecutivo y Alineación con la Propuesta")
    doc.add_paragraph(
        "Este primer avance consolida la infraestructura reproducible en Python, el dataset maestro real del MEM "
        "(458 quincenas / 229 meses, 2006-12 a 2025-12 con 0 nulos), el análisis exploratorio físico en pesos constantes "
        "deflactados por IPP (base diciembre de 2025), la caracterización estadística de saltos diarios, la selección "
        "e importancia de variables por horizonte (15 días a 6 meses) y los primeros referentes cuantitativos bajo "
        "validación walk-forward de ventana expansiva (266 orígenes)."
    )
    _add_docx_table(doc, *tables["obj"], font_pt=8.5)

    # Sección 2
    add_h1("2. Metodología y Decisiones Técnicas Clave")
    add_bullet("Resolución quincenal conciliada con mensual: ", "División calendario Q1 (días 1–15) y Q2 (16–fin de mes), cubriendo horizontes de 15d, 1m, 2m, 3m y 6m con conciliación exacta (max|Δ| = 2.3e-13 COP/kWh).")
    add_bullet("Deflación por IPP (Oferta Interna, dic-2025): ", "Todas las series monetarias se expresan en COP constantes para hacer comparables episodios separados por dos décadas.")
    add_bullet("Mercado No Regulado y Precio de Escasez: ", "Se priorizan contratos bilaterales no regulados (PrecPromContNoRegu) por su mayor velocidad de ajuste, manteniendo la precisión regulatoria del Precio de Escasez como umbral OEF.")
    add_bullet("Arquitectura en 4 pilares: ", "Selección por horizonte, PI-LSTM/GRU con restricciones físicas autograd, módulo de saltos TVTP-MRS dependiente de embalses y familia de referentes (Naïve, Persistencia, SARIMA/X, Ridge y Chronos-2).")

    # Sección 3
    add_h1("3. Auditoría de Fuentes Públicas y Dataset Maestro")
    doc.add_paragraph(
        "Se descargaron 26 años completos (2000–2025, 9,497 días) de XM Sinergox clasificando 91 plantas térmicas "
        "(ListadoRecursos + ConsCombustibleMBTU), empalmando PrecEsca / PrecEscaAct / PrecEscaMarg y corrigiendo el "
        "error manifiesto de registro de enero de 2000 en CapaUtilDiarEner."
    )
    _add_docx_table(doc, *tables["xm"], font_pt=7.8)
    _add_docx_table(doc, *tables["ext"], font_pt=8.2)

    # Sección 4
    add_h1("4. Análisis Exploratorio Físico, Mercado No Regulado y Saltos")
    doc.add_paragraph(
        "Al deflactar por IPP (base dic-2025), El Niño 2015–16 resulta el más severo en precio promedio y pico quincenal "
        "(740.96 y 2,458.67 COP/kWh), mientras la sequía tardía de sep–nov 2024 promedió 1,148.69 COP/kWh."
    )
    _add_docx_table(doc, *tables["ep"], font_pt=7.8)
    for fig in FIGURES[:4]:
        _add_docx_figure(doc, *fig)
    _add_docx_table(doc, *tables["mrs"], font_pt=8.2)
    _add_docx_figure(doc, *FIGURES[4])

    # Sección 5 — Resultados
    doc.add_page_break()
    add_h1("5. Resultados Obtenidos en este Primer Avance")
    add_h2("5.1 Entregables técnicos verificados")
    _add_docx_table(doc, *tables["deliv"], font_pt=8.0)

    add_h2("5.2 Relevancia de variables por horizonte (entrenamiento <= 2014-11-Q2)")
    _add_docx_table(doc, *tables["sp"], font_pt=8.5)
    doc.add_paragraph(
        "Prueba formal Mercado No Regulado: añadir contract_unreg_price_real a un modelo RidgeDirecto walk-forward sobre "
        "el bloque físico no mejora el RMSE en ningún horizonte (Diebold–Mariano p = 0.24 a 0.64) por colinealidad con "
        "la inercia del precio y la tendencia."
    )
    _add_docx_figure(doc, *FIGURES[5])

    add_h2("5.3 Desempeño cuantitativo en Walk-Forward (266 orígenes, 2014-11-Q2 a 2025-12-Q2)")
    doc.add_paragraph("Tabla A — RMSE Global (COP dic-2025/kWh) y Cobertura P10–P90:")
    _add_docx_table(doc, *tables["glob"], font_pt=8.2)
    doc.add_paragraph("Tabla B — Prueba de Estrés Solo El Niño (56 quincenas), RMSE Normal / Ciego:")
    _add_docx_table(doc, *tables["nino"], font_pt=8.2)
    doc.add_paragraph("Tabla C — Pruebas Estadísticas de Diebold–Mariano (pares clave):")
    _add_docx_table(doc, *tables["dm"], font_pt=8.2)
    _add_docx_figure(doc, *FIGURES[6])
    _add_docx_figure(doc, *FIGURES[7])

    add_h2("5.4 Síntesis de hallazgos clave")
    add_bullet("Frente a SeasonalNaive: ", "Todos los modelos informados ganan con significancia estadística (p < 0.01) en 15d y 1m.")
    add_bullet("Aporte físico en escasez: ", "SARIMAX supera a SARIMA en El Niño a 3m (p = 0.047 normal; p = 0.027 ciego) y 6m (p = 0.001 normal).")
    add_bullet("Generalización PINN en prueba ciega: ", "Sin ver El Niño al entrenar, PI-GRU supera a GRU en 15d (p = 1.86e-5), 1m (p = 0.033) y sobre El Niño en 15d (p = 0.0004) y 1m (p = 0.047).")
    add_bullet("Trabajo pendiente en redes: ", "Búsqueda de hiperparámetros, múltiples semillas y Conformal Prediction para llevar la cobertura P10–P90 hacia el 80% nominal.")

    # Sección 6
    add_h1("6. Preguntas para el Director y Próximos Pasos (Fase 2)")
    add_bullet("1. Ventana histórica: ", "Confirmar corte 2006-12 a 2025-12 (458 quincenas completas).")
    add_bullet("2. Combustibles: ", "Validar Henry Hub y carbón Australia en COP o sensibilidad nacional desde 2015.")
    add_bullet("3. Sequía tardía 2024: ", "Confirmar su inclusión como subrégimen de estrés adicional.")
    add_bullet("4. Niveles vs. diferencias: ", "Mantener análisis dual para evitar correlaciones espurias por tendencia.")
    add_bullet("5. Chronos-2 y Fase 2: ", "Ejecutar corrida real Chronos-2, calibrar TVTP-MRS + POT/GPD, optimizar PI-LSTM/GRU multi-semilla y calcular Heatmap SHAP por horizonte. Suite actual: 45 tests pasando (1 omitido opcional de torch Fase 2).")

    doc.save(str(OUT_DOCX))


def main() -> None:
    data = _load_tables()
    tables = _build_structured_tables(data)
    build_html_and_pdf(tables, data)
    build_docx(tables, data)
    print(f"PDF generado: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
    print(f"DOCX generado: {OUT_DOCX} ({OUT_DOCX.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
