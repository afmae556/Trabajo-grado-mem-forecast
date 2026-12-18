"""Ingesta reproducible de fuentes externas (Persona B): NOAA (ONI), DANE (ISE, IPP) y combustibles.

Genera ``data/interim/ext_quincenal.parquet`` cumpliendo ``EXT_QUINCENAL_COLS`` del Contrato
de Datos, una tabla complementaria ``data/interim/ext_quincenal_extras.parquet`` (columnas
descriptivas que NO deben usarse para entrenar) y la auditoría
``reports/ext_coverage_quality_table.csv``.

Fuentes (100% públicas, sin API key)
------------------------------------
* ONI  : NOAA CPC  https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt
* ISE  : DANE, anexo "9 actividades", Cuadro 2 (serie ajustada por efecto estacional y calendario,
         base 2015=100).
* IPP  : DANE, anexo "IPP históricos", Oferta Interna total (base dic-2014 = 100), deflactor
         estándar usado por la CREG en el sector eléctrico.
* Gas  : Henry Hub spot mensual (FRED ``MHHNGSP``, USD/MMBtu).
* Carbón: Carbón térmico australiano (FRED ``PCOALAUUSDM``, USD/t, serie IMF/World Bank).
* TRM  : Promedio mensual COP por USD (FRED ``COLCCUSMA02STM``, OECD MEI).

``gas_price`` y ``coal_price`` se guardan en **COP** (USD x TRM del mismo mes) para que la
deflactación por IPP del ``merge_master_dataset.py`` sea coherente (IPP es un índice en pesos).
Las versiones en USD quedan en la tabla de extras.

Reglas de causalidad (anti-leakage) por quincena del mes M
----------------------------------------------------------
Una variable mensual sólo entra en la quincena cuando ya estaba publicada en el calendario real:

==================  =====================  =====================  ==========================
Columna             Q1 (días 1–15 de M)    Q2 (días 16–fin de M)  Motivo
==================  =====================  =====================  ==========================
oni                 ONI centrado en M-3    ONI centrado en M-2    CPC publica el trimestre
                                                                  centrado en c a inicios de
                                                                  c+2 (≈ días 3–10).
ise_lag2m           ISE de M-3             ISE de M-2             DANE publica el mes m hacia
                                                                  el día ~15–17 de m+2.
gas/coal_price      promedio de M-1        promedio de M-1        El promedio de M sólo se
                                                                  conoce al cerrar M.
ipp_index           IPP de M               IPP de M               Contemporáneo: SOLO para
                                                                  deflactar precios realizados.
==================  =====================  =====================  ==========================

Es decir, el rezago acordado de 2 meses (4 quincenas) es el **mínimo**; en Q1 se agrega un mes
porque el dato de M-2 todavía no ha salido en esos días. ``ise_raw`` y ``oni_raw`` (extras) son
contemporáneos y sólo sirven para gráficas descriptivas.

Uso
---
    python -m src.ingestion.ext_downloader            # descarga lo que falte en caché y construye
    python -m src.ingestion.ext_downloader --refresh  # fuerza re-descarga de todas las fuentes
    python -m src.ingestion.ext_downloader --offline  # sólo usa la caché local de data/raw/
"""

from __future__ import annotations

import argparse
import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.calendar_utils import build_quincenal_calendar
from src.utils.data_contract import EXT_QUINCENAL_COLS, validate_dataframe

RAW_NOAA_DIR = Path("data/raw/noaa")
RAW_DANE_DIR = Path("data/raw/dane")
RAW_FUELS_DIR = Path("data/raw/fuels")
EXT_QUINCENAL_PATH = Path("data/interim/ext_quincenal.parquet")
EXT_EXTRAS_PATH = Path("data/interim/ext_quincenal_extras.parquet")
COVERAGE_TABLE_PATH = Path("reports/ext_coverage_quality_table.csv")

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
DANE_BASE = "https://www.dane.gov.co"
DANE_ISE_PAGE = (
    DANE_BASE + "/index.php/estadisticas-por-tema/cuentas-nacionales/"
    "indicador-de-seguimiento-a-la-economia-ise"
)
DANE_IPP_PAGE = (
    DANE_BASE + "/index.php/estadisticas-por-tema/precios-y-costos/indice-de-precios-del-productor-ipp"
)
ISE_FILE_PATTERN = re.compile(r"/files/operaciones/ISE/(anex-ISE-9actividades-[a-z]+\d{4}\.xlsx)", re.I)
IPP_FILE_PATTERN = re.compile(r"/files/operaciones/IPP/(anex-IPP-historicos-[a-z]+\d{4}\.xlsx)", re.I)

FRED_SERIES: dict[str, str] = {
    "gas_usd": "MHHNGSP",  # Henry Hub, USD/MMBtu
    "coal_usd": "PCOALAUUSDM",  # Carbón térmico Australia, USD/t
    "trm": "COLCCUSMA02STM",  # COP por USD, promedio mensual
}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    )
}

# Ventana por defecto: alineada con los datos XM de Persona A (fin 2025-12).
DEFAULT_START_YEAR = 2005
DEFAULT_END_YEAR = 2025
REQUIRED_COMPLETE_FROM = "2006-12-Q1"  # inicio de la ventana común con 0% nulos en XM

ONI_SEASON_CENTER: dict[str, int] = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}

SPANISH_MONTHS: dict[str, int] = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}


@dataclass(frozen=True)
class CausalLag:
    """Rezago en meses que se aplica a una serie mensual según la quincena del mes destino."""

    q1_months: int
    q2_months: int


ONI_LAG = CausalLag(q1_months=3, q2_months=2)
ISE_LAG = CausalLag(q1_months=3, q2_months=2)
FUEL_LAG = CausalLag(q1_months=1, q2_months=1)
IPP_CONTEMPORANEOUS = CausalLag(q1_months=0, q2_months=0)
IPP_FEATURE_LAG = CausalLag(q1_months=2, q2_months=1)  # IPP de M sale ~día 4–5 de M+1


# ---------------------------------------------------------------------------
# Descarga con caché
# ---------------------------------------------------------------------------
def _http_get(url: str, timeout: int = 60) -> bytes:
    import requests

    last_err: Exception | None = None
    for _ in range(3):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except Exception as err:  # pragma: no cover - depende de la red
            last_err = err
    raise RuntimeError(f"No se pudo descargar {url}: {last_err}")


def _cached_download(url: str, dest: Path, refresh: bool, offline: bool) -> Path:
    if dest.exists() and not refresh:
        return dest
    if offline:
        raise FileNotFoundError(f"Modo offline y no existe la caché {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_http_get(url))
    print(f"  descargado {url} -> {dest}")
    return dest


def _file_period_key(name: str) -> tuple[int, int]:
    """Ordena anexos DANE por el mes/año que aparece en el nombre (p. ej. '...-sep2026.xlsx')."""
    abbr = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8,
            "sep": 9, "oct": 10, "nov": 11, "dic": 12}
    m = re.search(r"-([a-z]+)(\d{4})\.xlsx$", name, re.I)
    if not m:
        return (0, 0)
    return (int(m.group(2)), abbr.get(m.group(1).lower()[:3], 0))


def _latest_cached(directory: Path, glob: str) -> Path | None:
    files = sorted(directory.glob(glob), key=lambda p: _file_period_key(p.name))
    return files[-1] if files else None


def _download_dane_annex(
    page_url: str, pattern: re.Pattern[str], glob: str, refresh: bool, offline: bool
) -> Path:
    """Busca en la página del DANE el anexo vigente; si no hay red usa el último en caché."""
    cached = _latest_cached(RAW_DANE_DIR, glob)
    if offline or (cached is not None and not refresh):
        if cached is None:
            raise FileNotFoundError(f"No hay anexo DANE en caché ({RAW_DANE_DIR / glob}).")
        return cached
    try:
        html = _http_get(page_url).decode("utf-8", errors="ignore")
        match = pattern.search(html)
        if not match:
            raise RuntimeError(f"No se encontró el enlace del anexo en {page_url}")
        dest = RAW_DANE_DIR / match.group(1)
        return _cached_download(DANE_BASE + match.group(0), dest, refresh=refresh, offline=False)
    except Exception as err:
        if cached is not None:
            print(f"  [aviso] DANE no disponible ({err}); se usa la caché {cached.name}")
            return cached
        raise RuntimeError(
            f"{err}\nDescarga manualmente el anexo desde {page_url} y guárdalo en {RAW_DANE_DIR}/"
        ) from err


def download_all(refresh: bool = False, offline: bool = False) -> dict[str, Path]:
    """Descarga (o reutiliza de caché) todas las fuentes crudas y devuelve sus rutas."""
    paths: dict[str, Path] = {}
    paths["oni"] = _cached_download(ONI_URL, RAW_NOAA_DIR / "oni.ascii.txt", refresh, offline)
    for key, series_id in FRED_SERIES.items():
        paths[key] = _cached_download(
            FRED_CSV_URL.format(series_id=series_id),
            RAW_FUELS_DIR / f"fred_{series_id}.csv",
            refresh,
            offline,
        )
    paths["ise"] = _download_dane_annex(
        DANE_ISE_PAGE, ISE_FILE_PATTERN, "anex-ISE-9actividades-*.xlsx", refresh, offline
    )
    paths["ipp"] = _download_dane_annex(
        DANE_IPP_PAGE, IPP_FILE_PATTERN, "anex-IPP-historicos-*.xlsx", refresh, offline
    )
    return paths


# ---------------------------------------------------------------------------
# Parsers -> series mensuales indexadas por pd.Period("M")
# ---------------------------------------------------------------------------
def _norm(text: object) -> str:
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s).strip()


def parse_oni(path: Path) -> pd.Series:
    """ONI (anomalía °C) indexado por el mes CENTRAL del trimestre móvil."""
    df = pd.read_csv(path, sep=r"\s+")
    df.columns = [c.strip().upper() for c in df.columns]
    months = df["SEAS"].map(ONI_SEASON_CENTER)
    if months.isna().any():
        raise ValueError(f"Trimestres ONI desconocidos: {df.loc[months.isna(), 'SEAS'].unique()}")
    idx = pd.PeriodIndex.from_fields(year=df["YR"].astype(int), month=months.astype(int), freq="M")
    s = pd.Series(df["ANOM"].astype(float).to_numpy(), index=idx, name="oni_center")
    return s[~s.index.duplicated(keep="last")].sort_index()


def parse_fred(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    date_col = df.columns[0]
    val_col = df.columns[1]
    values = pd.to_numeric(df[val_col], errors="coerce")  # FRED usa "." para faltantes
    idx = pd.to_datetime(df[date_col]).dt.to_period("M")
    return pd.Series(values.to_numpy(), index=idx, name=val_col).dropna().sort_index()


def _parse_year_label(value: object) -> int | None:
    m = re.match(r"^\s*(\d{4})", str(value)) if value is not None else None
    return int(m.group(1)) if m else None


def parse_ise(path: Path, sheet: str = "Cuadro 2") -> pd.Series:
    """ISE total (base 2015=100). Por defecto la serie desestacionalizada (Cuadro 2)."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    first_col = raw.iloc[:, 0].map(_norm)
    header_rows = raw.index[first_col == "concepto"].tolist()
    total_rows = raw.index[first_col == "indicador de seguimiento a la economia"].tolist()
    if not header_rows or not total_rows:
        raise ValueError(f"Estructura inesperada en {path.name}/{sheet}")
    h = header_rows[0]
    total = next(r for r in total_rows if r > h)
    years = raw.iloc[h, 1:].map(_parse_year_label).ffill()
    months = raw.iloc[h + 1, 1:].map(lambda v: SPANISH_MONTHS.get(_norm(v).split(" ")[0]))
    vals = pd.to_numeric(raw.iloc[total, 1:], errors="coerce")
    ok = years.notna() & months.notna() & vals.notna()
    idx = pd.PeriodIndex.from_fields(
        year=years[ok].astype(int), month=months[ok].astype(int), freq="M"
    )
    s = pd.Series(vals[ok].astype(float).to_numpy(), index=idx, name="ise")
    if s.index.duplicated().any():
        raise ValueError("Meses duplicados en el ISE: revisar el anexo.")
    return s.sort_index()


def parse_ipp(path: Path, column: str = "oferta interna") -> pd.Series:
    """IPP total de Oferta Interna (base dic-2014=100) desde el anexo histórico del DANE."""
    raw = pd.read_excel(path, header=None)
    col_idx = None
    for r in range(min(15, len(raw))):
        row = raw.iloc[r].map(_norm)
        hits = [j for j, v in enumerate(row) if v == column]
        if hits:
            col_idx = hits[0]
            break
    if col_idx is None:
        raise ValueError(f"No se encontró la columna '{column}' en {path.name}")
    years = raw.iloc[:, 0].map(_parse_year_label).ffill()
    months = raw.iloc[:, 1].map(
        lambda v: SPANISH_MONTHS.get(_norm(v).split(" ")[0]) if isinstance(v, str) else None
    )
    vals = pd.to_numeric(raw.iloc[:, col_idx], errors="coerce")
    ok = years.notna() & months.notna() & vals.notna()
    idx = pd.PeriodIndex.from_fields(
        year=years[ok].astype(int), month=months[ok].astype(int), freq="M"
    )
    s = pd.Series(vals[ok].astype(float).to_numpy(), index=idx, name="ipp")
    if s.index.duplicated().any():
        raise ValueError("Meses duplicados en el IPP: revisar el anexo.")
    return s.sort_index()


# ---------------------------------------------------------------------------
# Mensual -> quincenal causal
# ---------------------------------------------------------------------------
def monthly_to_quincenal_causal(
    monthly: pd.Series, calendar: pd.DataFrame, lag: CausalLag
) -> pd.Series:
    """Asigna a cada quincena el valor mensual publicado según ``lag`` (sin interpolar)."""
    target = pd.PeriodIndex.from_fields(
        year=calendar["year"].astype(int), month=calendar["month"].astype(int), freq="M"
    )
    is_q1 = calendar["period_id"].str.endswith("Q1").to_numpy()
    lag_months = np.where(is_q1, lag.q1_months, lag.q2_months)
    source = pd.PeriodIndex([p - int(k) for p, k in zip(target, lag_months)], freq="M")
    return pd.Series(monthly.reindex(source).to_numpy(), index=calendar.index)


def build_ext_quincenal(
    oni_center: pd.Series,
    ise_sa: pd.Series,
    ipp: pd.Series,
    gas_usd: pd.Series,
    coal_usd: pd.Series,
    trm: pd.Series,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    trim_incomplete_start: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye (ext_quincenal, extras) a partir de las series mensuales ya parseadas."""
    cal = build_quincenal_calendar(start_year, end_year).reset_index(drop=True)

    oni = monthly_to_quincenal_causal(oni_center, cal, ONI_LAG)
    gas_cop_m = (gas_usd * trm).dropna()
    coal_cop_m = (coal_usd * trm).dropna()

    out = pd.DataFrame(
        {
            "period_id": cal["period_id"],
            "oni": oni,
            "oni_delta_3m": oni - oni.shift(6),  # 3 meses = 6 quincenas, sobre el ONI causal
            "ise_raw": monthly_to_quincenal_causal(ise_sa, cal, IPP_CONTEMPORANEOUS),
            "ise_lag2m": monthly_to_quincenal_causal(ise_sa, cal, ISE_LAG),
            "ipp_index": monthly_to_quincenal_causal(ipp, cal, IPP_CONTEMPORANEOUS),
            "gas_price": monthly_to_quincenal_causal(gas_cop_m, cal, FUEL_LAG),
            "coal_price": monthly_to_quincenal_causal(coal_cop_m, cal, FUEL_LAG),
            "year": cal["year"].astype(int),
            "month": cal["month"].astype(int),
            "quincena_num": cal["quincena_num"].astype(int),
        }
    )
    phase = 2.0 * np.pi * (out["quincena_num"].to_numpy() - 1) / 24.0
    out["sin_season"] = np.sin(phase)
    out["cos_season"] = np.cos(phase)
    out = out[EXT_QUINCENAL_COLS]

    extras = pd.DataFrame(
        {
            "period_id": cal["period_id"],
            "oni_raw": monthly_to_quincenal_causal(oni_center, cal, IPP_CONTEMPORANEOUS),
            "ipp_lag1m": monthly_to_quincenal_causal(ipp, cal, IPP_FEATURE_LAG),
            "gas_price_usd": monthly_to_quincenal_causal(gas_usd, cal, FUEL_LAG),
            "coal_price_usd": monthly_to_quincenal_causal(coal_usd, cal, FUEL_LAG),
            "trm_cop_usd": monthly_to_quincenal_causal(trm, cal, FUEL_LAG),
        }
    )

    if trim_incomplete_start:
        complete = out.notna().all(axis=1) & extras.notna().all(axis=1)
        if not complete.any():
            raise ValueError("Ninguna quincena tiene todas las variables externas completas.")
        first = int(np.argmax(complete.to_numpy()))
        out = out.iloc[first:].reset_index(drop=True)
        extras = extras.iloc[first:].reset_index(drop=True)
    return out, extras


# ---------------------------------------------------------------------------
# Auditoría
# ---------------------------------------------------------------------------
def build_coverage_table(monthly: dict[str, tuple[pd.Series, str, str, str]], ext: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, (series, source, unit, rule) in monthly.items():
        s = series.dropna()
        q = ext[col] if col in ext.columns else pd.Series(dtype=float)
        rows.append(
            {
                "variable": col,
                "fuente": source,
                "unidad": unit,
                "regla_causal": rule,
                "mensual_inicio": str(s.index.min()),
                "mensual_fin": str(s.index.max()),
                "mensual_n": int(len(s)),
                "quincenal_nulos": int(q.isna().sum()) if len(q) else None,
                "min": round(float(q.min()), 4) if len(q) else None,
                "mediana": round(float(q.median()), 4) if len(q) else None,
                "max": round(float(q.max()), 4) if len(q) else None,
            }
        )
    return pd.DataFrame(rows)


def run(refresh: bool = False, offline: bool = False, end_year: int = DEFAULT_END_YEAR) -> pd.DataFrame:
    print("1/4 Descargando / leyendo caché de fuentes externas...")
    paths = download_all(refresh=refresh, offline=offline)

    print("2/4 Parseando series mensuales...")
    oni_center = parse_oni(paths["oni"])
    ise_sa = parse_ise(paths["ise"], sheet="Cuadro 2")
    ipp = parse_ipp(paths["ipp"])
    gas_usd = parse_fred(paths["gas_usd"])
    coal_usd = parse_fred(paths["coal_usd"])
    trm = parse_fred(paths["trm"])

    print("3/4 Construyendo tabla quincenal causal...")
    ext, extras = build_ext_quincenal(oni_center, ise_sa, ipp, gas_usd, coal_usd, trm, end_year=end_year)
    validate_dataframe(ext, "ext_quincenal")
    window = ext[ext["period_id"] >= REQUIRED_COMPLETE_FROM]
    nulls = window.isna().sum()
    if nulls.any():
        raise ValueError(f"Nulos en la ventana obligatoria desde {REQUIRED_COMPLETE_FROM}:\n{nulls[nulls > 0]}")

    print("4/4 Guardando salidas...")
    EXT_QUINCENAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ext.to_parquet(EXT_QUINCENAL_PATH, index=False)
    extras.to_parquet(EXT_EXTRAS_PATH, index=False)

    gas_cop = (gas_usd * trm).dropna()
    coal_cop = (coal_usd * trm).dropna()
    monthly = {
        "oni": (oni_center, "NOAA CPC oni.ascii.txt", "°C (anomalía)", "Q1: centro M-3 | Q2: centro M-2"),
        "oni_delta_3m": (oni_center.diff(3), "Derivada de oni", "°C", "oni(t) - oni(t-6 quincenas)"),
        "ise_raw": (ise_sa, f"DANE {paths['ise'].name} Cuadro 2 (desest.)", "índice 2015=100", "Contemporáneo: NO usar para entrenar"),
        "ise_lag2m": (ise_sa, f"DANE {paths['ise'].name} Cuadro 2 (desest.)", "índice 2015=100", "Q1: M-3 | Q2: M-2"),
        "ipp_index": (ipp, f"DANE {paths['ipp'].name} Oferta Interna", "índice dic-2014=100", "Contemporáneo: sólo deflactor"),
        "gas_price": (gas_cop, "FRED MHHNGSP x COLCCUSMA02STM", "COP/MMBtu", "Q1 y Q2: promedio de M-1"),
        "coal_price": (coal_cop, "FRED PCOALAUUSDM x COLCCUSMA02STM", "COP/t", "Q1 y Q2: promedio de M-1"),
    }
    table = build_coverage_table(monthly, ext)
    extra_info = {
        "oni_raw": (oni_center, "NOAA CPC (extras)", "°C", "Contemporáneo centrado: sólo gráficas"),
        "ipp_lag1m": (ipp, "DANE IPP (extras)", "índice dic-2014=100", "Q1: M-2 | Q2: M-1 (si se usa como feature)"),
        "gas_price_usd": (gas_usd, "FRED MHHNGSP (extras)", "USD/MMBtu", "Q1 y Q2: M-1"),
        "coal_price_usd": (coal_usd, "FRED PCOALAUUSDM (extras)", "USD/t", "Q1 y Q2: M-1"),
        "trm_cop_usd": (trm, "FRED COLCCUSMA02STM (extras)", "COP/USD", "Q1 y Q2: M-1"),
    }
    table = pd.concat([table, build_coverage_table(extra_info, extras)], ignore_index=True)
    table.insert(0, "quincenal_inicio", ext["period_id"].iloc[0])
    table.insert(1, "quincenal_fin", ext["period_id"].iloc[-1])
    COVERAGE_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(COVERAGE_TABLE_PATH, index=False, encoding="utf-8")

    print(
        f"OK: {EXT_QUINCENAL_PATH} ({len(ext)} quincenas, {ext['period_id'].iloc[0]} a "
        f"{ext['period_id'].iloc[-1]}), extras en {EXT_EXTRAS_PATH}, auditoría en {COVERAGE_TABLE_PATH}"
    )
    return ext


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--refresh", action="store_true", help="Forzar re-descarga de todas las fuentes")
    parser.add_argument("--offline", action="store_true", help="Usar sólo la caché de data/raw/")
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    args = parser.parse_args()
    run(refresh=args.refresh, offline=args.offline, end_year=args.end_year)


if __name__ == "__main__":
    main()
