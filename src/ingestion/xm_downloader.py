"""Descargador robusto de series históricas de XM (Sinergox) vía pydataxm con caché Parquet anual."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
import pandas as pd

try:
    from pydataxm import pydataxm
except ImportError:  # pragma: no cover
    import pydataxm  # type: ignore

RAW_XM_DIR = Path("data/raw/xm")
TECH_MAP_PATH = RAW_XM_DIR / "resource_technology_map.csv"

START_YEAR = 2000
END_YEAR = 2025

# Métricas por Sistema: (metric_id, entity, min_year, max_year)
SYSTEM_METRICS: list[tuple[str, str, int, int]] = [
    ("PrecBolsNaci", "Sistema", 2000, 2025),
    ("PrecPromContNoRegu", "Sistema", 2000, 2025),
    ("PrecPromContRegu", "Sistema", 2000, 2025),
    ("PorcVoluUtilDiar", "Sistema", 2000, 2025),
    ("VoluUtilDiarEner", "Sistema", 2000, 2025),
    ("CapaUtilDiarEner", "Sistema", 2000, 2025),
    ("PorcApor", "Sistema", 2000, 2025),
    ("AporEner", "Sistema", 2000, 2025),
    ("AporEnerMediHist", "Sistema", 2000, 2025),
    ("DemaSIN", "Sistema", 2000, 2025),
    ("PrecEsca", "Sistema", 2006, 2025),
    ("PrecEscaAct", "Sistema", 2017, 2025),
    ("PrecEscaMarg", "Sistema", 2017, 2025),
    ("PrecEscaPon", "Sistema", 2017, 2025),
]

RESOURCE_METRICS: list[tuple[str, str, int, int]] = [
    ("Gene", "Recurso", 2000, 2025),
    ("DispoDeclarada", "Recurso", 2000, 2025),
]

HISTORICAL_THERMAL_CODES: set[str] = {
    "CTM1",
    "CTM2",
    "CTMO",
    "TFL1",
    "TFL2",
    "TFL3",
}


def _year_quarters(year: int) -> list[tuple[dt.date, dt.date]]:
    return [
        (dt.date(year, 1, 1), dt.date(year, 3, 31)),
        (dt.date(year, 4, 1), dt.date(year, 6, 30)),
        (dt.date(year, 7, 1), dt.date(year, 9, 30)),
        (dt.date(year, 10, 1), dt.date(year, 12, 31)),
    ]


def _year_months(year: int) -> list[tuple[dt.date, dt.date]]:
    months: list[tuple[dt.date, dt.date]] = []
    for m in range(1, 13):
        start_d = dt.date(year, m, 1)
        if m == 12:
            end_d = dt.date(year, 12, 31)
        else:
            end_d = dt.date(year, m + 1, 1) - dt.timedelta(days=1)
        months.append((start_d, end_d))
    return months


def _request_with_retry(
    api: pydataxm.ReadDB,
    metric_id: str,
    entity: str,
    start_d: dt.date,
    end_d: dt.date,
    retries: int = 3,
) -> pd.DataFrame:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            df = api.request_data(metric_id, entity, start_d, end_d)
            if df is None:
                return pd.DataFrame()
            return df
        except Exception as exc:  # pragma: no cover - resilencia de red
            last_exc = exc
            time.sleep(1.0 * (2**attempt))
    if last_exc is not None:
        raise last_exc
    return pd.DataFrame()


def fetch_year_robust(
    api: pydataxm.ReadDB,
    metric_id: str,
    entity: str,
    year: int,
) -> pd.DataFrame:
    """Descarga un año completo con fallback a trimestres y meses si es necesario."""
    start_y = dt.date(year, 1, 1)
    end_y = dt.date(year, 12, 31)
    try:
        df = _request_with_retry(api, metric_id, entity, start_y, end_y, retries=2)
        if not df.empty:
            return df
    except Exception:
        pass

    # Fallback por trimestres
    q_frames: list[pd.DataFrame] = []
    q_failed = False
    for qs, qe in _year_quarters(year):
        try:
            qdf = _request_with_retry(api, metric_id, entity, qs, qe, retries=2)
            if not qdf.empty:
                q_frames.append(qdf)
        except Exception:
            q_failed = True
            break
    if not q_failed and q_frames:
        return pd.concat(q_frames, ignore_index=True)

    # Fallback por meses
    m_frames: list[pd.DataFrame] = []
    for ms, me in _year_months(year):
        try:
            mdf = _request_with_retry(api, metric_id, entity, ms, me, retries=3)
            if not mdf.empty:
                m_frames.append(mdf)
        except Exception as exc:
            print(f"  [WARN] Falló {metric_id} ({entity}) {ms}..{me}: {exc}", flush=True)
    return pd.concat(m_frames, ignore_index=True) if m_frames else pd.DataFrame()


def _clean_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
        out = out.dropna(subset=["Date"])
    hour_cols = [c for c in out.columns if c.startswith("Values_Hour")]
    for col in hour_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "Value" in out.columns:
        out["Value"] = pd.to_numeric(out["Value"], errors="coerce")
    return out


def _deduplicate_xm(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    subset_cols = [c for c in ["Date", "Id", "Values_code", "Code"] if c in df.columns]
    if subset_cols:
        df = df.drop_duplicates(subset=subset_cols, keep="last")
    if "Date" in df.columns:
        df = df.sort_values(subset_cols if subset_cols else ["Date"]).reset_index(drop=True)
    return df


def _compact_resource_hourly(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Pre-agrega tablas horarias por Recurso a granularidad diaria compacta."""
    if df.empty:
        return df
    clean = _clean_numeric_columns(df)
    hour_cols = sorted([c for c in clean.columns if c.startswith("Values_Hour")])
    vals = clean[hour_cols]
    if mode == "sum":
        daily_val = vals.sum(axis=1, min_count=1)
    elif mode == "mean":
        daily_val = vals.mean(axis=1)
    else:
        raise ValueError(f"Modo desconocido: {mode}")

    out = pd.DataFrame(
        {
            "Date": clean["Date"],
            "Values_code": clean["Values_code"].astype(str).str.strip(),
            "DailyValue": daily_val,
            "ValidHours": vals.notna().sum(axis=1).astype("int16"),
        }
    )
    out = out.drop_duplicates(subset=["Date", "Values_code"], keep="last")
    return out.sort_values(["Date", "Values_code"]).reset_index(drop=True)


def build_resource_technology_map(api: pydataxm.ReadDB, force: bool = False) -> pd.DataFrame:
    """Construye el mapa completo recurso -> tecnología usando ListadoRecursos + ConsCombustibleMBTU."""
    if TECH_MAP_PATH.exists() and not force:
        cached = pd.read_csv(TECH_MAP_PATH, encoding="utf-8")
        if not cached.empty:
            return cached

    print("Construyendo mapa de tecnología de recursos (ListadoRecursos + ConsCombustibleMBTU)...", flush=True)
    lr = _request_with_retry(
        api, "ListadoRecursos", "Sistema", dt.date(2025, 12, 1), dt.date(2025, 12, 5), retries=3
    )
    lr_path = RAW_XM_DIR / "ListadoRecursos_Sistema_2025.parquet"
    lr_path.parent.mkdir(parents=True, exist_ok=True)
    lr.to_parquet(lr_path, index=False)

    records: dict[str, dict[str, str]] = {}
    for _, row in lr.iterrows():
        code = str(row.get("Values_Code", "")).strip()
        if not code:
            continue
        records[code] = {
            "Values_code": code,
            "Values_Name": str(row.get("Values_Name", "")).strip(),
            "Values_Type": str(row.get("Values_Type", "")).strip().upper(),
            "Values_EnerSource": str(row.get("Values_EnerSource", "")).strip().upper(),
            "Values_Disp": str(row.get("Values_Disp", "")).strip().upper(),
            "Source": "ListadoRecursos",
        }

    # Muestras estacionales de ConsCombustibleMBTU (2005-2025) para capturar térmicas retiradas
    fuel_codes: set[str] = set()
    for year in range(2005, END_YEAR + 1):
        for month in (2, 9):
            try:
                cc = _request_with_retry(
                    api,
                    "ConsCombustibleMBTU",
                    "Recurso",
                    dt.date(year, month, 1),
                    dt.date(year, month, 3),
                    retries=2,
                )
                if not cc.empty:
                    cc = _clean_numeric_columns(cc)
                    hcols = [c for c in cc.columns if c.startswith("Values_Hour")]
                    pos_mask = cc[hcols].sum(axis=1) > 0
                    codes = cc.loc[pos_mask, "Values_code"].astype(str).str.strip().unique()
                    fuel_codes.update(codes)
            except Exception:
                continue

    for code in sorted(fuel_codes):
        if code not in records:
            records[code] = {
                "Values_code": code,
                "Values_Name": f"HISTORICAL_THERMAL_{code}",
                "Values_Type": "TERMICA",
                "Values_EnerSource": "COMBUSTIBLE_HIST",
                "Values_Disp": "DESCONOCIDO",
                "Source": "ConsCombustibleMBTU",
            }

    for code in sorted(HISTORICAL_THERMAL_CODES):
        if code not in records:
            records[code] = {
                "Values_code": code,
                "Values_Name": f"HISTORICAL_THERMAL_{code}",
                "Values_Type": "TERMICA",
                "Values_EnerSource": "COMBUSTIBLE_HIST",
                "Values_Disp": "DESCONOCIDO",
                "Source": "HistoricalThermalCode",
            }

    tech_df = pd.DataFrame(list(records.values())).sort_values("Values_code").reset_index(drop=True)
    tech_df.to_csv(TECH_MAP_PATH, index=False, encoding="utf-8")
    print(f"Mapa de recursos guardado ({len(tech_df)} códigos; térmicas={int((tech_df['Values_Type']=='TERMICA').sum())}).", flush=True)
    return tech_df


def download_all_xm(force: bool = False) -> None:
    """Descarga y cachea todas las series necesarias de XM para 2000-2025."""
    RAW_XM_DIR.mkdir(parents=True, exist_ok=True)
    api = pydataxm.ReadDB()

    build_resource_technology_map(api, force=force)

    # 1. Métricas de Sistema
    for metric_id, entity, min_y, max_y in SYSTEM_METRICS:
        out_dir = RAW_XM_DIR / f"{metric_id}_{entity}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Sistema] Descargando {metric_id} ({min_y}-{max_y})...", flush=True)
        for year in range(min_y, max_y + 1):
            cache_file = out_dir / f"{year}.parquet"
            if cache_file.exists() and not force:
                continue
            df = fetch_year_robust(api, metric_id, entity, year)
            if not df.empty:
                df = _deduplicate_xm(_clean_numeric_columns(df))
                df.to_parquet(cache_file, index=False)
                print(f"  {metric_id} {year}: {len(df)} filas", flush=True)
            else:
                print(f"  {metric_id} {year}: 0 filas (sin cobertura)", flush=True)

    # 2. Métricas por Recurso (pre-agregadas diariamente por planta para eficiencia)
    for metric_id, entity, min_y, max_y in RESOURCE_METRICS:
        mode = "sum" if metric_id == "Gene" else "mean"
        out_dir = RAW_XM_DIR / f"{metric_id}_{entity}_daily"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Recurso] Descargando y compactando {metric_id} ({min_y}-{max_y})...", flush=True)
        for year in range(min_y, max_y + 1):
            cache_file = out_dir / f"{year}.parquet"
            if cache_file.exists() and not force:
                continue
            df = fetch_year_robust(api, metric_id, entity, year)
            if not df.empty:
                compact = _compact_resource_hourly(df, mode=mode)
                compact.to_parquet(cache_file, index=False)
                print(f"  {metric_id} {year}: {len(compact)} filas diarias-recurso", flush=True)
            else:
                print(f"  {metric_id} {year}: 0 filas", flush=True)

    print("Descarga completa de XM finalizada.", flush=True)


if __name__ == "__main__":
    download_all_xm()
