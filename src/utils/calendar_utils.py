"""Utilidades de calendario quincenal (24 quincenas/año) y conciliación mensual exacta."""

from __future__ import annotations

import calendar
import pandas as pd


def assign_quincena_period(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """Asigna cada fecha a su quincena calendario (Q1: días 1-15, Q2: días 16-fin de mes).

    Parameters
    ----------
    dates:
        Serie o índice de fechas convertibles a ``datetime64[ns]``.

    Returns
    -------
    pd.DataFrame
        DataFrame con columnas ``date``, ``period_id`` (``YYYY-MM-Q1`` / ``YYYY-MM-Q2``),
        ``date_start``, ``date_end`` y ``days_in_period``.
    """
    dt = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    if dt.isna().any():
        raise ValueError("Existen fechas nulas al asignar periodos quincenales.")

    years = dt.dt.year
    months = dt.dt.month
    days = dt.dt.day
    is_q1 = days <= 15

    q_label = is_q1.map({True: "Q1", False: "Q2"})
    period_id = [f"{y:04d}-{m:02d}-{q}" for y, m, q in zip(years, months, q_label)]

    last_days = [calendar.monthrange(int(y), int(m))[1] for y, m in zip(years, months)]
    date_start = pd.to_datetime(
        [f"{y:04d}-{m:02d}-{1 if q1 else 16:02d}" for y, m, q1 in zip(years, months, is_q1)]
    )
    date_end = pd.to_datetime(
        [
            f"{y:04d}-{m:02d}-{15 if q1 else ld:02d}"
            for y, m, q1, ld in zip(years, months, is_q1, last_days)
        ]
    )
    days_in_period = (date_end - date_start).days + 1

    return pd.DataFrame(
        {
            "date": dt,
            "period_id": period_id,
            "date_start": date_start,
            "date_end": date_end,
            "days_in_period": days_in_period.astype(int),
        }
    )


def build_quincenal_calendar(start_year: int, end_year: int) -> pd.DataFrame:
    """Construye la grilla completa de quincenas calendario entre ``start_year`` y ``end_year``."""
    rows: list[dict[str, object]] = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            last_day = calendar.monthrange(year, month)[1]
            rows.append(
                {
                    "period_id": f"{year:04d}-{month:02d}-Q1",
                    "date_start": pd.Timestamp(year=year, month=month, day=1),
                    "date_end": pd.Timestamp(year=year, month=month, day=15),
                    "days_in_period": 15,
                    "year": year,
                    "month": month,
                    "quincena_num": (month - 1) * 2 + 1,
                }
            )
            rows.append(
                {
                    "period_id": f"{year:04d}-{month:02d}-Q2",
                    "date_start": pd.Timestamp(year=year, month=month, day=16),
                    "date_end": pd.Timestamp(year=year, month=month, day=last_day),
                    "days_in_period": last_day - 15,
                    "year": year,
                    "month": month,
                    "quincena_num": (month - 1) * 2 + 2,
                }
            )
    return pd.DataFrame(rows)


def aggregate_quincenal_to_monthly(
    df: pd.DataFrame,
    mean_cols: list[str],
    sum_cols: list[str] | None = None,
    max_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Agrega una tabla quincenal a frecuencia mensual con conciliación ponderada exacta.

    Las columnas en ``mean_cols`` se promedian ponderando por ``days_in_period``;
    las de ``sum_cols`` se suman y las de ``max_cols`` toman el máximo del mes.
    """
    required = {"period_id", "days_in_period"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas obligatorias para agregación mensual: {sorted(missing)}")

    sum_cols = sum_cols or []
    max_cols = max_cols or []

    work = df.copy()
    work["month_id"] = work["period_id"].str.slice(0, 7)

    records: list[dict[str, object]] = []
    for month_id, grp in work.groupby("month_id", sort=True):
        weights = grp["days_in_period"].astype(float)
        total_days = float(weights.sum())
        row: dict[str, object] = {
            "month_id": month_id,
            "days_in_month": int(total_days),
            "quincenas_count": int(len(grp)),
        }
        if "date_start" in grp.columns:
            row["date_start"] = grp["date_start"].min()
        if "date_end" in grp.columns:
            row["date_end"] = grp["date_end"].max()

        for col in mean_cols:
            if col in grp.columns:
                valid = grp[col].notna()
                if valid.any():
                    w_valid = weights[valid]
                    row[col] = float((grp.loc[valid, col] * w_valid).sum() / w_valid.sum())
                else:
                    row[col] = float("nan")

        for col in sum_cols:
            if col in grp.columns:
                row[col] = float(grp[col].sum(min_count=1))

        for col in max_cols:
            if col in grp.columns:
                row[col] = float(grp[col].max())

        records.append(row)

    return pd.DataFrame(records).sort_values("month_id").reset_index(drop=True)
