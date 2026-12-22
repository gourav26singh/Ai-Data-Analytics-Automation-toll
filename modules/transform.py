"""Safe, replayable ETL & transformation pipeline, star-schema modeling, and multi-format export."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class TransformStep(BaseModel):
    """A single declarative, replayable transformation step (no arbitrary code execution)."""

    id: str
    operation: Literal[
        "derived_arithmetic",
        "extract_date_part",
        "filter_rows",
        "aggregate",
    ]
    params: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    approved: bool = True


def apply_transform_step(df: pd.DataFrame, step: TransformStep) -> pd.DataFrame:
    """Apply one validated TransformStep to a copy of df."""
    if not step.approved:
        return df

    out = df.copy()
    p = step.params

    if step.operation == "derived_arithmetic":
        new_col = str(p["new_column"]).strip()
        left = p["left_column"]
        right = p["right_column"]
        op = p["operator"]
        if left not in out.columns:
            raise ValueError(f"Column '{left}' not found.")

        left_vals = pd.to_numeric(out[left], errors="coerce")
        if isinstance(right, (int, float)):
            right_vals = float(right)
        else:
            if right not in out.columns:
                raise ValueError(f"Column '{right}' not found.")
            right_vals = pd.to_numeric(out[right], errors="coerce")

        if op == "add":
            out[new_col] = left_vals + right_vals
        elif op == "subtract":
            out[new_col] = left_vals - right_vals
        elif op == "multiply":
            out[new_col] = left_vals * right_vals
        elif op == "divide":
            denom = right_vals.replace(0, np.nan) if isinstance(right_vals, pd.Series) else (np.nan if right_vals == 0 else right_vals)
            out[new_col] = left_vals / denom
        else:
            raise ValueError(f"Unsupported arithmetic operator: {op}")
        return out

    if step.operation == "extract_date_part":
        src = p["source_column"]
        part = p["part"]
        new_col = str(p.get("new_column") or f"{src}_{part}")
        if src not in out.columns:
            raise ValueError(f"Column '{src}' not found.")
        dt = pd.to_datetime(out[src], errors="coerce", format="mixed")
        if part == "year":
            out[new_col] = dt.dt.year
        elif part == "month":
            out[new_col] = dt.dt.month
        elif part == "quarter":
            out[new_col] = dt.dt.quarter
        elif part == "day_of_week":
            out[new_col] = dt.dt.day_name()
        else:
            raise ValueError(f"Unsupported date part: {part}")
        return out

    if step.operation == "filter_rows":
        col = p["column"]
        op = p["operator"]
        val = p["value"]
        if col not in out.columns:
            raise ValueError(f"Column '{col}' not found.")
        s = out[col]
        if op == "==":
            mask = s == val
        elif op == "!=":
            mask = s != val
        elif op == ">":
            mask = pd.to_numeric(s, errors="coerce") > float(val)
        elif op == ">=":
            mask = pd.to_numeric(s, errors="coerce") >= float(val)
        elif op == "<":
            mask = pd.to_numeric(s, errors="coerce") < float(val)
        elif op == "<=":
            mask = pd.to_numeric(s, errors="coerce") <= float(val)
        elif op == "contains":
            mask = s.astype(str).str.contains(str(val), case=False, na=False)
        else:
            raise ValueError(f"Unsupported filter operator: {op}")
        return out[mask].reset_index(drop=True)

    if step.operation == "aggregate":
        group_cols = list(p["group_by"])
        metric_col = p["metric_column"]
        agg_func = p.get("agg_func", "sum")
        if agg_func not in {"sum", "mean", "median", "count", "min", "max"}:
            raise ValueError(f"Unsupported aggregation: {agg_func}")
        for c in group_cols + [metric_col]:
            if c not in out.columns:
                raise ValueError(f"Column '{c}' not found.")
        if agg_func == "count":
            return out.groupby(group_cols, dropna=False)[metric_col].count().reset_index(name=f"{metric_col}_count")
        return getattr(out.groupby(group_cols, dropna=False)[metric_col], agg_func)().reset_index()

    raise ValueError(f"Unsupported transform operation: {step.operation}")


def apply_transform_pipeline(
    df: pd.DataFrame,
    steps: list[TransformStep],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all approved TransformSteps on a copy of df and return (transformed_df, log)."""
    current = df.copy()
    executed: list[dict[str, Any]] = []
    for step in steps:
        if not step.approved:
            continue
        rows_before = int(len(current))
        current = apply_transform_step(current, step)
        executed.append(
            {
                **step.model_dump(),
                "rows_before": rows_before,
                "rows_after": int(len(current)),
            }
        )

    log = {
        "rows_before": int(len(df)),
        "rows_after": int(len(current)),
        "columns_after": int(current.shape[1]),
        "executed_steps": executed,
        "replayable_pipeline": [s.model_dump() for s in steps],
    }
    return current, log


def replay_transform_pipeline(
    new_df: pd.DataFrame,
    saved_pipeline: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay a saved JSON transform pipeline on a new DataFrame."""
    steps = [TransformStep.model_validate(item) for item in saved_pipeline]
    return apply_transform_pipeline(new_df, steps)


def build_star_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Build a lightweight fact + dimension star schema from df."""
    fact = df.copy()
    dimensions: dict[str, pd.DataFrame] = {}
    relationships: list[dict[str, str]] = []

    numeric_cols = fact.select_dtypes(include="number").columns.tolist()
    datetime_cols = fact.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    # Build dimension tables for low/medium cardinality categorical columns
    for col in list(fact.columns):
        if col in numeric_cols or col in datetime_cols:
            continue
        nunique = int(fact[col].nunique(dropna=True))
        if 2 <= nunique <= min(50, max(2, len(fact) // 2)):
            dim_name = f"dim_{col}"
            key_col = f"{col}_key"
            unique_vals = pd.Series(fact[col].dropna().unique(), name=col).sort_values().reset_index(drop=True)
            dim_df = pd.DataFrame({key_col: range(1, len(unique_vals) + 1), col: unique_vals})
            dimensions[dim_name] = dim_df

            mapping = dict(zip(dim_df[col], dim_df[key_col]))
            fact[key_col] = fact[col].map(mapping)
            relationships.append(
                {
                    "fact_table": "fact_main",
                    "fact_column": key_col,
                    "dim_table": dim_name,
                    "dim_column": key_col,
                    "cardinality": "many-to-one",
                }
            )

    # Build a calendar dimension if a datetime column exists
    if datetime_cols:
        dt_col = datetime_cols[0]
        dt_series = pd.to_datetime(fact[dt_col], errors="coerce").dropna().dt.normalize().drop_duplicates().sort_values()
        if not dt_series.empty:
            dim_date = pd.DataFrame(
                {
                    "date_key": dt_series.dt.strftime("%Y%m%d").astype(int),
                    "date": dt_series,
                    "year": dt_series.dt.year,
                    "quarter": dt_series.dt.quarter,
                    "month": dt_series.dt.month,
                    "month_name": dt_series.dt.month_name(),
                    "day_of_week": dt_series.dt.day_name(),
                }
            ).reset_index(drop=True)
            dimensions["dim_date"] = dim_date
            fact["date_key"] = pd.to_datetime(fact[dt_col], errors="coerce").dt.strftime("%Y%m%d")
            fact["date_key"] = pd.to_numeric(fact["date_key"], errors="coerce").astype("Int64")
            relationships.append(
                {
                    "fact_table": "fact_main",
                    "fact_column": "date_key",
                    "dim_table": "dim_date",
                    "dim_column": "date_key",
                    "cardinality": "many-to-one",
                }
            )

    return {
        "fact_main": fact,
        "dimensions": dimensions,
        "relationships": relationships,
    }


def export_to_excel_bytes(tables: dict[str, pd.DataFrame]) -> bytes:
    """Export one or more DataFrames to an in-memory Excel workbook."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in tables.items():
            sheet_name = str(name)[:31]
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    buf.seek(0)
    return buf.getvalue()


def export_to_sqlite(df: pd.DataFrame, db_path: str | Path, table_name: str = "transformed_data") -> str:
    """Export a DataFrame to a SQLite table."""
    safe_table = "".join(c if c.isalnum() or c == "_" else "_" for c in table_name).strip("_") or "transformed_data"
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        df.to_sql(safe_table, conn, if_exists="replace", index=False)
    return safe_table
