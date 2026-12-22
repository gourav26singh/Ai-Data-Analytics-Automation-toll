"""Domain-agnostic dataset profiling, anomaly detection, quality scoring, and plain-language summary."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from modules.clean import is_text_series
from modules.llm import (
    LLMError,
    _is_pii_column,
    build_full_dataset_summary,
    get_llm_client,
    is_llm_available,
)

_DATE_HINT = re.compile(
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)",
    re.IGNORECASE,
)


def _detect_inconsistent_categories(series: pd.Series) -> list[list[str]]:
    """Find distinct raw string values that normalize to the same trimmed lowercase key."""
    non_null = series.dropna().astype(str)
    if non_null.empty or non_null.nunique() > 100:
        return []

    groups: dict[str, set[str]] = defaultdict(set)
    for val in non_null.unique():
        key = val.strip().lower()
        if key:
            groups[key].add(val)

    return [sorted(variants) for variants in groups.values() if len(variants) > 1]


def _detect_date_candidates(series: pd.Series) -> tuple[bool, int]:
    """Return (is_date_like, invalid_non_null_count) for a text series."""
    if not is_text_series(series):
        return False, 0

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return False, 0

    sample = non_null.head(300)
    hint_ratio = float(sample.map(lambda v: bool(_DATE_HINT.search(v))).mean())
    if hint_ratio < 0.5:
        return False, 0

    parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
    if float(parsed_sample.notna().mean()) < 0.5:
        return False, 0

    parsed_all = pd.to_datetime(non_null, errors="coerce", format="mixed")
    invalid_count = int(parsed_all.isna().sum())
    return True, invalid_count


def _iqr_outliers(series: pd.Series) -> tuple[int, dict[str, float] | None]:
    """Compute IQR-based outlier count and bounds for a numeric series."""
    non_null = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(non_null) < 4:
        return 0, None

    q1 = float(non_null.quantile(0.25))
    q3 = float(non_null.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return 0, {"iqr_low": q1, "iqr_high": q3}

    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    count = int(((non_null < low) | (non_null > high)).sum())
    return count, {"iqr_low": round(low, 4), "iqr_high": round(high, 4)}


def _infer_role_and_meaning(col: str, series: pd.Series, total_rows: int, is_date_like: bool) -> tuple[str, str]:
    """Infer a domain-agnostic semantic role and plain-language meaning for a column."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean", "True/False flag or binary indicator"

    if pd.api.types.is_datetime64_any_dtype(series) or is_date_like:
        return "datetime", "Timestamp or calendar date used for time-trend analysis"

    if _is_pii_column(col):
        if "email" in col.lower() or "mail" in col.lower():
            return "identifier_pii", "Personal email address (masked for LLM)"
        if "phone" in col.lower() or "mobile" in col.lower() or "tel" in col.lower():
            return "identifier_pii", "Phone number (masked for LLM)"
        if "name" in col.lower():
            return "identifier_pii", "Person or entity name (masked for LLM)"
        return "identifier_pii", "Unique record or entity identifier (masked for LLM)"

    if pd.api.types.is_numeric_dtype(series):
        nunique = int(series.nunique(dropna=True))
        if total_rows > 0 and nunique == total_rows and pd.api.types.is_integer_dtype(series):
            return "identifier", "Sequential or unique numeric identifier"
        if nunique <= 15 and pd.api.types.is_integer_dtype(series):
            return "numeric_discrete", "Discrete numeric count, rating, or code"
        return "numeric_continuous", "Quantitative metric suitable for aggregation and KPIs"

    nunique = int(series.nunique(dropna=True))
    if total_rows > 0 and (nunique <= 30 or (nunique / max(total_rows, 1)) < 0.35):
        return "categorical", "Grouping or segment dimension"

    return "text", "High-cardinality text or free-form label"


def _deterministic_plain_summary(profile: dict[str, Any]) -> str:
    """Build a clear plain-language description of the dataset without requiring an API key."""
    rows = profile["rows"]
    cols = profile["columns"]
    roles = defaultdict(list)
    for cp in profile["column_profiles"]:
        roles[cp["inferred_role"]].append(cp["column"])

    parts = [f"This dataset contains **{rows:,} rows** and **{cols:,} columns**."]

    if roles["numeric_continuous"] or roles["numeric_discrete"]:
        nums = (roles["numeric_continuous"] + roles["numeric_discrete"])[:5]
        parts.append(f"Key quantitative metrics include `{', '.join(nums)}`.")

    if roles["categorical"]:
        cats = roles["categorical"][:5]
        parts.append(f"Records can be segmented by `{', '.join(cats)}`.")

    if roles["datetime"]:
        parts.append(f"Time-based analysis is supported via `{', '.join(roles['datetime'][:3])}`.")

    issues = []
    if profile["missing_cells"] > 0:
        issues.append(f"{profile['missing_cells']:,} missing cells ({profile['missing_pct']}%)")
    if profile["duplicate_rows"] > 0:
        issues.append(f"{profile['duplicate_rows']:,} duplicate rows")
    if profile["total_outliers"] > 0:
        issues.append(f"{profile['total_outliers']:,} statistical outliers")
    if profile["total_invalid_dates"] > 0:
        issues.append(f"{profile['total_invalid_dates']:,} invalid date entries")
    if profile["inconsistent_category_columns"] > 0:
        issues.append(f"{profile['inconsistent_category_columns']} column(s) with inconsistent category casing/whitespace")

    if issues:
        parts.append("Data quality checks flagged: " + ", ".join(issues) + ".")
    else:
        parts.append("No major structural quality issues were detected.")

    parts.append(f"Overall data quality score: **{profile['quality_score']}/100**.")
    return " ".join(parts)


def _llm_plain_summary(df: pd.DataFrame, profile: dict[str, Any]) -> str:
    """Use the LLM with full-dataset aggregates and masked sample to explain what the data is about."""
    if not is_llm_available():
        return _deterministic_plain_summary(profile)

    try:
        summary = build_full_dataset_summary(df, sample_rows=5)
        prompt = (
            "You are a senior data analyst. Based ONLY on this schema, full-dataset aggregates, "
            "and masked sample, explain in 3-4 plain-language sentences what this dataset appears to be about, "
            "what entities/events it tracks, and its main quality caveats.\n\n"
            f"Summary:\n{json.dumps(summary, default=str)}\n"
            f"Quality score: {profile['quality_score']}/100"
        )
        return get_llm_client().call_text(prompt)
    except LLMError:
        return _deterministic_plain_summary(profile)
    except Exception:
        return _deterministic_plain_summary(profile)


def profile_dataset(df: pd.DataFrame, include_llm_summary: bool = True) -> dict[str, Any]:
    """Compute a comprehensive, domain-agnostic profile and quality score for df."""
    total_rows = int(len(df))
    total_cols = int(df.shape[1])
    total_cells = max(total_rows * total_cols, 1)
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round((missing_cells / total_cells) * 100, 2)
    duplicate_rows = int(df.duplicated().sum()) if total_rows > 0 else 0
    duplicate_pct = round((duplicate_rows / max(total_rows, 1)) * 100, 2)

    column_profiles: list[dict[str, Any]] = []
    total_outliers = 0
    total_invalid_dates = 0
    inconsistent_cat_cols = 0

    for col in df.columns:
        series = df[col]
        col_missing = int(series.isna().sum())
        col_missing_pct = round((col_missing / max(total_rows, 1)) * 100, 2)
        unique_count = int(series.nunique(dropna=True))

        is_date_like, invalid_dates = _detect_date_candidates(series)
        total_invalid_dates += invalid_dates

        role, meaning = _infer_role_and_meaning(str(col), series, total_rows, is_date_like)

        outlier_count = 0
        outlier_bounds = None
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            outlier_count, outlier_bounds = _iqr_outliers(series)
            total_outliers += outlier_count

        inconsistent_variants: list[list[str]] = []
        if is_text_series(series) and not is_date_like and not _is_pii_column(str(col)):
            inconsistent_variants = _detect_inconsistent_categories(series)
            if inconsistent_variants:
                inconsistent_cat_cols += 1

        column_profiles.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "inferred_role": role,
                "meaning": meaning,
                "missing_count": col_missing,
                "missing_pct": col_missing_pct,
                "unique_count": unique_count,
                "outlier_count": outlier_count,
                "outlier_bounds": outlier_bounds,
                "inconsistent_categories": inconsistent_variants,
                "invalid_dates_count": invalid_dates,
            }
        )

    # Quality score (0-100)
    completeness_penalty = min(40.0, missing_pct * 1.2)
    uniqueness_penalty = min(20.0, duplicate_pct * 1.0)
    validity_penalty = min(20.0, (total_invalid_dates / max(total_rows, 1)) * 100.0)
    consistency_penalty = min(10.0, inconsistent_cat_cols * 3.0)
    outlier_penalty = min(10.0, (total_outliers / max(total_cells, 1)) * 100.0)

    quality_score = round(
        max(0.0, 100.0 - completeness_penalty - uniqueness_penalty - validity_penalty - consistency_penalty - outlier_penalty),
        1,
    )

    profile: dict[str, Any] = {
        "rows": total_rows,
        "columns": total_cols,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": duplicate_pct,
        "total_outliers": total_outliers,
        "total_invalid_dates": total_invalid_dates,
        "inconsistent_category_columns": inconsistent_cat_cols,
        "quality_score": quality_score,
        "column_profiles": column_profiles,
    }

    profile["plain_language_summary"] = (
        _llm_plain_summary(df, profile) if include_llm_summary else _deterministic_plain_summary(profile)
    )
    return profile
