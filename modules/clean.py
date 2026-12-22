"""Domain-agnostic, pandas 2.x/3.0-safe data cleaning with approval-gated plans and replayable logging."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel


_DATE_VALUE_HINT = re.compile(
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)",
    re.IGNORECASE,
)


class CleaningStep(BaseModel):
    """A single proposed, user-approvable, replayable cleaning step."""

    id: str
    action: Literal[
        "normalize_columns",
        "remove_duplicates",
        "trim_text",
        "standardize_categories",
        "parse_datetime",
        "fill_missing_numeric",
        "fill_missing_text",
        "flag_outliers",
    ]
    column: str
    method: str
    reason: str
    rows_affected: int
    approved: bool = True


def is_text_series(series: pd.Series) -> bool:
    """Return True for object/string/StringDtype columns (compatible with pandas 2.x and 3.0)."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    return bool(
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _looks_like_datetime_series(series: pd.Series, min_parse_ratio: float = 0.8) -> bool:
    """Check actual values rather than column name to decide if a text series holds dates."""
    if not is_text_series(series):
        return False

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return False

    sample = non_null.head(200)
    hint_ratio = sample.map(lambda v: bool(_DATE_VALUE_HINT.search(v))).mean()
    if hint_ratio < min_parse_ratio:
        return False

    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= min_parse_ratio


def _normalize_col_name(col: str) -> str:
    return re.sub(r"\s+", "_", str(col).strip().lower())


def propose_cleaning_plan(
    df: pd.DataFrame,
    profile: dict[str, Any],
    brief: Any | None = None,
) -> list[CleaningStep]:
    """Propose a justified, column-level cleaning plan from the dataset profile and brief."""
    steps: list[CleaningStep] = []
    step_idx = 1

    # 1. Column name normalization
    dirty_cols = [c for c in df.columns if str(c) != _normalize_col_name(str(c))]
    if dirty_cols:
        steps.append(
            CleaningStep(
                id=f"step_{step_idx}",
                action="normalize_columns",
                column="__all__",
                method="snake_case",
                reason=f"Standardize {len(dirty_cols)} column name(s) to lowercase snake_case for reliable querying.",
                rows_affected=int(len(df)),
                approved=True,
            )
        )
        step_idx += 1

    # 2. Duplicate rows
    dup_count = int(profile.get("duplicate_rows", 0))
    if dup_count > 0:
        steps.append(
            CleaningStep(
                id=f"step_{step_idx}",
                action="remove_duplicates",
                column="__all__",
                method="drop_exact_duplicates",
                reason=f"Found {dup_count} exact duplicate row(s) that would distort counts and sums.",
                rows_affected=dup_count,
                approved=True,
            )
        )
        step_idx += 1

    col_profile_map = {cp["column"]: cp for cp in profile.get("column_profiles", [])}

    for col in df.columns:
        col_str = str(col)
        series = df[col]
        cp = col_profile_map.get(col_str, {})
        role = cp.get("inferred_role", "")

        # 3. Trim whitespace on text columns
        if is_text_series(series):
            non_null = series.dropna().astype(str)
            ws_count = int((non_null != non_null.str.strip()).sum())
            if ws_count > 0:
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="trim_text",
                        column=col_str,
                        method="strip_whitespace",
                        reason=f"Remove leading/trailing whitespace on {ws_count} value(s) in '{col_str}'.",
                        rows_affected=ws_count,
                        approved=True,
                    )
                )
                step_idx += 1

        # 4. Standardize inconsistent categories
        inconsistent = cp.get("inconsistent_categories", [])
        if inconsistent:
            affected = sum(
                int(series.dropna().astype(str).isin(group).sum()) for group in inconsistent
            )
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="standardize_categories",
                    column=col_str,
                    method="canonical_case",
                    reason=f"Merge {len(inconsistent)} case/whitespace variant group(s) without discarding valid labels.",
                    rows_affected=affected,
                    approved=True,
                )
            )
            step_idx += 1

        # 5. Parse genuine datetime columns
        if role == "datetime" and not pd.api.types.is_datetime64_any_dtype(series):
            valid_count = int(series.dropna().shape[0]) - int(cp.get("invalid_dates_count", 0))
            invalid_count = int(cp.get("invalid_dates_count", 0))
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="parse_datetime",
                    column=col_str,
                    method="coerce_nat",
                    reason=(
                        f"Parse '{col_str}' as datetime ({valid_count} valid; "
                        f"{invalid_count} invalid entry/entries coerced to NaT)."
                    ),
                    rows_affected=int(series.dropna().shape[0]),
                    approved=True,
                )
            )
            step_idx += 1
            continue

        # 6. Missing values
        missing_count = int(series.isna().sum())
        if missing_count > 0:
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                outliers = int(cp.get("outlier_count", 0))
                method = "median" if outliers > 0 else "mean"
                why = (
                    f"Use median because '{col_str}' has {outliers} outlier(s) that would skew the mean."
                    if outliers > 0
                    else f"Use mean because '{col_str}' has no detected IQR outliers."
                )
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="fill_missing_numeric",
                        column=col_str,
                        method=method,
                        reason=why,
                        rows_affected=missing_count,
                        approved=True,
                    )
                )
                step_idx += 1
            elif is_text_series(series):
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="fill_missing_text",
                        column=col_str,
                        method="unknown",
                        reason=f"Fill {missing_count} missing text value(s) with 'Unknown' to preserve record count without guessing.",
                        rows_affected=missing_count,
                        approved=True,
                    )
                )
                step_idx += 1

        # 7. Flag outliers (never delete by default)
        outlier_count = int(cp.get("outlier_count", 0))
        if outlier_count > 0 and role != "identifier":
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="flag_outliers",
                    column=col_str,
                    method="iqr_flag",
                    reason=f"Flag {outlier_count} IQR outlier(s) in '{col_str}_is_outlier' instead of deleting rows.",
                    rows_affected=outlier_count,
                    approved=True,
                )
            )
            step_idx += 1

    return steps


def _resolve_col(df: pd.DataFrame, col: str, normalized_map: dict[str, str]) -> str | None:
    if col in df.columns:
        return col
    mapped = normalized_map.get(col)
    if mapped and mapped in df.columns:
        return mapped
    norm = _normalize_col_name(col)
    if norm in df.columns:
        return norm
    return None


def apply_cleaning_plan(
    df: pd.DataFrame,
    steps: list[CleaningStep],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply only approved CleaningStep items to a copy of df and return (cleaned_df, log)."""
    cleaned = df.copy()
    rows_before = int(len(cleaned))
    missing_before = int(cleaned.isna().sum().sum())
    duplicates_before = int(cleaned.duplicated().sum())

    normalized_map = {str(c): _normalize_col_name(str(c)) for c in cleaned.columns}
    executed_steps: list[dict[str, Any]] = []
    skipped_steps: list[dict[str, Any]] = []
    outliers_flagged = 0

    for step in steps:
        if not step.approved:
            skipped_steps.append(step.model_dump())
            continue

        if step.action == "normalize_columns":
            cleaned.columns = pd.Index([_normalize_col_name(str(c)) for c in cleaned.columns])
            executed_steps.append({**step.model_dump(), "actual_rows_affected": int(len(cleaned))})
            continue

        if step.action == "remove_duplicates":
            before = len(cleaned)
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            executed_steps.append({**step.model_dump(), "actual_rows_affected": int(before - len(cleaned))})
            continue

        target_col = _resolve_col(cleaned, step.column, normalized_map)
        if not target_col:
            skipped_steps.append({**step.model_dump(), "skip_reason": f"Column '{step.column}' not found"})
            continue

        if step.action == "trim_text":
            s = cleaned[target_col]
            if isinstance(s.dtype, pd.CategoricalDtype):
                s = s.astype("string")
            cleaned[target_col] = s.where(s.isna(), s.astype(str).str.strip()).replace(
                {"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA}
            )
            executed_steps.append(step.model_dump())

        elif step.action == "standardize_categories":
            s = cleaned[target_col]
            non_null = s.dropna().astype(str)
            # Pick most frequent trimmed form per lowercase key (preserves "Male", "F", etc. if distinct, or merges "electronics"/"ELECTRONICS")
            canonical: dict[str, str] = {}
            counts = non_null.str.strip().value_counts()
            for val in counts.index:
                key = val.lower()
                if key not in canonical:
                    canonical[key] = val.title() if val.islower() or val.isupper() else val
            cleaned[target_col] = s.where(
                s.isna(),
                s.astype(str).map(lambda v: canonical.get(v.strip().lower(), v.strip())),
            )
            executed_steps.append(step.model_dump())

        elif step.action == "parse_datetime":
            parsed = pd.to_datetime(cleaned[target_col], errors="coerce", format="mixed")
            cleaned[target_col] = parsed
            executed_steps.append(step.model_dump())

        elif step.action == "fill_missing_numeric":
            cleaned[target_col] = cleaned[target_col].replace([np.inf, -np.inf], np.nan)
            if step.method == "mean":
                fill_val = cleaned[target_col].mean()
            elif step.method == "zero":
                fill_val = 0
            elif step.method == "drop_rows":
                cleaned = cleaned.dropna(subset=[target_col]).reset_index(drop=True)
                executed_steps.append(step.model_dump())
                continue
            else:
                fill_val = cleaned[target_col].median()

            if pd.notna(fill_val):
                cleaned[target_col] = cleaned[target_col].fillna(fill_val)
            executed_steps.append(step.model_dump())

        elif step.action == "fill_missing_text":
            if step.method == "mode" and not cleaned[target_col].dropna().mode().empty:
                fill_val = cleaned[target_col].dropna().mode().iloc[0]
            elif step.method == "drop_rows":
                cleaned = cleaned.dropna(subset=[target_col]).reset_index(drop=True)
                executed_steps.append(step.model_dump())
                continue
            else:
                fill_val = "Unknown"
            cleaned[target_col] = cleaned[target_col].fillna(fill_val)
            executed_steps.append(step.model_dump())

        elif step.action == "flag_outliers":
            non_null = cleaned[target_col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(non_null) >= 4:
                q1, q3 = float(non_null.quantile(0.25)), float(non_null.quantile(0.75))
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                flag_col = f"{target_col}_is_outlier"
                cleaned[flag_col] = (cleaned[target_col] < low) | (cleaned[target_col] > high)
                outliers_flagged += int(cleaned[flag_col].sum())
            executed_steps.append(step.model_dump())

    report = {
        "rows_before": rows_before,
        "rows_after": int(len(cleaned)),
        "missing_before": missing_before,
        "missing_after": int(cleaned.isna().sum().sum()),
        "duplicates_before": duplicates_before,
        "duplicates_after": int(cleaned.duplicated().sum()),
        "outliers_flagged": outliers_flagged,
        "steps": executed_steps,
        "skipped_steps": skipped_steps,
        "replayable_plan": [s.model_dump() for s in steps],
    }
    return cleaned, report


def replay_cleaning_plan(
    new_df: pd.DataFrame,
    saved_plan: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay a previously approved cleaning plan on a new DataFrame."""
    steps = [CleaningStep.model_validate(item) for item in saved_plan]
    return apply_cleaning_plan(new_df, steps)


def clean_data(df: pd.DataFrame, remove_duplicates: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a copy of df safely without hard-coded domain rules, returning (cleaned_df, report)."""
    cleaned = df.copy()
    steps: list[dict[str, Any]] = []

    rows_before = int(len(cleaned))
    missing_before = int(cleaned.isna().sum().sum())
    duplicates_before = int(cleaned.duplicated().sum())

    cleaned.columns = (
        pd.Index([str(c) for c in cleaned.columns])
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    if remove_duplicates and duplicates_before > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        steps.append(
            {
                "step": "remove_duplicates",
                "column": "__all__",
                "reason": "Remove exact duplicate rows",
                "rows_affected": duplicates_before,
            }
        )

    for col in cleaned.columns:
        series = cleaned[col]

        if is_text_series(series):
            if isinstance(series.dtype, pd.CategoricalDtype):
                series = series.astype("string")

            stripped = series.where(series.isna(), series.astype(str).str.strip())
            stripped = stripped.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
            cleaned[col] = stripped

            if _looks_like_datetime_series(cleaned[col]):
                parsed = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
                invalid_count = int(cleaned[col].notna().sum() - parsed.notna().sum())
                cleaned[col] = parsed
                steps.append(
                    {
                        "step": "parse_datetime",
                        "column": col,
                        "reason": "Values match datetime format (>=80% valid dates)",
                        "rows_affected": int(parsed.notna().sum()),
                        "invalid_coerced_to_nat": invalid_count,
                    }
                )
                continue

            col_missing = int(cleaned[col].isna().sum())
            if col_missing > 0:
                cleaned[col] = cleaned[col].fillna("Unknown")
                steps.append(
                    {
                        "step": "fill_missing_text",
                        "column": col,
                        "reason": "Fill missing text values with 'Unknown' without altering valid categories",
                        "rows_affected": col_missing,
                    }
                )

        elif pd.api.types.is_numeric_dtype(series):
            cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)
            col_missing = int(cleaned[col].isna().sum())
            if col_missing > 0:
                median_val = cleaned[col].median()
                if pd.notna(median_val):
                    cleaned[col] = cleaned[col].fillna(median_val)
                    steps.append(
                        {
                            "step": "fill_missing_numeric_median",
                            "column": col,
                            "reason": "Fill missing numeric values with column median (outlier-robust)",
                            "rows_affected": col_missing,
                        }
                    )

    missing_after = int(cleaned.isna().sum().sum())
    duplicates_after = int(cleaned.duplicated().sum())

    report = {
        "rows_before": rows_before,
        "rows_after": int(len(cleaned)),
        "missing_before": missing_before,
        "missing_after": missing_after,
        "duplicates_before": duplicates_before,
        "duplicates_after": duplicates_after,
        "steps": steps,
    }

    return cleaned, report
