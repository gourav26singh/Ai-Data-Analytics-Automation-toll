"""Domain-agnostic, pandas 2.x/3.0-safe data cleaning with approval-gated plans and replayable logging."""

from __future__ import annotations

import io
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from modules.validation import MISSING_MARKERS, parse_flexible_number, validate_dataset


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
        "normalize_missing_markers",
        "standardize_categories",
        "parse_currency_percentage",
        "parse_numeric_values",
        "parse_datetime",
        "resolve_duplicate_pk",
        "fill_missing_numeric",
        "fill_missing_text",
        "flag_outliers",
        "manual_review_flag",
    ]
    column: str
    method: str
    reason: str
    rows_affected: int
    tier: Literal[
        "Category A: Safe Automatic",
        "Category B: Conditional",
        "Category C: Manual Review",
    ] = "Category A: Safe Automatic"
    confidence: Literal["High", "Medium", "Low"] = "High"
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


def _parse_currency_or_pct_series(series: pd.Series, sem_type: str) -> pd.Series:
    """Safely parse unambiguous currency ('₹50,000', '50K') or percentage ('45%') strings."""
    def _conv(val: Any) -> float | Any:
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if s.lower() in MISSING_MARKERS:
            return np.nan
        if sem_type == "Percentage" and s.endswith("%"):
            try:
                return float(s[:-1].strip())
            except ValueError:
                return np.nan
        cleaned_num = re.sub(r"[₹$€£¥,\s]|(?:USD|INR|EUR|GBP)$", "", s, flags=re.IGNORECASE)
        mult = 1.0
        if cleaned_num.lower().endswith("k"):
            mult = 1000.0
            cleaned_num = cleaned_num[:-1]
        elif cleaned_num.lower().endswith("m"):
            mult = 1_000_000.0
            cleaned_num = cleaned_num[:-1]
        try:
            return float(cleaned_num) * mult
        except ValueError:
            return np.nan

    return series.map(_conv)


def propose_cleaning_plan(
    df: pd.DataFrame,
    profile: dict[str, Any],
    brief: Any | None = None,
) -> list[CleaningStep]:
    """Propose a 3-tier, column-level cleaning plan from the dataset profile and brief."""
    if df.empty:
        return []

    steps: list[CleaningStep] = []
    step_idx = 1

    # 1. Column name normalization (Category A)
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
                tier="Category A: Safe Automatic",
                confidence="High",
                approved=True,
            )
        )
        step_idx += 1

    # 2. Exact duplicate rows (Category A)
    dup_count = int(profile.get("duplicate_rows", 0))
    if dup_count > 0:
        steps.append(
            CleaningStep(
                id=f"step_{step_idx}",
                action="remove_duplicates",
                column="__all__",
                method="drop_exact_duplicates",
                reason=f"Found {dup_count} exact duplicate row(s) across all columns.",
                rows_affected=dup_count,
                tier="Category A: Safe Automatic",
                confidence="High",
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
        sem_type = cp.get("semantic_type", "")

        # 3. Trim whitespace & normalize missing markers (Category A)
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
                        tier="Category A: Safe Automatic",
                        confidence="High",
                        approved=True,
                    )
                )
                step_idx += 1

            marker_count = int(non_null.str.strip().str.lower().isin(MISSING_MARKERS).sum())
            if marker_count > 0:
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="normalize_missing_markers",
                        column=col_str,
                        method="markers_to_na",
                        reason=f"Convert {marker_count} explicit missing marker(s) (e.g. 'N/A', 'NULL', '-') to null.",
                        rows_affected=marker_count,
                        tier="Category A: Safe Automatic",
                        confidence="High",
                        approved=True,
                    )
                )
                step_idx += 1

        # 4. Unambiguous Currency / Percentage / Word-Number strings -> numeric (Category A)
        will_parse_numeric = False
        if is_text_series(series) and sem_type in {"Integer", "Float", "Currency", "Percentage"}:
            non_null_cnt = int(series.dropna().shape[0])
            if non_null_cnt > 0:
                will_parse_numeric = True
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="parse_numeric_values",
                        column=col_str,
                        method=f"parse_{sem_type.lower()}",
                        reason=f"Convert {sem_type.lower()} / word-number / formatted numeric values in '{col_str}' to numbers.",
                        rows_affected=non_null_cnt,
                        tier="Category A: Safe Automatic",
                        confidence="High",
                        approved=True,
                    )
                )
                step_idx += 1

        # 5. Standardize inconsistent categories (Category A/B)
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
                    reason=f"Merge {len(inconsistent)} case/whitespace variant group(s) without discarding distinct meanings.",
                    rows_affected=affected,
                    tier="Category A: Safe Automatic",
                    confidence="High",
                    approved=True,
                )
            )
            step_idx += 1

        # 6. Ambiguous vs unambiguous datetime columns
        ambig_dates = int(cp.get("ambiguous_dates_count", 0))
        inferred_fmt = cp.get("inferred_date_format", "NONE")
        if ambig_dates > 0 or inferred_fmt == "AMBIGUOUS":
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="parse_datetime",
                    column=col_str,
                    method="manual_review",
                    reason=(
                        f"{max(ambig_dates, 1)} ambiguous DD/MM vs MM/DD date(s) in '{col_str}'. "
                        "Select 'parse_dmy' (DD/MM/YYYY) or 'parse_mdy' (MM/DD/YYYY) to convert, or leave unapproved."
                    ),
                    rows_affected=int(series.dropna().shape[0]),
                    tier="Category C: Manual Review",
                    confidence="Low",
                    approved=False,
                )
            )
            step_idx += 1
        elif role == "datetime" and not pd.api.types.is_datetime64_any_dtype(series):
            valid_count = int(series.dropna().shape[0]) - int(cp.get("invalid_dates_count", 0))
            invalid_count = int(cp.get("invalid_dates_count", 0))
            fmt_method = (
                "parse_dmy" if inferred_fmt == "DMY"
                else ("parse_mdy" if inferred_fmt == "MDY" else "coerce_nat")
            )
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="parse_datetime",
                    column=col_str,
                    method=fmt_method,
                    reason=(
                        f"Parse '{col_str}' as datetime using inferred format '{inferred_fmt}' "
                        f"({valid_count} valid; {invalid_count} invalid coerced to NaT)."
                    ),
                    rows_affected=int(series.dropna().shape[0]),
                    tier="Category A: Safe Automatic",
                    confidence="High",
                    approved=True,
                )
            )
            step_idx += 1
            continue

        # 7. Missing values (Category B — never auto-impute identifiers or critical currency without approval)
        missing_count = int(cp.get("missing_count", series.isna().sum()))
        if missing_count > 0:
            if sem_type == "Identifier" or role in {"identifier", "identifier_pii"}:
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="manual_review_flag",
                        column=col_str,
                        method="missing_identifier_review",
                        reason=f"{missing_count} missing identifier(s) in '{col_str}'; never fabricate IDs.",
                        rows_affected=missing_count,
                        tier="Category C: Manual Review",
                        confidence="High",
                        approved=False,
                    )
                )
                step_idx += 1
            elif will_parse_numeric or (pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)):
                outliers = int(cp.get("outlier_count", 0))
                method = "median" if outliers > 0 else "mean"
                is_critical = sem_type == "Currency"
                why = (
                    f"Use median because '{col_str}' has {outliers} outlier(s)."
                    if outliers > 0
                    else f"Use mean because '{col_str}' has no IQR outliers."
                )
                if is_critical:
                    why += " (Critical financial field — review before applying.)"
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="fill_missing_numeric",
                        column=col_str,
                        method=method,
                        reason=why,
                        rows_affected=missing_count,
                        tier="Category B: Conditional",
                        confidence="Medium",
                        approved=not is_critical,
                    )
                )
                step_idx += 1
            elif is_text_series(series) and role != "datetime" and sem_type not in {"Date", "Datetime"}:
                steps.append(
                    CleaningStep(
                        id=f"step_{step_idx}",
                        action="fill_missing_text",
                        column=col_str,
                        method="unknown",
                        reason=f"Fill {missing_count} missing text value(s) with 'Unknown' to preserve record count.",
                        rows_affected=missing_count,
                        tier="Category B: Conditional",
                        confidence="Medium",
                        approved=True,
                    )
                )
                step_idx += 1

        # 8. Flag outliers (Category C / Safe Flagging — never delete)
        outlier_count = int(cp.get("outlier_count", 0))
        if outlier_count > 0 and role not in {"identifier", "identifier_pii"} and sem_type != "Identifier":
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="flag_outliers",
                    column=col_str,
                    method="iqr_flag",
                    reason=f"Flag {outlier_count} IQR outlier(s) in '{col_str}_is_outlier' without deleting valid extremes.",
                    rows_affected=outlier_count,
                    tier="Category A: Safe Automatic",
                    confidence="High",
                    approved=True,
                )
            )
            step_idx += 1

    # 9. Surface business-rule / duplicate-identifier issues for Manual Review (Category C)
    val_before = profile.get("validation_before") or {}
    dup_details = (profile.get("duplicate_summary") or {}).get("pk_conflict_details", {})
    for issue in val_before.get("issues", []):
        itype = issue.get("issue_type")
        if itype == "duplicate_identifier":
            pk_col = str(issue.get("column"))
            det = dup_details.get(pk_col, {})
            conflicts = det.get("conflicting_rows", 0)
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="resolve_duplicate_pk",
                    column=pk_col,
                    method="manual_review" if conflicts > 0 else "remove_confirmed_exact",
                    reason=(
                        f"{issue.get('description')} ({conflicts} conflicting row(s)). "
                        "Choose 'keep_first', 'keep_latest', 'merge_non_null', 'remove_confirmed_exact', or leave for manual review."
                    ),
                    rows_affected=int(issue.get("count", 0)),
                    tier="Category C: Manual Review",
                    confidence="Medium" if conflicts == 0 else "Low",
                    approved=False,
                )
            )
            step_idx += 1
        elif itype in {"business_rule_violation", "cross_column_mismatch"}:
            steps.append(
                CleaningStep(
                    id=f"step_{step_idx}",
                    action="manual_review_flag",
                    column=str(issue.get("column", "__all__")),
                    method=str(itype),
                    reason=str(issue.get("description", "Requires manual review.")),
                    rows_affected=int(issue.get("count", 0)),
                    tier="Category C: Manual Review",
                    confidence="Low",
                    approved=False,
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


class StreamingAuditLogger:
    """Uncapped chunk-buffered audit logger streaming every modification to a temp JSONL file."""

    def __init__(self, chunk_size: int = 2000, in_memory_limit: int = 50_000) -> None:
        self._tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".jsonl", delete=False)
        self.path = Path(self._tmp.name)
        self._buffer: list[str] = []
        self._chunk_size = chunk_size
        self._in_memory_limit = in_memory_limit
        self.in_memory_entries: list[dict[str, Any]] = []
        self.total_entries = 0
        self.modified_row_ids: set[Any] = set()

    def log(self, entry: dict[str, Any]) -> None:
        self.total_entries += 1
        if entry.get("status") == "Successfully Corrected":
            self.modified_row_ids.add(entry.get("row_id"))
        if len(self.in_memory_entries) < self._in_memory_limit:
            self.in_memory_entries.append(entry)
        self._buffer.append(json.dumps(entry, default=str) + "\n")
        if len(self._buffer) >= self._chunk_size:
            self.flush()

    def log_diffs(
        self,
        before_series: pd.Series,
        after_series: pd.Series,
        row_ids: pd.Index,
        col_name: str,
        issue_type: str,
        action: str,
        reason: str,
        confidence: str,
    ) -> None:
        b_str = before_series.astype(str)
        a_str = after_series.astype(str)
        changed_mask = (before_series.isna() != after_series.isna()) | (b_str != a_str)
        changed_positions = np.flatnonzero(changed_mask.to_numpy())
        for pos in changed_positions:
            orig_v = before_series.iloc[pos]
            new_v = after_series.iloc[pos]
            rid = row_ids[pos]
            self.log(
                {
                    "row_id": int(rid) if str(rid).isdigit() else str(rid),
                    "column_name": col_name,
                    "original_value": None if pd.isna(orig_v) else str(orig_v),
                    "cleaned_value": None if pd.isna(new_v) else str(new_v),
                    "issue_type": issue_type,
                    "cleaning_action": action,
                    "reason": reason,
                    "confidence_level": confidence,
                    "status": "Successfully Corrected",
                }
            )

    def flush(self) -> None:
        if self._buffer and not self._tmp.closed:
            self._tmp.writelines(self._buffer)
            self._tmp.flush()
            self._buffer.clear()

    def close(self) -> None:
        self.flush()
        if not self._tmp.closed:
            self._tmp.close()


def load_full_audit_log(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Load every recorded audit entry (from JSONL stream if > in-memory limit)."""
    path_str = report.get("audit_log_path")
    if path_str and Path(path_str).exists():
        entries: list[dict[str, Any]] = []
        with open(path_str, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    entries.append(json.loads(line))
        return entries
    return list(report.get("audit_log", []))


def export_audit_log_csv(report: dict[str, Any]) -> bytes:
    """Export the complete uncapped audit log to CSV bytes."""
    entries = load_full_audit_log(report)
    df_audit = pd.DataFrame(entries)
    return df_audit.to_csv(index=False).encode("utf-8")


def export_audit_log_excel(report: dict[str, Any]) -> bytes:
    """Export the complete uncapped audit log to Excel (.xlsx) bytes."""
    entries = load_full_audit_log(report)
    df_audit = pd.DataFrame(entries)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_audit.to_excel(writer, sheet_name="Audit_Log", index=False)
    buf.seek(0)
    return buf.getvalue()


def apply_cleaning_plan(
    df: pd.DataFrame,
    steps: list[CleaningStep],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply only approved CleaningStep items to a copy of df, stream full audit log, and re-validate."""
    if df.empty:
        val_empty = validate_dataset(df)
        return df.copy(), {
            "rows_before": 0,
            "rows_after": 0,
            "rows_modified": 0,
            "rows_removed": 0,
            "missing_before": 0,
            "missing_after": 0,
            "duplicates_before": 0,
            "duplicates_after": 0,
            "outliers_flagged": 0,
            "original_quality_score": val_empty["quality_score"],
            "final_quality_score": val_empty["quality_score"],
            "validation_checks_passed_pct": val_empty["checks_passed_pct"],
            "issues_resolved_pct": 100.0,
            "is_100_percent_clean": False,
            "validation_after": val_empty,
            "manual_review_items": [],
            "unresolved_issues": val_empty["issues"],
            "audit_log": [],
            "audit_log_count": 0,
            "audit_log_path": None,
            "steps": [],
            "skipped_steps": [],
            "replayable_plan": [s.model_dump() for s in steps],
        }

    val_before = validate_dataset(df)
    cleaned = df.copy()
    orig_row_ids = cleaned.index.copy()
    rows_before = int(len(cleaned))
    missing_before = int(val_before.get("missing_total", cleaned.isna().sum().sum()))
    duplicates_before = int(cleaned.duplicated().sum())

    normalized_map = {str(c): _normalize_col_name(str(c)) for c in cleaned.columns}
    executed_steps: list[dict[str, Any]] = []
    skipped_steps: list[dict[str, Any]] = []
    manual_review_items: list[dict[str, Any]] = []
    logger = StreamingAuditLogger()
    outliers_flagged = 0

    try:
        for step in steps:
            if step.action == "manual_review_flag" or (
                step.tier == "Category C: Manual Review" and step.method == "manual_review"
            ):
                manual_review_items.append(step.model_dump())
                if not step.approved or step.method == "manual_review":
                    logger.log(
                        {
                            "row_id": "ALL",
                            "column_name": step.column,
                            "original_value": "-",
                            "cleaned_value": "-",
                            "issue_type": step.method,
                            "cleaning_action": "Manual Review Required",
                            "reason": step.reason,
                            "confidence_level": step.confidence,
                            "status": "Requires Manual Review",
                        }
                    )
                    skipped_steps.append(step.model_dump())
                    continue

            if not step.approved:
                skipped_steps.append(step.model_dump())
                continue

            if step.action == "normalize_columns":
                cleaned.columns = pd.Index([_normalize_col_name(str(c)) for c in cleaned.columns])
                executed_steps.append({**step.model_dump(), "actual_rows_affected": int(len(cleaned))})
                continue

            if step.action == "remove_duplicates":
                dup_mask = cleaned.duplicated(keep="first")
                removed_ids = orig_row_ids[dup_mask]
                for rid in removed_ids:
                    logger.log(
                        {
                            "row_id": int(rid) if str(rid).isdigit() else str(rid),
                            "column_name": "__all__",
                            "original_value": "Exact duplicate row",
                            "cleaned_value": "[REMOVED]",
                            "issue_type": "Exact Duplicate",
                            "cleaning_action": "Remove Duplicate Row",
                            "reason": step.reason,
                            "confidence_level": step.confidence,
                            "status": "Successfully Corrected",
                        }
                    )
                before = len(cleaned)
                cleaned = cleaned.loc[~dup_mask].reset_index(drop=True)
                orig_row_ids = orig_row_ids[~dup_mask]
                executed_steps.append({**step.model_dump(), "actual_rows_affected": int(before - len(cleaned))})
                continue

            target_col = _resolve_col(cleaned, step.column, normalized_map)
            if not target_col:
                skipped_steps.append({**step.model_dump(), "skip_reason": f"Column '{step.column}' not found"})
                continue

            before_s = cleaned[target_col].copy()

            if step.action == "trim_text":
                s = cleaned[target_col]
                if isinstance(s.dtype, pd.CategoricalDtype):
                    s = s.astype("string")
                cleaned[target_col] = s.where(s.isna(), s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)).replace(
                    {"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA}
                )
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Whitespace", "Trim Text", step.reason, step.confidence)
                executed_steps.append(step.model_dump())

            elif step.action == "normalize_missing_markers":
                s = cleaned[target_col]
                if isinstance(s.dtype, pd.CategoricalDtype):
                    s = s.astype("string")
                mask = s.notna() & s.astype(str).str.strip().str.lower().isin(MISSING_MARKERS)
                cleaned[target_col] = s.mask(mask, pd.NA)
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Missing Marker", "Normalize to Null", step.reason, step.confidence)
                executed_steps.append(step.model_dump())

            elif step.action in {"parse_currency_percentage", "parse_numeric_values"}:
                as_frac = False
                parsed_vals = before_s.map(lambda v: parse_flexible_number(v, as_fraction_pct=as_frac))
                cleaned[target_col] = pd.to_numeric(parsed_vals, errors="coerce")
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Wrong Data Type", "Parse Numeric / Word-Number", step.reason, step.confidence)
                # Post-parse semantic check for age
                if target_col.lower() == "age":
                    invalid_age = int(((cleaned[target_col] < 0) | (cleaned[target_col] > 120)).sum())
                    if invalid_age > 0:
                        manual_review_items.append({
                            "column": target_col,
                            "action": "semantic_validation",
                            "reason": f"{invalid_age} parsed age value(s) outside [0, 120] flagged for review.",
                            "rows_affected": invalid_age,
                        })
                executed_steps.append(step.model_dump())

            elif step.action == "standardize_categories":
                s = cleaned[target_col]
                non_null = s.dropna().astype(str)
                canonical: dict[str, str] = {}
                counts = non_null.str.strip().value_counts()
                is_gender_col = target_col.lower() in {"gender", "sex"}
                for val in counts.index:
                    key = val.lower()
                    if is_gender_col and key in {"m", "male"}:
                        canonical[key] = "Male"
                    elif is_gender_col and key in {"f", "female"}:
                        canonical[key] = "Female"
                    elif key not in canonical:
                        canonical[key] = val.title() if val.islower() or val.isupper() else val
                cleaned[target_col] = s.where(
                    s.isna(),
                    s.astype(str).map(lambda v: canonical.get(v.strip().lower(), v.strip())),
                )
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Inconsistent Formatting", "Text Standardization", step.reason, step.confidence)
                executed_steps.append(step.model_dump())

            elif step.action == "parse_datetime":
                if step.method == "parse_dmy":
                    parsed = pd.to_datetime(cleaned[target_col], errors="coerce", dayfirst=True, format="mixed")
                elif step.method == "parse_mdy":
                    parsed = pd.to_datetime(cleaned[target_col], errors="coerce", dayfirst=False, format="mixed")
                else:
                    parsed = pd.to_datetime(cleaned[target_col], errors="coerce", format="mixed")
                cleaned[target_col] = parsed
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Date Formatting", f"Parse Datetime ({step.method})", step.reason, step.confidence)
                executed_steps.append(step.model_dump())

            elif step.action == "resolve_duplicate_pk":
                method = step.method
                if method == "remove_confirmed_exact":
                    dup_mask = cleaned.duplicated(keep="first")
                    keep_mask = ~dup_mask
                elif method == "keep_latest":
                    dt_cols = cleaned.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
                    if dt_cols:
                        cleaned = cleaned.sort_values(dt_cols[0], ascending=True)
                    keep_mask = ~cleaned[target_col].duplicated(keep="last")
                elif method == "merge_non_null":
                    cleaned = cleaned.groupby(target_col, as_index=False, sort=False).first()
                    orig_row_ids = cleaned.index.copy()
                    logger.log({
                        "row_id": "GROUPED",
                        "column_name": target_col,
                        "original_value": "Duplicate PK records",
                        "cleaned_value": "Merged non-null values",
                        "issue_type": "Duplicate Primary Key",
                        "cleaning_action": "Merge PK Records",
                        "reason": step.reason,
                        "confidence_level": step.confidence,
                        "status": "Successfully Corrected",
                    })
                    executed_steps.append(step.model_dump())
                    continue
                else:  # keep_first
                    keep_mask = ~cleaned[target_col].duplicated(keep="first")

                removed_ids = orig_row_ids[~keep_mask]
                for rid in removed_ids:
                    logger.log({
                        "row_id": int(rid) if str(rid).isdigit() else str(rid),
                        "column_name": target_col,
                        "original_value": str(cleaned.loc[orig_row_ids == rid, target_col].iloc[0]) if len(cleaned) else "",
                        "cleaned_value": "[REMOVED]",
                        "issue_type": "Duplicate Primary Key",
                        "cleaning_action": f"Resolve PK ({method})",
                        "reason": step.reason,
                        "confidence_level": step.confidence,
                        "status": "Successfully Corrected",
                    })
                cleaned = cleaned.loc[keep_mask].reset_index(drop=True)
                orig_row_ids = orig_row_ids[keep_mask]
                executed_steps.append(step.model_dump())

            elif step.action == "fill_missing_numeric":
                cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if step.method == "mean":
                    fill_val = cleaned[target_col].mean()
                elif step.method == "zero":
                    fill_val = 0
                elif step.method == "drop_rows":
                    keep_mask = cleaned[target_col].notna()
                    cleaned = cleaned.loc[keep_mask].reset_index(drop=True)
                    orig_row_ids = orig_row_ids[keep_mask]
                    executed_steps.append(step.model_dump())
                    continue
                else:
                    fill_val = cleaned[target_col].median()

                if pd.notna(fill_val):
                    cleaned[target_col] = cleaned[target_col].fillna(fill_val)
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Missing Value", f"Impute ({step.method})", step.reason, step.confidence)
                executed_steps.append(step.model_dump())

            elif step.action == "fill_missing_text":
                if pd.api.types.is_numeric_dtype(cleaned[target_col]):
                    fill_val = cleaned[target_col].median()
                    if pd.notna(fill_val):
                        cleaned[target_col] = cleaned[target_col].fillna(fill_val)
                    logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Missing Value", "Impute Numeric (median fallback)", step.reason, step.confidence)
                    executed_steps.append(step.model_dump())
                    continue
                if step.method == "mode" and not cleaned[target_col].dropna().mode().empty:
                    fill_val = cleaned[target_col].dropna().mode().iloc[0]
                elif step.method == "drop_rows":
                    keep_mask = cleaned[target_col].notna()
                    cleaned = cleaned.loc[keep_mask].reset_index(drop=True)
                    orig_row_ids = orig_row_ids[keep_mask]
                    executed_steps.append(step.model_dump())
                    continue
                else:
                    fill_val = "Unknown"
                cleaned[target_col] = cleaned[target_col].fillna(fill_val)
                logger.log_diffs(before_s, cleaned[target_col], orig_row_ids, target_col, "Missing Value", f"Fill Text ({step.method})", step.reason, step.confidence)
                executed_steps.append(step.model_dump())

            elif step.action == "flag_outliers":
                non_null = pd.to_numeric(cleaned[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                if len(non_null) >= 4:
                    q1, q3 = float(non_null.quantile(0.25)), float(non_null.quantile(0.75))
                    iqr = q3 - q1
                    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    flag_col = f"{target_col}_is_outlier"
                    cleaned[flag_col] = (pd.to_numeric(cleaned[target_col], errors="coerce") < low) | (pd.to_numeric(cleaned[target_col], errors="coerce") > high)
                    outliers_flagged += int(cleaned[flag_col].sum())
                executed_steps.append(step.model_dump())
    finally:
        logger.close()

    val_after = validate_dataset(cleaned)
    issues_before_cnt = sum(i["count"] for i in val_before["issues"])
    issues_after_cnt = sum(i["count"] for i in val_after["issues"])
    issues_resolved_pct = (
        round(max(0.0, (issues_before_cnt - issues_after_cnt) / issues_before_cnt) * 100.0, 1)
        if issues_before_cnt > 0
        else 100.0
    )

    report = {
        "rows_before": rows_before,
        "rows_after": int(len(cleaned)),
        "rows_modified": len(logger.modified_row_ids),
        "rows_removed": max(0, rows_before - int(len(cleaned))),
        "missing_before": missing_before,
        "missing_after": int(val_after.get("missing_total", cleaned.isna().sum().sum())),
        "duplicates_before": duplicates_before,
        "duplicates_after": int(cleaned.duplicated().sum()),
        "outliers_flagged": outliers_flagged,
        "original_quality_score": val_before["quality_score"],
        "final_quality_score": val_after["quality_score"],
        "validation_checks_passed_pct": val_after["checks_passed_pct"],
        "issues_resolved_pct": issues_resolved_pct,
        "is_100_percent_clean": val_after["is_100_percent_clean"],
        "validation_after": val_after,
        "manual_review_items": manual_review_items,
        "unresolved_issues": val_after["issues"],
        "audit_log": logger.in_memory_entries,
        "audit_log_count": logger.total_entries,
        "audit_log_path": str(logger.path),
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
