"""Multi-page Plotly dashboard generation, global filtering, drill-down, and plain-language chart editing."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from modules.insights import _deterministic_chart_plan, build_chart
from modules.llm import LLMError, _is_pii_column, build_full_dataset_summary, get_llm_client, is_llm_available


class DashboardChartSpec(BaseModel):
    """Validated chart specification for a dashboard panel."""

    id: str
    page: Literal["Executive Summary", "Trends", "Segments"] = "Executive Summary"
    chart_type: Literal["bar", "line", "scatter", "histogram", "box", "pie", "heatmap", "table"] = "bar"
    x: str | None = None
    y: str | None = None
    aggregation: Literal["sum", "mean", "median", "count", "max", "min", "none"] = "sum"
    sort: Literal["asc", "desc"] | None = None
    limit: int | None = None
    orientation: Literal["v", "h"] = "v"
    title: str
    reason: str = ""


class ChartEditAction(BaseModel):
    """Structured plain-language dashboard chart command."""

    action: Literal["add", "edit", "remove"]
    target_index: int | None = None
    page: Literal["Executive Summary", "Trends", "Segments"] = "Executive Summary"
    chart_type: Literal["bar", "line", "scatter", "histogram", "box", "pie", "heatmap", "table"] | None = None
    x: str | None = None
    y: str | None = None
    aggregation: Literal["sum", "mean", "median", "count", "max", "min", "none"] | None = None
    sort: Literal["asc", "desc"] | None = None
    limit: int | None = None
    title: str | None = None


def generate_default_dashboard(
    df: pd.DataFrame,
    brief: Any | None = None,
) -> list[DashboardChartSpec]:
    """Generate a default multi-page dashboard chart list from the dataset and analysis brief."""
    num_cols = [c for c in df.select_dtypes(include="number").columns if not c.endswith("_is_outlier") and not c.endswith("_key")]
    dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    cat_cols = [
        c for c in df.columns
        if c not in num_cols and c not in dt_cols and not c.endswith("_is_outlier") and not _is_pii_column(str(c))
    ]

    # Prioritize KPI columns mentioned in the brief if present
    brief_kpis = [k.lower() for k in (getattr(brief, "kpis", None) or [])]
    prioritized_nums = sorted(
        num_cols,
        key=lambda c: (0 if any(c.lower() in k or k in c.lower() for k in brief_kpis) else 1),
    )

    primary_num = prioritized_nums[0] if prioritized_nums else None
    secondary_num = prioritized_nums[1] if len(prioritized_nums) > 1 else None
    primary_cat = cat_cols[0] if cat_cols else None
    secondary_cat = cat_cols[1] if len(cat_cols) > 1 else None
    primary_dt = dt_cols[0] if dt_cols else None

    specs: list[DashboardChartSpec] = []
    idx = 1

    if primary_cat and primary_num:
        specs.append(
            DashboardChartSpec(
                id=f"chart_{idx}",
                page="Executive Summary",
                chart_type="bar",
                x=primary_cat,
                y=primary_num,
                aggregation="sum",
                sort="desc",
                limit=10,
                orientation="h",
                title=f"Top {primary_cat} by {primary_num}",
                reason="Highlights top-performing segments for executive review.",
            )
        )
        idx += 1

    if primary_num:
        specs.append(
            DashboardChartSpec(
                id=f"chart_{idx}",
                page="Executive Summary",
                chart_type="histogram",
                x=primary_num,
                aggregation="none",
                title=f"Distribution of {primary_num}",
                reason="Shows overall spread and concentration of the primary metric.",
            )
        )
        idx += 1

    if primary_dt and primary_num:
        specs.append(
            DashboardChartSpec(
                id=f"chart_{idx}",
                page="Trends",
                chart_type="line",
                x=primary_dt,
                y=primary_num,
                aggregation="sum",
                title=f"{primary_num} Trend Over {primary_dt}",
                reason="Tracks primary metric trajectory over time.",
            )
        )
        idx += 1

    if primary_dt and secondary_num:
        specs.append(
            DashboardChartSpec(
                id=f"chart_{idx}",
                page="Trends",
                chart_type="line",
                x=primary_dt,
                y=secondary_num,
                aggregation="mean",
                title=f"Average {secondary_num} Over {primary_dt}",
                reason="Tracks secondary KPI average over time.",
            )
        )
        idx += 1

    if primary_cat and primary_num:
        specs.append(
            DashboardChartSpec(
                id=f"chart_{idx}",
                page="Segments",
                chart_type="box",
                x=primary_cat,
                y=primary_num,
                aggregation="none",
                title=f"{primary_num} Spread by {primary_cat}",
                reason="Compares distribution and outliers across segments.",
            )
        )
        idx += 1

    if secondary_cat and primary_num:
        specs.append(
            DashboardChartSpec(
                id=f"chart_{idx}",
                page="Segments",
                chart_type="pie",
                x=secondary_cat,
                y=primary_num,
                aggregation="sum",
                limit=8,
                title=f"{primary_num} Share by {secondary_cat}",
                reason="Shows part-to-whole share across secondary segments.",
            )
        )
        idx += 1

    return specs


def compute_kpi_cards(df: pd.DataFrame, brief: Any | None = None) -> list[dict[str, str]]:
    """Compute up to 4 Python-verified KPI card metrics on the filtered DataFrame."""
    cards: list[dict[str, str]] = [{"label": "Total Records", "value": f"{len(df):,}"}]
    num_cols = [c for c in df.select_dtypes(include="number").columns if not c.endswith("_is_outlier") and not c.endswith("_key")]

    for col in num_cols[:3]:
        s = df[col].dropna()
        if s.empty:
            continue
        is_rate_or_score = any(tok in col.lower() for tok in ["score", "pct", "rate", "ratio", "salary", "price", "minutes"])
        if is_rate_or_score:
            cards.append({"label": f"Avg {col}", "value": f"{float(s.mean()):,.2f}"})
        else:
            cards.append({"label": f"Total {col}", "value": f"{float(s.sum()):,.2f}"})

    return cards


def apply_global_filters(
    df: pd.DataFrame,
    cat_filters: dict[str, list[Any]] | None = None,
    date_col: str | None = None,
    date_range: tuple[Any, Any] | None = None,
    drill_col: str | None = None,
    drill_val: Any | None = None,
) -> pd.DataFrame:
    """Apply global categorical filters, date range filter, and optional drill-down."""
    filtered = df.copy()

    for col, selected in (cat_filters or {}).items():
        if selected and col in filtered.columns:
            filtered = filtered[filtered[col].isin(selected)]

    if date_col and date_range and date_col in filtered.columns and len(date_range) == 2:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        col_dt = pd.to_datetime(filtered[date_col], errors="coerce")
        filtered = filtered[(col_dt >= start_dt) & (col_dt <= end_dt)]

    if drill_col and drill_val is not None and drill_val != "(All)" and drill_col in filtered.columns:
        filtered = filtered[filtered[drill_col].astype(str) == str(drill_val)]

    return filtered


def _offline_parse_chart_command(
    df: pd.DataFrame,
    command: str,
    charts: list[DashboardChartSpec],
) -> ChartEditAction:
    """Deterministically parse plain-language add/edit/remove chart commands."""
    lower = command.lower().strip()

    # Check remove
    if re.search(r"\b(?:remove|delete|drop)\b", lower):
        num_match = re.search(r"\b(\d+)\b", lower)
        target_idx = int(num_match.group(1)) - 1 if num_match else (len(charts) - 1 if charts else 0)
        return ChartEditAction(action="remove", target_index=max(0, target_idx))

    # Check edit
    is_edit = bool(re.search(r"\b(?:edit|change|update|modify|convert)\b", lower))
    target_idx = None
    if is_edit:
        num_match = re.search(r"\b(\d+)\b", lower)
        target_idx = int(num_match.group(1)) - 1 if num_match else 0

    plan = _deterministic_chart_plan(df, command) or {}
    page: Literal["Executive Summary", "Trends", "Segments"] = "Executive Summary"
    if re.search(r"\btrends?\b", lower) or plan.get("chart_type") == "line":
        page = "Trends"
    elif re.search(r"\bsegments?\b", lower):
        page = "Segments"

    return ChartEditAction(
        action="edit" if is_edit and charts else "add",
        target_index=target_idx,
        page=page,
        chart_type=plan.get("chart_type", "bar"),
        x=plan.get("x"),
        y=plan.get("y"),
        aggregation=plan.get("aggregation", "sum"),
        sort=plan.get("sort"),
        limit=plan.get("limit"),
        title=plan.get("title"),
    )


def apply_chart_nl_command(
    df: pd.DataFrame,
    command: str,
    charts: list[DashboardChartSpec],
) -> tuple[list[DashboardChartSpec], str]:
    """Add, edit, or remove a dashboard chart from a plain-language instruction."""
    updated = [c.model_copy() for c in charts]
    cmd_obj: ChartEditAction | None = None

    if is_llm_available():
        try:
            summary = build_full_dataset_summary(df, sample_rows=3)
            existing = [
                {"index": i + 1, "id": c.id, "page": c.page, "title": c.title, "chart_type": c.chart_type, "x": c.x, "y": c.y}
                for i, c in enumerate(updated)
            ]
            prompt = (
                "Translate the user's plain-language dashboard instruction into a ChartEditAction JSON.\n"
                f"Available columns: {summary['columns']}\n"
                f"Existing charts (1-based index): {json.dumps(existing)}\n"
                f"User instruction: {command}"
            )
            cmd_obj = get_llm_client().call_json(prompt, ChartEditAction)
        except LLMError:
            cmd_obj = None
        except Exception:
            cmd_obj = None

    if cmd_obj is None:
        cmd_obj = _offline_parse_chart_command(df, command, updated)

    if cmd_obj.action == "remove":
        if not updated:
            return updated, "No charts available to remove."
        idx = cmd_obj.target_index if cmd_obj.target_index is not None else len(updated) - 1
        if 0 <= idx < len(updated):
            removed = updated.pop(idx)
            return updated, f"Removed chart '{removed.title}'."
        return updated, f"Chart index {idx + 1} out of range."

    if cmd_obj.action == "edit":
        idx = cmd_obj.target_index if cmd_obj.target_index is not None else 0
        if not (0 <= idx < len(updated)):
            return updated, f"Chart index {idx + 1} out of range."
        cur = updated[idx]
        new_spec = cur.model_copy(
            update={
                "page": cmd_obj.page or cur.page,
                "chart_type": cmd_obj.chart_type or cur.chart_type,
                "x": cmd_obj.x if cmd_obj.x in df.columns else cur.x,
                "y": cmd_obj.y if cmd_obj.y in df.columns else cur.y,
                "aggregation": cmd_obj.aggregation or cur.aggregation,
                "sort": cmd_obj.sort if cmd_obj.sort is not None else cur.sort,
                "limit": cmd_obj.limit if cmd_obj.limit is not None else cur.limit,
                "title": cmd_obj.title or cur.title,
            }
        )
        updated[idx] = new_spec
        return updated, f"Updated chart #{idx + 1} ('{new_spec.title}')."

    # Add
    new_title = cmd_obj.title or (
        f"{cmd_obj.y or 'Count'} by {cmd_obj.x}" if cmd_obj.x else f"Custom {cmd_obj.chart_type or 'bar'} chart"
    )
    new_spec = DashboardChartSpec(
        id=f"chart_{len(updated) + 1}_{abs(hash(command)) % 1000}",
        page=cmd_obj.page,
        chart_type=cmd_obj.chart_type or "bar",
        x=cmd_obj.x if cmd_obj.x in df.columns else None,
        y=cmd_obj.y if cmd_obj.y in df.columns else None,
        aggregation=cmd_obj.aggregation or "sum",
        sort=cmd_obj.sort,
        limit=cmd_obj.limit,
        title=new_title,
        reason=f"Added via user request: {command}",
    )
    if build_chart(df, new_spec.model_dump()) is None:
        return updated, f"Could not build a valid chart for '{command}' with available columns."
    updated.append(new_spec)
    return updated, f"Added chart '{new_spec.title}' to {new_spec.page}."
