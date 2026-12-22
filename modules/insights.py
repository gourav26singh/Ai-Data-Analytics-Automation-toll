"""Insights, chat, and Plotly chart building using full-dataset aggregates and word-boundary matching."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from modules.llm import (
    LLMError,
    build_full_dataset_summary,
    get_llm_client,
    is_llm_available,
)


def _has_word(text: str, word: str) -> bool:
    return bool(re.search(rf"\b{re.escape(word)}\b", text))


def _has_any_word(text: str, words: list[str]) -> bool:
    return any(_has_word(text, w) for w in words)


def _data_profile(df: pd.DataFrame) -> dict[str, Any]:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical_cols = [
        col for col in df.columns if col not in numeric_cols and col not in datetime_cols
    ]

    return {
        "rows": int(df.shape[0]),
        "columns": list(df.columns),
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
    }


class RankedInsight(BaseModel):
    """A business-impact-ranked finding grounded in Python-computed evidence."""

    title: str
    impact_rank: int
    finding: str
    evidence: str
    recommended_action: str
    confidence: Literal["High", "Medium", "Low"]
    caveat: str


class RankedInsightsResponse(BaseModel):
    insights: list[RankedInsight] = Field(..., min_length=1, max_length=8)


def _offline_ranked_insights(
    df: pd.DataFrame, eda_results: list[dict[str, Any]] | None = None
) -> list[RankedInsight]:
    """Build impact-ranked insights deterministically from EDA key numbers and full-dataset aggregates."""
    insights: list[RankedInsight] = []
    rank = 1
    eda_map = {item["id"]: item for item in (eda_results or [])}

    if "segmentation" in eda_map:
        kn = eda_map["segmentation"]["key_numbers"]
        insights.append(
            RankedInsight(
                title=f"Segment Performance Gap in {kn['dimension']}",
                impact_rank=rank,
                finding=f"'{kn['top_segment']}' leads {kn['dimension']} in {kn['metric']}, outperforming '{kn['bottom_segment']}'.",
                evidence=f"{kn['top_segment']} total = {kn['top_sum']:,.2f} vs {kn['bottom_segment']} total = {kn['bottom_sum']:,.2f} across {kn['segments_shown']} segments.",
                recommended_action=f"Investigate drivers behind '{kn['top_segment']}' performance and replicate best practices in lagging {kn['dimension']} segments.",
                confidence="High",
                caveat="Segment differences reflect observed totals and do not establish causal drivers.",
            )
        )
        rank += 1

    if "time_trend" in eda_map:
        kn = eda_map["time_trend"]["key_numbers"]
        insights.append(
            RankedInsight(
                title=f"Time-Series Shift ({kn['pct_change']}%)",
                impact_rank=rank,
                finding=f"The primary metric changed by {kn['pct_change']}% between the first and last observed periods.",
                evidence=f"First period = {kn['first_period_value']:,.2f}; Last period = {kn['last_period_value']:,.2f} across {kn['periods']} periods.",
                recommended_action="Review operational or seasonal events around peak and trough periods before setting targets.",
                confidence="Medium",
                caveat="Endpoint comparisons can be sensitive to partial periods or seasonality.",
            )
        )
        rank += 1

    if "outlier" in eda_map:
        kn = eda_map["outlier"]["key_numbers"]
        if kn["outlier_count"] > 0:
            insights.append(
                RankedInsight(
                    title=f"Extreme Values Detected in {kn['column']}",
                    impact_rank=rank,
                    finding=f"{kn['outlier_count']} records fall outside normal IQR bounds for {kn['column']}.",
                    evidence=f"IQR bounds [{kn['iqr_low']:,.2f}, {kn['iqr_high']:,.2f}]; {kn['outlier_count']} flagged rows out of {len(df):,}.",
                    recommended_action=f"Audit flagged {kn['column']} outliers to separate high-value opportunities from data-entry errors.",
                    confidence="High",
                    caveat="Statistical outliers are flagged, not removed; verify business validity before excluding.",
                )
            )
            rank += 1

    if "correlation" in eda_map and eda_map["correlation"]["key_numbers"].get("strongest_pair"):
        kn = eda_map["correlation"]["key_numbers"]
        insights.append(
            RankedInsight(
                title=f"Linear Association: {kn['strongest_pair']}",
                impact_rank=rank,
                finding=f"{kn['strongest_pair']} exhibit a linear correlation of r = {kn['strongest_r']}.",
                evidence=f"Full-dataset Pearson r = {kn['strongest_r']} across {len(df):,} rows.",
                recommended_action="Use this relationship for segmentation or feature selection, and test hypotheses with controlled comparisons.",
                confidence="Medium" if abs(kn["strongest_r"]) >= 0.5 else "Low",
                caveat="Correlation does not imply causation; confounding variables may explain the association.",
            )
        )
        rank += 1

    if not insights:
        summary = build_full_dataset_summary(df)
        insights.append(
            RankedInsight(
                title="Baseline Dataset Coverage",
                impact_rank=1,
                finding=f"Dataset contains {summary['rows']:,} records across {len(summary['columns'])} columns.",
                evidence=f"Missing cells: {summary['total_missing_cells']:,}; Duplicate rows: {summary['duplicate_rows']:,}.",
                recommended_action="Run EDA analyses (segmentation, time trend, correlation) to surface specific business drivers.",
                confidence="High",
                caveat="Summary metrics only; run targeted EDA for deeper evidence.",
            )
        )

    return insights


def generate_ranked_insights(
    df: pd.DataFrame,
    eda_results: list[dict[str, Any]] | None = None,
    brief: Any | None = None,
) -> list[RankedInsight]:
    """Generate business-impact-ranked findings with evidence, action, confidence, and non-causation caveats."""
    if not is_llm_available():
        return _offline_ranked_insights(df, eda_results)

    try:
        summary = build_full_dataset_summary(df, sample_rows=5)
        eda_numbers = [
            {"id": item["id"], "title": item["title"], "key_numbers": item["key_numbers"]}
            for item in (eda_results or [])
        ]
        brief_text = brief.model_dump() if hasattr(brief, "model_dump") else (brief or {})
        prompt = (
            "You are a senior data analyst. Rank the top business findings by business impact (impact_rank 1 = highest).\n"
            "Rules:\n"
            "- Every number in `evidence` MUST come from the Python-computed aggregates or EDA key_numbers below.\n"
            "- NEVER present correlation as causation; state non-causation caveats explicitly.\n"
            "- Include a concrete recommended_action and confidence (High/Medium/Low).\n\n"
            f"Analysis Brief:\n{json.dumps(brief_text, default=str)}\n\n"
            f"EDA Key Numbers:\n{json.dumps(eda_numbers, default=str)}\n\n"
            f"Full-Dataset Summary:\n{json.dumps(summary, default=str)}"
        )
        res = get_llm_client().call_json(prompt, RankedInsightsResponse)
        return sorted(res.insights, key=lambda x: x.impact_rank)
    except Exception:
        return _offline_ranked_insights(df, eda_results)


def _offline_insights_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"**Offline Dataset Summary** ({summary['rows']:,} rows, {len(summary['columns'])} columns)",
        f"- Missing cells: {summary['total_missing_cells']:,} | Duplicate rows: {summary['duplicate_rows']:,}",
    ]
    for col in summary["numeric_columns"][:5]:
        stats = summary["column_aggregates"][col].get("stats")
        if stats:
            lines.append(
                f"- `{col}`: min={stats['min']:,.2f}, median={stats['median']:,.2f}, "
                f"mean={stats['mean']:,.2f}, max={stats['max']:,.2f}, sum={stats['sum']:,.2f}"
            )
    lines.append("\n*Set an API key in `.env` (GROQ_API_KEY, XAI_API_KEY, or OPENAI_API_KEY) for AI narrative insights.*")
    return "\n".join(lines)


def generate_ai_insights(df: pd.DataFrame) -> str:
    """Generate executive insights using full-dataset aggregates and a masked sample."""
    summary = build_full_dataset_summary(df)
    if not is_llm_available():
        return _offline_insights_summary(summary)

    try:
        prompt = f"""
You are a senior data analyst.

Analyze only the dataset summary and full-dataset aggregates provided below.
Every number you cite MUST come from `column_aggregates` or `rows` (computed on the full dataset).
Do not invent missing context or extrapolate from sample rows.

Full-dataset summary (with PII-masked 10-row sample):
{json.dumps(summary, default=str)}

Return:
1. Executive summary
2. Key trends with reasoning
3. Segment or behavior insights
4. Data quality issues
5. Practical recommendations
6. Risks, anomalies, or follow-up questions
"""
        return get_llm_client().call_text(prompt)
    except LLMError as exc:
        return f"Error generating AI insights: {exc}"
    except Exception as exc:
        return f"Error generating AI insights: {exc}"


def chat_with_data(df: pd.DataFrame, user_query: str) -> str:
    """Answer a user question using full-dataset aggregates and a PII-masked sample."""
    summary = build_full_dataset_summary(df)
    if not is_llm_available():
        return (
            "LLM API key is not configured. Here is the full-dataset summary computed in Python:\n\n"
            + _offline_insights_summary(summary)
        )

    try:
        prompt = f"""
You are a senior data analyst.

Answer the user's question using ONLY the full-dataset summary and aggregates below.
If the data or aggregates cannot answer the question, state clearly what is missing.

Full-dataset summary (with PII-masked 10-row sample):
{json.dumps(summary, default=str)}

User question:
{user_query}

Keep the answer practical and concise. Mention data limitations when relevant.
"""
        return get_llm_client().call_text(prompt)
    except LLMError as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Error: {exc}"


def _normalize(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _column_score(query: str, column: str) -> int:
    query_norm = _normalize(query)
    query_tokens = set(query_norm.split())
    column_norm = _normalize(column)
    column_tokens = column_norm.split()
    score = 0

    if column_norm and _has_word(query_norm, column_norm):
        score += 8
    elif column_norm and column_norm in query_norm:
        score += 4

    joined_column = column_norm.replace(" ", "")
    joined_query = query_norm.replace(" ", "")
    if joined_column and joined_column in joined_query:
        score += 5

    for token in column_tokens:
        variants = {token, token.rstrip("s")}
        if variants & query_tokens:
            score += 4

    return score


def _mentioned_columns(query: str, columns: list[str]) -> list[str]:
    matches = []

    for column in columns:
        score = _column_score(query, column)
        if score <= 0:
            continue

        position = _normalize(query).find(_normalize(column))
        if position < 0:
            position = 9999

        matches.append((column, score, position))

    matches.sort(key=lambda item: (-item[1], item[2]))
    return [column for column, _, _ in matches]


def _best_column(query: str, columns: list[str]) -> str | None:
    matches = _mentioned_columns(query, columns)
    return matches[0] if matches else None


def _extract_limit(query: str) -> int | None:
    lower = query.lower()
    match = re.search(r"\b(?:top|bottom|first|last)\s+(\d+)\b", lower)

    if match:
        return int(match.group(1))

    if _has_any_word(lower, ["top", "bottom", "highest", "lowest"]):
        return 10

    return None


def _sort_direction(query: str) -> str | None:
    lower = query.lower()

    if _has_any_word(lower, ["bottom", "lowest", "smallest", "least", "minimum", "min"]):
        return "asc"

    if _has_any_word(lower, ["top", "highest", "largest", "greatest", "maximum", "max", "most"]):
        return "desc"

    return None


def _aggregation_from_query(query: str, chart_type: str | None = None) -> str:
    lower = query.lower()

    if _has_any_word(lower, ["average", "avg", "mean"]):
        return "mean"

    if _has_word(lower, "median"):
        return "median"

    if _has_any_word(lower, ["total", "sum", "overall"]):
        return "sum"

    if _has_any_word(lower, ["count", "number of", "frequency", "how many", "distribution"]):
        return "count"

    if _has_any_word(lower, ["highest", "maximum", "max", "largest", "top"]):
        return "max"

    if _has_any_word(lower, ["lowest", "minimum", "min", "smallest", "bottom"]):
        return "min"

    if chart_type in {"pie", "histogram"}:
        return "count"

    return "sum"


def _group_column_from_query(query: str, columns: list[str]) -> str | None:
    lower = query.lower()
    patterns = [
        r"(?:based on|grouped by|according to|by|per)\s+([a-zA-Z0-9_ ]+)",
        r"for each\s+([a-zA-Z0-9_ ]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, lower)
        if not match:
            continue

        phrase = re.split(
            r"\b(?:where|with|and|top|bottom|highest|lowest|show|chart|plot)\b",
            match.group(1),
        )[0].strip()

        column = _best_column(phrase, columns)
        if column:
            return column

    return None


def _looks_like_chart_query(query: str, profile: dict[str, Any]) -> bool:
    lower = query.lower()
    chart_words = [
        "chart",
        "plot",
        "graph",
        "visual",
        "show",
        "compare",
        "trend",
        "distribution",
        "top",
        "bottom",
        "highest",
        "lowest",
        "by",
        "based on",
        "vs",
        "versus",
        "relationship",
        "correlation",
        "share",
        "percentage",
        "count",
        "total",
        "average",
    ]

    if _has_any_word(lower, chart_words):
        return True

    mentioned = _mentioned_columns(query, profile["columns"])
    return len(mentioned) >= 2


def _deterministic_chart_plan(df: pd.DataFrame, user_query: str) -> dict[str, Any] | None:
    profile = _data_profile(df)

    if not user_query or not _looks_like_chart_query(user_query, profile):
        return None

    numeric_cols = profile["numeric"]
    categorical_cols = profile["categorical"]
    datetime_cols = profile["datetime"]
    all_cols = profile["columns"]
    lower = user_query.lower()

    mentioned_numeric = _mentioned_columns(user_query, numeric_cols)
    mentioned_categorical = _mentioned_columns(user_query, categorical_cols)
    mentioned_datetime = _mentioned_columns(user_query, datetime_cols)
    group_col = _group_column_from_query(user_query, all_cols)

    chart_type = "bar"
    x = group_col
    y = None

    if _has_word(lower, "correlation") and len(numeric_cols) >= 2:
        return {
            "chart_type": "heatmap",
            "x": None,
            "y": None,
            "aggregation": "none",
            "sort": None,
            "limit": None,
            "orientation": "v",
            "title": "Correlation heatmap",
            "reason": "Correlation is best shown with a heatmap.",
        }

    if _has_any_word(lower, ["distribution", "histogram", "frequency"]):
        chart_type = "histogram"
        x = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)
        y = None

    elif _has_any_word(lower, ["box", "outlier", "spread"]):
        chart_type = "box"
        y = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)
        x = group_col or (mentioned_categorical[0] if mentioned_categorical else None)

    elif _has_any_word(lower, ["vs", "versus", "relationship", "scatter"]):
        if len(mentioned_numeric) >= 2:
            chart_type = "scatter"
            x, y = mentioned_numeric[:2]
        elif len(numeric_cols) >= 2:
            chart_type = "scatter"
            x, y = numeric_cols[:2]

    elif _has_any_word(lower, ["trend", "over time", "timeline", "by date"]) or mentioned_datetime:
        chart_type = "line"
        x = mentioned_datetime[0] if mentioned_datetime else (datetime_cols[0] if datetime_cols else x)
        y = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)

    elif _has_any_word(lower, ["share", "percentage", "proportion", "pie"]):
        chart_type = "pie"
        x = group_col or (mentioned_categorical[0] if mentioned_categorical else None)
        y = mentioned_numeric[0] if mentioned_numeric else None

    if chart_type == "bar":
        x = x or (mentioned_categorical[0] if mentioned_categorical else None)
        y = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)

        if x is None and datetime_cols:
            chart_type = "line"
            x = datetime_cols[0]

        if x is None and numeric_cols:
            chart_type = "histogram"
            x = mentioned_numeric[0] if mentioned_numeric else numeric_cols[0]
            y = None

    if chart_type in {"bar", "line"} and x and x in numeric_cols and not y:
        chart_type = "histogram"

    aggregation = _aggregation_from_query(user_query, chart_type)
    limit = _extract_limit(user_query)
    sort = _sort_direction(user_query)

    if chart_type in {"histogram", "scatter", "box", "heatmap"}:
        aggregation = "none"

    if chart_type == "pie" and y is None:
        aggregation = "count"

    orientation = "h" if chart_type == "bar" and limit and x in categorical_cols else "v"

    if chart_type in {"bar", "line", "scatter"} and not x:
        return None

    if chart_type in {"bar", "line", "scatter"} and aggregation != "count" and not y:
        return None

    return {
        "chart_type": chart_type,
        "x": x,
        "y": y,
        "aggregation": aggregation,
        "sort": sort,
        "limit": limit,
        "orientation": orientation,
        "title": None,
        "reason": _chart_reason(chart_type, x, y, aggregation, limit),
    }


def _chart_reason(chart_type: str, x: str | None, y: str | None, aggregation: str, limit: int | None) -> str:
    if chart_type == "bar" and limit:
        return "A sorted bar chart is best for ranking top or bottom categories."

    if chart_type == "line":
        return "A line chart is best for showing change over an ordered or date field."

    if chart_type == "scatter":
        return "A scatter chart is best for showing the relationship between two numeric columns."

    if chart_type == "histogram":
        return "A histogram is best for showing the distribution of one numeric column."

    if chart_type == "pie":
        return "A pie chart is best for showing part-to-whole share across categories."

    if chart_type == "box":
        return "A box chart is best for showing spread and outliers."

    return f"Using {aggregation} of {y} by {x}."


def _title(plan: dict[str, Any]) -> str:
    if plan.get("title"):
        return str(plan["title"])

    chart_type = plan.get("chart_type")
    x = plan.get("x")
    y = plan.get("y")
    aggregation = plan.get("aggregation")
    limit = plan.get("limit")

    clean_x = str(x).replace("_", " ").title() if x else ""
    clean_y = str(y).replace("_", " ").title() if y else ""

    if chart_type == "histogram":
        return f"Distribution of {clean_x}"

    if chart_type == "box":
        return f"Spread of {clean_y or clean_x}"

    if chart_type == "pie":
        return f"{clean_x} Share"

    prefix = f"Top {limit} " if limit else ""
    if aggregation and y:
        return f"{prefix}{str(aggregation).title()} {clean_y} by {clean_x}"

    return f"{clean_x} vs {clean_y}".strip()


def _prepare_chart_data(df: pd.DataFrame, plan: dict[str, Any]) -> tuple[pd.DataFrame, str | None, str | None]:
    chart_type = plan.get("chart_type")
    x = plan.get("x")
    y = plan.get("y")
    aggregation = plan.get("aggregation", "none")
    sort = plan.get("sort")
    limit = plan.get("limit")

    data = df.copy()

    if chart_type == "heatmap":
        numeric = _data_profile(data)["numeric"]
        return data[numeric].corr(numeric_only=True), x, y

    if chart_type in {"histogram", "box", "scatter"}:
        return data, x, y

    if aggregation == "count" and x:
        data = data.groupby(x, dropna=False).size().reset_index(name="count")
        y = "count"

    elif aggregation in {"sum", "mean", "median", "max", "min"} and x and y:
        grouped = data.groupby(x, dropna=False)[y]
        data = getattr(grouped, aggregation)().reset_index()

    elif chart_type in {"bar", "line", "pie"} and x and y:
        data = data.groupby(x, dropna=False)[y].sum().reset_index()

    if y and y in data.columns:
        if sort:
            data = data.sort_values(y, ascending=(sort == "asc"))

        if limit:
            data = data.head(int(limit))

    return data, x, y


def build_chart(df: pd.DataFrame, config: dict[str, Any] | None) -> go.Figure | None:
    """Build a dark-themed Plotly figure from a validated chart config."""
    if not config:
        return None

    plan = {
        "chart_type": config.get("chart_type", "bar"),
        "x": config.get("x"),
        "y": config.get("y"),
        "aggregation": config.get("aggregation", "none"),
        "sort": config.get("sort"),
        "limit": config.get("limit"),
        "orientation": config.get("orientation", "v"),
        "title": config.get("title"),
        "reason": config.get("reason"),
    }

    chart_type = plan["chart_type"]
    x = plan["x"]
    y = plan["y"]

    try:
        if x and x not in df.columns:
            return None

        if y and y not in df.columns and y != "count":
            return None

        data, x, y = _prepare_chart_data(df, plan)
        title = _title({**plan, "y": y})

        if chart_type == "heatmap":
            fig = px.imshow(data, text_auto=True, title=title, aspect="auto")

        elif chart_type == "histogram":
            fig = px.histogram(data, x=x, title=title)

        elif chart_type == "box":
            fig = px.box(data, x=x, y=y, title=title) if x else px.box(data, y=y, title=title)

        elif chart_type == "scatter":
            fig = px.scatter(data, x=x, y=y, title=title, trendline=None)

        elif chart_type == "line":
            data = data.sort_values(x)
            fig = px.line(data, x=x, y=y, markers=True, title=title)

        elif chart_type == "pie":
            fig = px.pie(data, names=x, values=y, title=title)

        elif chart_type == "bar":
            if plan.get("orientation") == "h":
                fig = px.bar(data, x=y, y=x, orientation="h", title=title)
                fig.update_yaxes(
                    categoryorder="array",
                    categoryarray=list(data[x])[::-1],
                )
            else:
                fig = px.bar(data, x=x, y=y, title=title)
                if x in data.columns:
                    fig.update_xaxes(categoryorder="array", categoryarray=list(data[x]))

        else:
            table_data = data.head(25)
            fig = go.Figure(
                data=[
                    go.Table(
                        header={"values": list(table_data.columns)},
                        cells={"values": [table_data[col] for col in table_data.columns]},
                    )
                ]
            )
            fig.update_layout(title=title)

        fig.update_layout(
            template="plotly_dark",
            height=560,
            margin={"l": 30, "r": 30, "t": 70, "b": 60},
        )

        return fig

    except Exception as exc:
        print("Build Chart Error:", exc)
        return None


def generate_ai_chart(
    df: pd.DataFrame, user_query: str, return_config: bool = False
) -> go.Figure | None | tuple[go.Figure | None, dict[str, Any] | None]:
    """Generate a deterministic Plotly chart from a natural language query."""
    plan = _deterministic_chart_plan(df, user_query)
    fig = build_chart(df, plan)

    if return_config:
        return fig, plan

    return fig


def explain_chart(df: pd.DataFrame, user_query: str, chart_config: dict[str, Any] | None = None) -> str:
    """Explain a generated chart using full aggregated chart data."""
    plan = chart_config or _deterministic_chart_plan(df, user_query)

    if not plan:
        return "No chart was generated for this question."

    chart_data, _, _ = _prepare_chart_data(df, plan)
    chart_preview = chart_data.head(20).astype(str).to_string()

    if not is_llm_available():
        return (
            f"Chart type: `{plan.get('chart_type')}` ({plan.get('reason')})\n\n"
            f"Top computed values:\n```\n{chart_preview}\n```"
        )

    try:
        prompt = f"""
You are a senior data analyst.

A chart was generated for this user question:
{user_query}

Chart plan:
{json.dumps(plan, default=str)}

Computed chart data (aggregated over the full dataset):
{chart_preview}

Explain:
- What the chart shows
- The most important values or patterns
- Why this chart type fits the question
- Any limitations in the data

Do not invent numbers that are not shown in the computed chart data.
"""
        return get_llm_client().call_text(prompt)
    except LLMError as exc:
        return f"Error explaining chart: {exc}"
    except Exception as exc:
        return f"Error explaining chart: {exc}"
