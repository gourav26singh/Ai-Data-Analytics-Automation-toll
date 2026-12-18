import json
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI


API_KEY = os.getenv("XAI_API_KEY") or os.getenv("GROQ_API_KEY")
MODEL = os.getenv("AI_ANALYST_MODEL", "openai/gpt-oss-120b")

client = (
    OpenAI(api_key=API_KEY, base_url="https://api.groq.com/openai/v1")
    if API_KEY
    else None
)


def _call_ai(prompt):
    if client is None:
        raise RuntimeError("Set XAI_API_KEY or GROQ_API_KEY to use AI answers.")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )

    return response.choices[0].message.content


def _data_profile(df):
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


def _sample_text(df, rows=50):
    return df.head(rows).astype(str).to_string()


def generate_ai_insights(df):
    try:
        profile = _data_profile(df)
        prompt = f"""
You are a senior data analyst.

Analyze only the dataset provided. Do not invent missing context.

Dataset profile:
{json.dumps(profile, default=str)}

Sample data:
{_sample_text(df)}

Return:
1. Executive summary
2. Key trends with reasoning
3. Segment or behavior insights
4. Data quality issues
5. Practical recommendations
6. Risks, anomalies, or follow-up questions
"""

        return _call_ai(prompt)

    except Exception as e:
        return f"Error generating AI insights: {str(e)}"


def chat_with_data(df, user_query):
    try:
        profile = _data_profile(df)
        prompt = f"""
You are a senior data analyst.

Answer the user's question using only the dataset below. If the data is not
enough, say exactly what is missing.

Dataset profile:
{json.dumps(profile, default=str)}

Sample data:
{_sample_text(df)}

User question:
{user_query}

Keep the answer practical and concise. Mention data limitations when relevant.
"""

        return _call_ai(prompt)

    except Exception as e:
        return f"Error: {str(e)}"


def _normalize(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _column_score(query, column):
    query_norm = _normalize(query)
    query_tokens = set(query_norm.split())
    column_norm = _normalize(column)
    column_tokens = column_norm.split()
    score = 0

    if column_norm and column_norm in query_norm:
        score += 8

    joined_column = column_norm.replace(" ", "")
    joined_query = query_norm.replace(" ", "")
    if joined_column and joined_column in joined_query:
        score += 5

    for token in column_tokens:
        variants = {token, token.rstrip("s")}
        if variants & query_tokens:
            score += 4
        elif any(variant and variant in query_norm for variant in variants):
            score += 1

    return score


def _mentioned_columns(query, columns):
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


def _best_column(query, columns):
    matches = _mentioned_columns(query, columns)
    return matches[0] if matches else None


def _extract_limit(query):
    lower = query.lower()
    match = re.search(r"\b(?:top|bottom|first|last)\s+(\d+)\b", lower)

    if match:
        return int(match.group(1))

    if any(word in lower for word in ["top", "bottom", "highest", "lowest"]):
        return 10

    return None


def _sort_direction(query):
    lower = query.lower()

    if any(word in lower for word in ["bottom", "lowest", "smallest", "least", "minimum", "min"]):
        return "asc"

    if any(word in lower for word in ["top", "highest", "largest", "greatest", "maximum", "max", "most"]):
        return "desc"

    return None


def _aggregation_from_query(query, chart_type=None):
    lower = query.lower()

    if any(word in lower for word in ["average", "avg", "mean"]):
        return "mean"

    if "median" in lower:
        return "median"

    if any(word in lower for word in ["total", "sum", "overall"]):
        return "sum"

    if any(word in lower for word in ["count", "number of", "frequency", "how many", "distribution"]):
        return "count"

    if any(word in lower for word in ["highest", "maximum", "max", "largest", "top"]):
        return "max"

    if any(word in lower for word in ["lowest", "minimum", "min", "smallest", "bottom"]):
        return "min"

    if chart_type in {"pie", "histogram"}:
        return "count"

    return "sum"


def _group_column_from_query(query, columns):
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


def _looks_like_chart_query(query, profile):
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

    if any(word in lower for word in chart_words):
        return True

    mentioned = _mentioned_columns(query, profile["columns"])
    return len(mentioned) >= 2


def _deterministic_chart_plan(df, user_query):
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

    if "correlation" in lower and len(numeric_cols) >= 2:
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

    if any(word in lower for word in ["distribution", "histogram", "frequency"]):
        chart_type = "histogram"
        x = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)
        y = None

    elif any(word in lower for word in ["box", "outlier", "spread"]):
        chart_type = "box"
        y = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)
        x = group_col or (mentioned_categorical[0] if mentioned_categorical else None)

    elif any(word in lower for word in [" vs ", " versus ", "relationship", "scatter"]):
        if len(mentioned_numeric) >= 2:
            chart_type = "scatter"
            x, y = mentioned_numeric[:2]
        elif len(numeric_cols) >= 2:
            chart_type = "scatter"
            x, y = numeric_cols[:2]

    elif any(word in lower for word in ["trend", "over time", "timeline", "by date"]) or mentioned_datetime:
        chart_type = "line"
        x = mentioned_datetime[0] if mentioned_datetime else (datetime_cols[0] if datetime_cols else x)
        y = mentioned_numeric[0] if mentioned_numeric else (numeric_cols[0] if numeric_cols else None)

    elif any(word in lower for word in ["share", "percentage", "proportion", "pie"]):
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


def _chart_reason(chart_type, x, y, aggregation, limit):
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


def _title(plan):
    if plan.get("title"):
        return plan["title"]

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
        return f"{prefix}{aggregation.title()} {clean_y} by {clean_x}"

    return f"{clean_x} vs {clean_y}".strip()


def _prepare_chart_data(df, plan):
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
        y = y

    if y and y in data.columns:
        if sort:
            data = data.sort_values(y, ascending=(sort == "asc"))

        if limit:
            data = data.head(int(limit))

    return data, x, y


def build_chart(df, config):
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

    except Exception as e:
        print("Build Chart Error:", e)
        return None


def generate_ai_chart(df, user_query, return_config=False):
    plan = _deterministic_chart_plan(df, user_query)
    fig = build_chart(df, plan)

    if return_config:
        return fig, plan

    return fig


def explain_chart(df, user_query, chart_config=None):
    try:
        plan = chart_config or _deterministic_chart_plan(df, user_query)

        if not plan:
            return "No chart was generated for this question."

        chart_data, _, _ = _prepare_chart_data(df, plan)
        chart_preview = chart_data.head(20).astype(str).to_string()

        prompt = f"""
You are a senior data analyst.

A chart was generated for this user question:
{user_query}

Chart plan:
{json.dumps(plan, default=str)}

Chart data preview:
{chart_preview}

Explain:
- What the chart shows
- The most important values or patterns
- Why this chart type fits the question
- Any limitations in the data

Do not invent numbers that are not shown in the chart data preview.
"""

        return _call_ai(prompt)

    except Exception as e:
        return f"Error explaining chart: {str(e)}"
