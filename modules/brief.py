"""Problem understanding, AI/offline problem statement suggestions, and analysis brief schema."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from modules.llm import LLMError, build_full_dataset_summary, get_llm_client, is_llm_available


class ProblemSuggestions(BaseModel):
    """3 to 5 suggested problem statements derived from the dataset profile."""

    suggestions: list[str] = Field(..., min_length=3, max_length=5)


class AnalysisBrief(BaseModel):
    """Structured analysis brief approved by the user before cleaning and analysis."""

    problem_statement: str
    business_goal: str
    kpis: list[str]
    audience: str
    time_period: str
    key_columns: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    approved: bool = False


def _offline_problem_suggestions(profile: dict[str, Any]) -> list[str]:
    """Generate 3-5 domain-agnostic problem statements from the dataset profile."""
    col_profiles = profile.get("column_profiles", [])
    metrics = [c["column"] for c in col_profiles if c["inferred_role"] in {"numeric_continuous", "numeric_discrete"}]
    dims = [c["column"] for c in col_profiles if c["inferred_role"] == "categorical"]
    dates = [c["column"] for c in col_profiles if c["inferred_role"] == "datetime"]

    primary_metric = metrics[0] if metrics else "key outcomes"
    secondary_metric = metrics[1] if len(metrics) > 1 else None
    primary_dim = dims[0] if dims else "segments"
    secondary_dim = dims[1] if len(dims) > 1 else None
    date_col = dates[0] if dates else None

    suggestions = [
        f"Which {primary_dim} segments drive the highest and lowest {primary_metric}, and where are the biggest performance gaps?",
        f"What are the primary factors and patterns associated with variations in {primary_metric} across the dataset?",
    ]

    if date_col:
        suggestions.append(
            f"How has {primary_metric} trended over {date_col}, and are there seasonal spikes or anomalies?"
        )
    else:
        suggestions.append(
            f"Are there extreme outliers or unusual clusters in {primary_metric} that require investigation?"
        )

    if secondary_metric and secondary_dim:
        suggestions.append(
            f"How do {primary_metric} and {secondary_metric} compare across {primary_dim} and {secondary_dim}?"
        )
    else:
        suggestions.append(
            f"How does record distribution vary across {primary_dim}, and which segments are underserved or over-concentrated?"
        )

    return suggestions[:5]


def suggest_problem_statements(
    profile: dict[str, Any], df: pd.DataFrame | None = None
) -> list[str]:
    """Suggest 3-5 possible problem statements from the dataset profile."""
    if not is_llm_available() or df is None:
        return _offline_problem_suggestions(profile)

    try:
        summary = build_full_dataset_summary(df, sample_rows=5)
        prompt = (
            "You are a senior data analyst helping a stakeholder frame their analysis.\n"
            "Based on the dataset summary below, suggest 3 to 5 specific, actionable business problem statements "
            "that can actually be answered with these columns.\n\n"
            f"Dataset summary:\n{json.dumps(summary, default=str)}"
        )
        result = get_llm_client().call_json(prompt, ProblemSuggestions)
        return result.suggestions
    except LLMError:
        return _offline_problem_suggestions(profile)
    except Exception:
        return _offline_problem_suggestions(profile)


def build_analysis_brief(
    problem_statement: str,
    business_goal: str,
    kpis: list[str] | str,
    audience: str,
    time_period: str,
    profile: dict[str, Any],
    approved: bool = False,
) -> AnalysisBrief:
    """Create a validated AnalysisBrief from user inputs and dataset profile."""
    if isinstance(kpis, str):
        kpi_list = [k.strip() for k in kpis.split(",") if k.strip()]
    else:
        kpi_list = [str(k).strip() for k in kpis if str(k).strip()]

    col_profiles = profile.get("column_profiles", [])
    key_cols = [
        c["column"]
        for c in col_profiles
        if c["inferred_role"] in {"numeric_continuous", "categorical", "datetime"}
    ][:8]

    limitations: list[str] = []
    if profile.get("missing_cells", 0) > 0:
        limitations.append(f"Dataset contains {profile['missing_cells']:,} missing cells ({profile['missing_pct']}%).")
    if profile.get("duplicate_rows", 0) > 0:
        limitations.append(f"Dataset contains {profile['duplicate_rows']:,} duplicate rows.")
    if profile.get("total_invalid_dates", 0) > 0:
        limitations.append(f"{profile['total_invalid_dates']:,} date entries could not be parsed.")

    return AnalysisBrief(
        problem_statement=problem_statement.strip(),
        business_goal=business_goal.strip() or "Understand key drivers and actionable opportunities.",
        kpis=kpi_list or ["Record Count"],
        audience=audience.strip() or "Business Stakeholders",
        time_period=time_period.strip() or "Full available dataset",
        key_columns=key_cols,
        limitations=limitations,
        approved=approved,
    )
