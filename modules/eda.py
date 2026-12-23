"""Exploratory Data Analysis (EDA) recommendations and full-dataset computations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.llm import _is_pii_column


def _eda_categorical_columns(df: pd.DataFrame, num_cols: list[str], dt_cols: list[str]) -> list[str]:
    """Return meaningful grouping/segment columns, excluding IDs, PII, and high-cardinality keys."""
    n = max(len(df), 1)
    cats: list[str] = []
    for c in df.columns:
        if c in num_cols or c in dt_cols or str(c).endswith("_is_outlier"):
            continue
        if _is_pii_column(str(c)):
            continue
        nunique = int(df[c].nunique(dropna=True))
        if nunique > 50 or nunique < 2:
            continue
        cats.append(str(c))
    return cats
def _find_rfm_columns(df: pd.DataFrame) -> tuple[str, str, str] | None:
    """Check if dataset has (entity_id, date, monetary) columns suitable for RFM."""
    dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    if not dt_cols:
        return None

    num_cols = [
        c for c in df.select_dtypes(include="number").columns
        if not c.endswith("_is_outlier") and not c.endswith("_key")
    ]
    if not num_cols:
        return None

    id_candidates = [
        c for c in df.columns
        if any(tok in c.lower() for tok in ["customer", "client", "user", "member", "account", "employee"])
        and c not in dt_cols
        and c not in num_cols
    ]
    if not id_candidates:
        return None

    return id_candidates[0], dt_cols[0], num_cols[0]


def recommend_eda_analyses(
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    brief: Any | None = None,
) -> list[dict[str, Any]]:
    """Recommend applicable EDA analyses based on available column types."""
    num_cols = [c for c in df.select_dtypes(include="number").columns if not c.endswith("_is_outlier")]
    dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    cat_cols = _eda_categorical_columns(df, num_cols, dt_cols)

    recs: list[dict[str, Any]] = []

    if num_cols:
        recs.append({
            "id": "univariate",
            "label": "Univariate Distribution",
            "recommended": True,
            "reason": f"Inspect distribution and spread of `{num_cols[0]}`.",
        })
    elif cat_cols:
        recs.append({
            "id": "categorical_freq",
            "label": "Category Frequency Distribution",
            "recommended": True,
            "reason": f"Inspect top value counts in `{cat_cols[0]}`.",
        })
    if cat_cols and num_cols:
        recs.append({
            "id": "segmentation",
            "label": "Segment Comparison",
            "recommended": True,
            "reason": f"Compare `{num_cols[0]}` across `{cat_cols[0]}` segments.",
        })
    if len(num_cols) >= 2:
        recs.append({
            "id": "bivariate",
            "label": "Bivariate Relationship",
            "recommended": True,
            "reason": f"Explore relationship between `{num_cols[0]}` and `{num_cols[1]}`.",
        })
        recs.append({
            "id": "correlation",
            "label": "Correlation Matrix",
            "recommended": True,
            "reason": f"Quantify linear correlations across {len(num_cols)} numeric columns.",
        })
    if dt_cols and num_cols:
        recs.append({
            "id": "time_trend",
            "label": "Time Trend",
            "recommended": True,
            "reason": f"Track `{num_cols[0]}` over `{dt_cols[0]}`.",
        })
    if num_cols:
        recs.append({
            "id": "outlier",
            "label": "Outlier Analysis",
            "recommended": True,
            "reason": f"Identify extreme values and IQR bounds in `{num_cols[0]}`.",
        })
    if cat_cols and num_cols:
        recs.append({
            "id": "hypothesis_test",
            "label": "Two-Group Hypothesis Test",
            "recommended": False,
            "reason": f"Test whether `{num_cols[0]}` differs significantly between top 2 `{cat_cols[0]}` groups.",
        })

    rfm_cols = _find_rfm_columns(df)
    recs.append({
        "id": "cohort_rfm",
        "label": "Cohort / RFM Analysis",
        "recommended": rfm_cols is not None,
        "available": rfm_cols is not None,
        "reason": (
            f"Customer/entity RFM using `{rfm_cols[0]}`, `{rfm_cols[1]}`, `{rfm_cols[2]}`."
            if rfm_cols
            else "Not applicable: requires an entity/customer column, a datetime column, and a numeric metric."
        ),
    })

    return recs


def _welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Compute Welch's t-statistic and normal-approx two-sided p-value without scipy."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = math.sqrt((v1 / n1) + (v2 / n2))
    if se == 0:
        return 0.0, 1.0
    t_stat = (m1 - m2) / se
    p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return round(t_stat, 4), round(p_val, 6)


def run_eda_analyses(df: pd.DataFrame, selected_ids: list[str]) -> list[dict[str, Any]]:
    """Run selected EDA analyses on the full dataset, returning chart, key_numbers, and one_line_meaning."""
    num_cols = [c for c in df.select_dtypes(include="number").columns if not c.endswith("_is_outlier")]
    dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    cat_cols = _eda_categorical_columns(df, num_cols, dt_cols)

    results: list[dict[str, Any]] = []

    for analysis_id in selected_ids:
        if analysis_id == "univariate" and num_cols:
            col = num_cols[0]
            s = df[col].dropna()
            plot_df = df
            hist_title = f"Distribution of {col}"
            if len(s) >= 20:
                p01, p99 = float(s.quantile(0.01)), float(s.quantile(0.99))
                span = max(abs(p99 - p01), 1.0)
                if (p99 > 0 and float(s.max()) > p99 * 5) or float(s.min()) < p01 - 5 * span:
                    in_range = (df[col] >= p01) & (df[col] <= p99)
                    hidden_cnt = int((df[col].notna() & ~in_range).sum())
                    plot_df = df.loc[in_range]
                    hist_title = f"Distribution of {col} (1st–99th pct; {hidden_cnt} extreme outlier(s) hidden for readability)"

            fig = px.histogram(plot_df, x=col, nbins=35, title=hist_title, template="plotly_dark")
            key_nums = {
                "column": col,
                "count": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
            }
            skew_note = "right-skewed" if key_nums["mean"] > key_nums["median"] * 1.1 else "roughly symmetric"
            results.append({
                "id": "univariate",
                "title": f"Univariate Distribution: {col}",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"`{col}` has median {key_nums['median']:,.2f} and mean {key_nums['mean']:,.2f} ({skew_note}).",
            })

        elif analysis_id == "categorical_freq" and cat_cols:
            dim = cat_cols[0]
            vc = df[dim].astype(str).value_counts().head(15).reset_index()
            vc.columns = [dim, "count"]
            fig = px.bar(vc, x=dim, y="count", title=f"Top {dim} Frequencies", template="plotly_dark")
            key_nums = {
                "column": dim,
                "unique_values": int(df[dim].nunique(dropna=True)),
                "top_value": str(vc.iloc[0][dim]) if not vc.empty else "",
                "top_count": int(vc.iloc[0]["count"]) if not vc.empty else 0,
            }
            results.append({
                "id": "categorical_freq",
                "title": f"Category Frequency: {dim}",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"`{key_nums['top_value']}` is the most frequent `{dim}` ({key_nums['top_count']:,} records).",
            })

        elif analysis_id == "segmentation" and cat_cols and num_cols:
            dim = cat_cols[0]
            metric = num_cols[0]
            grouped = (
                df.groupby(dim, dropna=False)[metric]
                .agg(["count", "sum", "mean"])
                .reset_index()
                .sort_values("sum", ascending=False)
                .head(15)
            )
            fig = px.bar(grouped, x=dim, y="sum", title=f"Total {metric} by {dim}", template="plotly_dark")
            top_row = grouped.iloc[0]
            bot_row = grouped.iloc[-1]
            key_nums = {
                "dimension": dim,
                "metric": metric,
                "top_segment": str(top_row[dim]),
                "top_sum": round(float(top_row["sum"]), 2),
                "bottom_segment": str(bot_row[dim]),
                "bottom_sum": round(float(bot_row["sum"]), 2),
                "segments_shown": int(len(grouped)),
            }
            results.append({
                "id": "segmentation",
                "title": f"Segmentation: {metric} by {dim}",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"`{key_nums['top_segment']}` leads `{dim}` with {key_nums['top_sum']:,.2f} total `{metric}`.",
            })

        elif analysis_id == "bivariate" and len(num_cols) >= 2:
            x_col, y_col = num_cols[0], num_cols[1]
            corr_val = float(df[[x_col, y_col]].corr().iloc[0, 1])
            fig = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}", template="plotly_dark")
            key_nums = {"x": x_col, "y": y_col, "pearson_r": round(corr_val, 4)}
            results.append({
                "id": "bivariate",
                "title": f"Bivariate: {x_col} vs {y_col}",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"`{x_col}` and `{y_col}` show a Pearson correlation of r = {key_nums['pearson_r']} (association, not causation).",
            })

        elif analysis_id == "correlation" and len(num_cols) >= 2:
            corr_mat = df[num_cols].corr(numeric_only=True)
            fig = px.imshow(corr_mat, text_auto=True, title="Numeric Correlation Matrix", aspect="auto", template="plotly_dark")
            pairs = []
            for i, c1 in enumerate(corr_mat.columns):
                for c2 in corr_mat.columns[i + 1 :]:
                    val = corr_mat.loc[c1, c2]
                    if pd.notna(val):
                        pairs.append((abs(float(val)), float(val), str(c1), str(c2)))
            pairs.sort(reverse=True)
            top_pair = pairs[0] if pairs else (0.0, 0.0, "", "")
            key_nums = {
                "strongest_pair": f"{top_pair[2]} & {top_pair[3]}",
                "strongest_r": round(top_pair[1], 4),
            }
            results.append({
                "id": "correlation",
                "title": "Correlation Matrix",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"Strongest linear relationship is between `{key_nums['strongest_pair']}` (r = {key_nums['strongest_r']}).",
            })

        elif analysis_id == "time_trend" and dt_cols and num_cols:
            dt_col = dt_cols[0]
            metric = num_cols[0]
            ts = df[[dt_col, metric]].dropna().copy()
            ts["period"] = pd.to_datetime(ts[dt_col]).dt.to_period("M").dt.to_timestamp()
            agg = ts.groupby("period")[metric].sum().reset_index().sort_values("period")
            fig = px.line(agg, x="period", y=metric, markers=True, title=f"{metric} Over Time (Monthly)", template="plotly_dark")
            first_v = float(agg[metric].iloc[0]) if not agg.empty else 0.0
            last_v = float(agg[metric].iloc[-1]) if not agg.empty else 0.0
            pct_chg = round(((last_v - first_v) / abs(first_v)) * 100, 2) if first_v != 0 else 0.0
            key_nums = {
                "periods": int(len(agg)),
                "first_period_value": round(first_v, 2),
                "last_period_value": round(last_v, 2),
                "pct_change": pct_chg,
            }
            direction = "increased" if pct_chg > 0 else ("decreased" if pct_chg < 0 else "remained flat")
            results.append({
                "id": "time_trend",
                "title": f"Time Trend: {metric}",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"`{metric}` {direction} by {abs(pct_chg)}% from the first to the last period.",
            })

        elif analysis_id == "outlier" and num_cols:
            col = num_cols[0]
            s = df[col].dropna()
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            out_count = int(((s < low) | (s > high)).sum())
            fig = px.box(df, y=col, title=f"Outlier Spread: {col}", template="plotly_dark")
            key_nums = {
                "column": col,
                "outlier_count": out_count,
                "iqr_low": round(low, 2),
                "iqr_high": round(high, 2),
            }
            results.append({
                "id": "outlier",
                "title": f"Outlier Analysis: {col}",
                "chart": fig,
                "key_numbers": key_nums,
                "one_line_meaning": f"`{col}` has {out_count} IQR outlier(s) outside [{key_nums['iqr_low']:,.2f}, {key_nums['iqr_high']:,.2f}].",
            })

        elif analysis_id == "hypothesis_test" and cat_cols and num_cols:
            dim = cat_cols[0]
            metric = num_cols[0]
            top2 = df[dim].value_counts().head(2).index.tolist()
            if len(top2) == 2:
                g1 = df.loc[df[dim] == top2[0], metric].dropna().to_numpy(dtype=float)
                g2 = df.loc[df[dim] == top2[1], metric].dropna().to_numpy(dtype=float)
                t_stat, p_val = _welch_t_test(g1, g2)
                sub = df[df[dim].isin(top2)]
                fig = px.box(sub, x=dim, y=metric, title=f"{metric}: {top2[0]} vs {top2[1]}", template="plotly_dark")
                key_nums = {
                    "group_1": str(top2[0]),
                    "group_1_mean": round(float(np.mean(g1)), 2) if len(g1) else 0.0,
                    "group_2": str(top2[1]),
                    "group_2_mean": round(float(np.mean(g2)), 2) if len(g2) else 0.0,
                    "t_stat": t_stat,
                    "p_value": p_val,
                }
                sig = "statistically significant (p < 0.05)" if p_val < 0.05 else "not statistically significant (p >= 0.05)"
                results.append({
                    "id": "hypothesis_test",
                    "title": f"Hypothesis Test: {top2[0]} vs {top2[1]}",
                    "chart": fig,
                    "key_numbers": key_nums,
                    "one_line_meaning": f"Difference in `{metric}` between `{top2[0]}` and `{top2[1]}` is {sig} (p = {p_val}).",
                })

        elif analysis_id == "cohort_rfm":
            rfm_cols = _find_rfm_columns(df)
            if rfm_cols:
                id_col, dt_col, mon_col = rfm_cols
                work = df[[id_col, dt_col, mon_col]].dropna().copy()
                work[dt_col] = pd.to_datetime(work[dt_col])
                ref_date = work[dt_col].max() + pd.Timedelta(days=1)
                rfm = work.groupby(id_col).agg(
                    recency_days=(dt_col, lambda s: int((ref_date - s.max()).days)),
                    frequency=(dt_col, "count"),
                    monetary=(mon_col, "sum"),
                ).reset_index()
                fig = px.scatter(rfm, x="recency_days", y="monetary", size="frequency", title="RFM Customer Segmentation", template="plotly_dark")
                key_nums = {
                    "entities": int(len(rfm)),
                    "median_recency_days": round(float(rfm["recency_days"].median()), 1),
                    "median_frequency": round(float(rfm["frequency"].median()), 1),
                    "median_monetary": round(float(rfm["monetary"].median()), 2),
                }
                results.append({
                    "id": "cohort_rfm",
                    "title": "RFM Segmentation",
                    "chart": fig,
                    "key_numbers": key_nums,
                    "one_line_meaning": f"Across {key_nums['entities']} entities, median recency is {key_nums['median_recency_days']} days and median monetary value is {key_nums['median_monetary']:,.2f}.",
                })

    return results
