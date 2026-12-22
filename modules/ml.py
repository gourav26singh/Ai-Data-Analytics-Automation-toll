"""Optional scikit-learn ML workflows: applicability check, leakage detection, baseline comparison, and metrics."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modules.llm import _is_pii_column

MLTask = Literal["classification", "regression", "forecasting", "clustering"]


def assess_ml_applicability(df: pd.DataFrame, brief: Any | None = None) -> dict[str, Any]:
    """Check whether the problem statement calls for ML and whether dataset size is sufficient."""
    brief_dict = brief.model_dump() if hasattr(brief, "model_dump") else (brief or {})
    text = f"{brief_dict.get('problem_statement', '')} {brief_dict.get('business_goal', '')}".lower()

    suggested_task: MLTask | None = None
    reason = "The analysis brief appears descriptive/exploratory and does not explicitly require ML."

    if re.search(r"\b(?:forecast|forecasting|future|next month|next quarter|time series)\b", text):
        suggested_task = "forecasting"
        reason = "The brief asks for forecasting/future projection."
    elif re.search(r"\b(?:classify|classification|churn|attrition|predict whether|likelihood|risk)\b", text):
        suggested_task = "classification"
        reason = "The brief asks to classify or predict a categorical outcome."
    elif re.search(r"\b(?:predict|regression|estimate|driver|drivers of)\b", text):
        suggested_task = "regression"
        reason = "The brief asks to predict or quantify drivers of a numeric outcome."
    elif re.search(r"\b(?:cluster|clustering|persona|archetype|unsupervised)\b", text):
        suggested_task = "clustering"
        reason = "The brief asks for unsupervised grouping/clustering."

    n_rows = int(len(df))
    too_small = n_rows < 30
    size_warning: str | None = None
    if too_small:
        size_warning = (
            f"Dataset has only {n_rows} rows (minimum 30 recommended). "
            "ML models on very small datasets overfit easily and cannot generalize reliably."
        )
    elif n_rows < 100:
        size_warning = (
            f"Dataset has {n_rows} rows (<100). Treat cross-validation/test metrics cautiously."
        )

    return {
        "needed": suggested_task is not None,
        "suggested_task": suggested_task,
        "reason": reason,
        "n_rows": n_rows,
        "too_small": too_small,
        "size_warning": size_warning,
    }


def check_data_leakage(
    df: pd.DataFrame,
    target_col: str | None,
    candidate_features: list[str],
) -> tuple[list[str], list[str]]:
    """Detect and exclude likely data-leakage or identifier columns from features."""
    safe_features: list[str] = []
    warnings: list[str] = []

    target_is_num = bool(target_col and target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]))
    n_rows = max(len(df), 1)

    for col in candidate_features:
        if col == target_col:
            continue
        if _is_pii_column(col) or col.endswith("_key") or col.endswith("_is_outlier"):
            warnings.append(f"Excluded `{col}` (identifier/PII/derived flag that could leak target or overfit).")
            continue
        if df[col].nunique(dropna=True) == n_rows and not pd.api.types.is_float_dtype(df[col]):
            warnings.append(f"Excluded `{col}` (100% unique values — behaves like a row ID).")
            continue
        if target_col and target_col.lower() in col.lower():
            warnings.append(f"Potential leakage warning: feature `{col}` name overlaps with target `{target_col}`.")
        if target_is_num and pd.api.types.is_numeric_dtype(df[col]):
            corr = df[[col, target_col]].corr().iloc[0, 1]
            if pd.notna(corr) and abs(float(corr)) >= 0.98:
                warnings.append(
                    f"Excluded `{col}` (|r| = {abs(float(corr)):.3f} >= 0.98 with `{target_col}` — likely target leakage)."
                )
                continue
        safe_features.append(col)

    return safe_features, warnings


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols and not pd.api.types.is_datetime64_any_dtype(X[c])]

    transformers = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_and_evaluate_ml(
    df: pd.DataFrame,
    task: MLTask,
    target_col: str | None = None,
    date_col: str | None = None,
) -> dict[str, Any]:
    """Train a scikit-learn model, compare against a simple baseline, and return metrics & warnings."""
    if len(df) < 20:
        raise ValueError(f"Dataset too small for ML ({len(df)} rows; need at least 20).")

    if task == "clustering":
        num_cols = [
            c for c in df.select_dtypes(include="number").columns
            if not _is_pii_column(c) and not c.endswith("_key") and not c.endswith("_is_outlier")
        ]
        if len(num_cols) < 2:
            raise ValueError("Clustering requires at least 2 numeric non-ID columns.")
        X = SimpleImputer(strategy="median").fit_transform(df[num_cols])
        X_scaled = StandardScaler().fit_transform(X)
        k = min(3, len(df) - 1)
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else 0.0
        counts = pd.Series(labels).value_counts().sort_index().to_dict()
        return {
            "task": "clustering",
            "model_name": f"KMeans (k={k})",
            "features_used": num_cols,
            "leakage_warnings": [],
            "metrics": {"silhouette_score": round(sil, 4), "cluster_sizes": {int(k_): int(v) for k_, v in counts.items()}},
            "baseline_comparison": "Clustering is unsupervised; silhouette > 0.25 suggests meaningful separation.",
        }

    if task == "forecasting":
        dt_cols = [date_col] if date_col else df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
        if not dt_cols or not target_col or target_col not in df.columns:
            raise ValueError("Forecasting requires a datetime column and a numeric target column.")
        work = df[[dt_cols[0], target_col]].dropna().copy()
        work[dt_cols[0]] = pd.to_datetime(work[dt_cols[0]])
        work = work.sort_values(dt_cols[0]).reset_index(drop=True)
        if len(work) < 20:
            raise ValueError("Not enough non-null time-ordered rows for forecasting (need >= 20).")

        work["t_idx"] = np.arange(len(work))
        work["lag_1"] = work[target_col].shift(1)
        work = work.dropna().reset_index(drop=True)
        split = int(len(work) * 0.8)
        train_df, test_df = work.iloc[:split], work.iloc[split:]

        X_train, y_train = train_df[["t_idx", "lag_1"]], train_df[target_col]
        X_test, y_test = test_df[["t_idx", "lag_1"]], test_df[target_col]

        model = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        baseline_preds = X_test["lag_1"].to_numpy()

        mae = float(mean_absolute_error(y_test, preds))
        base_mae = float(mean_absolute_error(y_test, baseline_preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        return {
            "task": "forecasting",
            "model_name": "Ridge Time-Series (Lag-1 + Trend)",
            "features_used": ["t_idx", "lag_1"],
            "leakage_warnings": ["Used chronological 80/20 split (no random shuffle) to prevent temporal leakage."],
            "metrics": {"mae": round(mae, 4), "rmse": round(rmse, 4), "baseline_naive_mae": round(base_mae, 4)},
            "baseline_comparison": (
                f"Model MAE ({mae:,.2f}) vs Naive Last-Value Baseline MAE ({base_mae:,.2f})."
            ),
        }

    if not target_col or target_col not in df.columns:
        raise ValueError("Please select a valid target column.")

    work = df.dropna(subset=[target_col]).copy()
    dt_cols = work.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    candidate_features = [c for c in work.columns if c != target_col and c not in dt_cols]
    safe_features, leakage_warnings = check_data_leakage(work, target_col, candidate_features)
    if not safe_features:
        raise ValueError("No valid non-leaking feature columns remain for training.")

    X = work[safe_features]
    y = work[target_col]

    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pre = _build_preprocessor(X_train)

    if task == "classification":
        clf = Pipeline([("pre", pre), ("model", RandomForestClassifier(n_estimators=60, random_state=42))])
        base = DummyClassifier(strategy="most_frequent")
        clf.fit(X_train, y_train)
        base.fit(X_train, y_train)
        preds = clf.predict(X_test)
        base_preds = base.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        base_acc = float(accuracy_score(y_test, base_preds))
        return {
            "task": "classification",
            "model_name": "RandomForestClassifier",
            "features_used": safe_features,
            "leakage_warnings": leakage_warnings,
            "metrics": {
                "accuracy": round(acc, 4),
                "f1_weighted": round(f1, 4),
                "baseline_accuracy": round(base_acc, 4),
            },
            "baseline_comparison": f"Model Accuracy ({acc:.1%}) vs Majority-Class Baseline ({base_acc:.1%}).",
        }

    # Regression
    reg = Pipeline([("pre", pre), ("model", RandomForestRegressor(n_estimators=60, random_state=42))])
    base_reg = DummyRegressor(strategy="mean")
    reg.fit(X_train, y_train)
    base_reg.fit(X_train, y_train)
    preds = reg.predict(X_test)
    base_preds = base_reg.predict(X_test)

    rmse = float(root_mean_squared_error(y_test, preds))
    base_rmse = float(root_mean_squared_error(y_test, base_preds))
    r2 = float(r2_score(y_test, preds)) if len(y_test) >= 2 else 0.0
    return {
        "task": "regression",
        "model_name": "RandomForestRegressor",
        "features_used": safe_features,
        "leakage_warnings": leakage_warnings,
        "metrics": {
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "baseline_rmse": round(base_rmse, 4),
        },
        "baseline_comparison": f"Model RMSE ({rmse:,.2f}) vs Mean Baseline RMSE ({base_rmse:,.2f}).",
    }
