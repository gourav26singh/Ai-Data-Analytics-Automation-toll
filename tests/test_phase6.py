"""Phase 6 tests: optional ML applicability, baseline comparison, leakage checks, and small-data warnings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from modules.brief import AnalysisBrief
from modules.clean import clean_data
from modules.ml import assess_ml_applicability, check_data_leakage, train_and_evaluate_ml

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def test_ml_applicability_and_small_data_warning() -> None:
    sales_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "sales.csv"))

    descriptive_brief = AnalysisBrief(
        problem_statement="Summarize revenue by region",
        business_goal="Executive visibility",
        kpis=["Revenue"],
        audience="Leadership",
        time_period="2025",
    )
    res_desc = assess_ml_applicability(sales_df, descriptive_brief)
    assert res_desc["needed"] is False
    assert res_desc["too_small"] is False

    forecast_brief = AnalysisBrief(
        problem_statement="Forecast next quarter revenue",
        business_goal="Capacity planning",
        kpis=["Revenue"],
        audience="Finance",
        time_period="2025",
    )
    res_fc = assess_ml_applicability(sales_df, forecast_brief)
    assert res_fc["needed"] is True
    assert res_fc["suggested_task"] == "forecasting"

    tiny_df = sales_df.head(15)
    res_tiny = assess_ml_applicability(tiny_df, forecast_brief)
    assert res_tiny["too_small"] is True
    assert "15 rows" in (res_tiny["size_warning"] or "")

    with pytest.raises(ValueError, match="too small"):
        train_and_evaluate_ml(tiny_df, task="regression", target_col="revenue")


def test_leakage_detection_excludes_ids_and_collinear_features() -> None:
    sales_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "sales.csv"))
    sales_df["revenue_copy"] = sales_df["revenue"] * 1.0001

    safe, warnings = check_data_leakage(
        sales_df,
        target_col="revenue",
        candidate_features=["order_id", "customer_name", "units_sold", "revenue_copy"],
    )
    assert "order_id" not in safe
    assert "customer_name" not in safe
    assert "revenue_copy" not in safe
    assert "units_sold" in safe
    assert len(warnings) >= 3


def test_ml_models_across_all_three_datasets() -> None:
    # 1. Sales: regression + forecasting
    sales_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "sales.csv"))
    reg_res = train_and_evaluate_ml(sales_df, task="regression", target_col="revenue")
    assert "rmse" in reg_res["metrics"] and "baseline_rmse" in reg_res["metrics"]

    fc_res = train_and_evaluate_ml(sales_df, task="forecasting", target_col="revenue", date_col="order_date")
    assert "mae" in fc_res["metrics"] and "baseline_naive_mae" in fc_res["metrics"]

    # 2. HR: classification (attrition)
    hr_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "hr.csv"))
    clf_res = train_and_evaluate_ml(hr_df, task="classification", target_col="attrition")
    assert "accuracy" in clf_res["metrics"] and "baseline_accuracy" in clf_res["metrics"]

    # 3. Messy: clustering
    messy_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "messy.csv"))
    clu_res = train_and_evaluate_ml(messy_df, task="clustering")
    assert "silhouette_score" in clu_res["metrics"]
