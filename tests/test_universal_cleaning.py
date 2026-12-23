"""Comprehensive Step 19 tests for the Universal Intelligent Data Cleaning Engine (17+ scenarios)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from modules.clean import apply_cleaning_plan, propose_cleaning_plan
from modules.ingest import load_json
from modules.profile import profile_dataset
from modules.validation import (
    detect_domains,
    detect_outliers_multimethod,
    detect_semantic_type,
    validate_dataset,
)


def test_1_clean_dataset_passes_100_percent() -> None:
    df = pd.DataFrame({
        "order_id": ["ORD-01", "ORD-02", "ORD-03", "ORD-04"],
        "region": ["North", "South", "East", "West"],
        "revenue": [100.0, 200.0, 150.0, 250.0],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    assert prof["domain_info"]["primary_domain"] == "Sales"
    plan = propose_cleaning_plan(df, prof)
    assert len(plan) == 0
    cleaned, log = apply_cleaning_plan(df, plan)
    assert log["is_100_percent_clean"] is True
    assert log["final_quality_score"] == 100.0
    pd.testing.assert_frame_equal(cleaned, df)


def test_2_missing_markers_and_audit_log() -> None:
    df = pd.DataFrame({
        "city": ["Indore", "N/A", "NULL", "-", "?", "  indore "],
        "amount": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    cleaned, log = apply_cleaning_plan(df, plan)

    assert cleaned["city"].isna().sum() == 0
    assert (cleaned["city"] == "Indore").sum() >= 2
    assert len(log["audit_log"]) > 0
    required_cols = {"row_id", "column_name", "original_value", "cleaned_value", "issue_type", "cleaning_action", "reason", "confidence_level", "status"}
    assert required_cols.issubset(log["audit_log"][0].keys())


def test_3_and_4_exact_duplicates_vs_duplicate_identifiers() -> None:
    df = pd.DataFrame({
        "employee_id": ["001", "001", "002", "003"],
        "name": ["Alice", "Alice", "Bob", "Carol"],
        "salary": [50000, 50000, 60000, 70000],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    assert prof["duplicate_rows"] == 1
    assert detect_semantic_type("employee_id", df["employee_id"], len(df)) == "Identifier"

    # Duplicate identifier with DIFFERENT values -> flagged for manual review, not silently deleted
    df_dup_id = pd.DataFrame({
        "employee_id": ["001", "001", "002", "003"],
        "name": ["Alice", "Alicia", "Bob", "Carol"],
        "salary": [50000, 55000, 60000, 70000],
    })
    prof2 = profile_dataset(df_dup_id, include_llm_summary=False)
    plan2 = propose_cleaning_plan(df_dup_id, prof2)
    assert any(s.action == "resolve_duplicate_pk" and s.column == "employee_id" and s.method == "manual_review" and not s.approved for s in plan2)
    cleaned2, log2 = apply_cleaning_plan(df_dup_id, plan2)
    assert len(cleaned2) == 4  # Not deleted!
    assert len(log2["manual_review_items"]) >= 1


def test_5_wrong_data_types_currency_percentage_leading_zeros() -> None:
    df = pd.DataFrame({
        "zip_code": ["00123", "00456", "00789", "00111"],
        "revenue": ["₹50,000", "50K", "₹25,000", "10000"],
        "margin_pct": ["45%", "30%", "25.5%", "10%"],
    })
    assert detect_semantic_type("zip_code", df["zip_code"], 4) == "Geographic information"
    assert detect_semantic_type("revenue", df["revenue"], 4) == "Currency"
    assert detect_semantic_type("margin_pct", df["margin_pct"], 4) == "Percentage"

    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    cleaned, _ = apply_cleaning_plan(df, plan)
    assert cleaned["zip_code"].iloc[0] == "00123"  # Leading zeros preserved!
    assert pd.api.types.is_numeric_dtype(cleaned["revenue"])
    assert cleaned["revenue"].iloc[1] == 50000.0
    assert pd.api.types.is_numeric_dtype(cleaned["margin_pct"])
    assert cleaned["margin_pct"].iloc[0] == 45.0


def test_6_invalid_and_ambiguous_dates() -> None:
    df = pd.DataFrame({
        "event_date": ["03/04/2024", "05/06/2024", "2024-01-15", "2024-02-30"],
        "metric": [10, 20, 30, 40],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    # Ambiguous DD/MM vs MM/DD dates must be flagged for manual review, NOT guessed!
    assert any(s.action == "parse_datetime" and s.method == "manual_review" and not s.approved for s in plan)
    cleaned, log = apply_cleaning_plan(df, plan)
    assert not pd.api.types.is_datetime64_any_dtype(cleaned["event_date"])
    assert log["is_100_percent_clean"] is False


def test_7_inconsistent_text_and_gender_standardization() -> None:
    df = pd.DataFrame({
        "city": ["indore ", "Indore", "INDORE", "Bhopal"],
        "gender": ["male", "Male", "M", "F"],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    cleaned, _ = apply_cleaning_plan(df, plan)
    assert set(cleaned["city"].unique()) == {"Indore", "Bhopal"}
    assert set(cleaned["gender"].unique()) == {"Male", "Female"}


def test_8_multimethod_outliers_flagged_not_deleted() -> None:
    vals = [10, 12, 11, 13, 12, 11, 10, 14, 12, 11, 13, 12, 10, 11, 12, 13, 11, 12, 10, 5000]
    s = pd.Series(vals)
    out = detect_outliers_multimethod(s)
    assert out["iqr_count"] >= 1
    assert out["zscore_count"] >= 1
    assert out["modified_zscore_count"] >= 1
    assert out["percentile_count"] >= 1

    df = pd.DataFrame({"id": range(len(vals)), "amount": vals})
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    cleaned, log = apply_cleaning_plan(df, plan)
    assert len(cleaned) == len(df)
    assert "amount_is_outlier" in cleaned.columns
    assert log["outliers_flagged"] >= 1


def test_9_to_12_domain_rule_validations() -> None:
    # 9. Finance: revenue - expenses != profit
    fin = pd.DataFrame({"revenue": [1000, 2000], "expenses": [400, 500], "profit": [600, 999]})
    val_fin = validate_dataset(fin)
    assert any(i["issue_type"] == "business_rule_violation" and i["column"] == "profit" for i in val_fin["issues"])

    # 10. HR: negative salary & hire_date > leave_date
    hr = pd.DataFrame({
        "employee_id": ["E1", "E2"],
        "salary": [50000, -1000],
        "hire_date": ["2024-05-01", "2023-01-01"],
        "leave_date": ["2024-01-01", "2024-01-01"],
    })
    val_hr = validate_dataset(hr)
    assert any(i["column"] == "salary" for i in val_hr["issues"])
    assert any(i["column"] == "leave_date" for i in val_hr["issues"])

    # 11. Marketing: clicks > impressions, conversions > clicks, ctr > 100
    mkt = pd.DataFrame({
        "impressions": [100, 200],
        "clicks": [150, 50],
        "conversions": [10, 60],
        "ctr": [150.0, 25.0],
    })
    val_mkt = validate_dataset(mkt)
    cols_flagged = {i["column"] for i in val_mkt["issues"]}
    assert {"clicks", "conversions", "ctr"}.issubset(cols_flagged)

    # 12. Sports: negative score
    sports = pd.DataFrame({"team": ["A", "B"], "player": ["P1", "P2"], "match_id": [1, 2], "score": [10, -3]})
    assert "Sports" in detect_domains(sports)["detected_domains"]
    val_sp = validate_dataset(sports)
    assert any(i["column"] == "score" for i in val_sp["issues"])


def test_13_to_17_unknown_mixed_empty_large_and_general_datasets() -> None:
    # 13 & 14 & 17: Unknown columns, mixed types, no obvious domain -> General Dataset
    gen = pd.DataFrame({
        "col_alpha": ["x", 123, "x", None],
        "col_beta": [1.5, 2.5, 3.5, 4.5],
    })
    dom = detect_domains(gen)
    assert dom["primary_domain"] == "General Dataset"
    prof_gen = profile_dataset(gen, include_llm_summary=False)
    cleaned_gen, log_gen = apply_cleaning_plan(gen, propose_cleaning_plan(gen, prof_gen))
    assert len(cleaned_gen) == 4
    assert isinstance(log_gen["final_quality_score"], float)

    # 15: Empty dataset
    empty_df = pd.DataFrame(columns=["a", "b"])
    prof_empty = profile_dataset(empty_df, include_llm_summary=False)
    assert prof_empty["rows"] == 0
    cleaned_empty, log_empty = apply_cleaning_plan(empty_df, propose_cleaning_plan(empty_df, prof_empty))
    assert cleaned_empty.empty
    assert log_empty["is_100_percent_clean"] is False

    # 16: Large dataset (10,000 rows)
    n = 10_000
    large_df = pd.DataFrame({
        "id": [f"ID-{i:05d}" for i in range(n)],
        "category": np.random.default_rng(42).choice(["A", "B", "  a "], size=n),
        "value": np.random.default_rng(42).normal(100, 15, size=n),
    })
    prof_large = profile_dataset(large_df, include_llm_summary=False)
    plan_large = propose_cleaning_plan(large_df, prof_large)
    cleaned_large, log_large = apply_cleaning_plan(large_df, plan_large)
    assert len(cleaned_large) == n
    assert log_large["audit_log_count"] > 2000  # Uncapped audit log!
    assert len(log_large["audit_log"]) == log_large["audit_log_count"]


def test_json_ingestion() -> None:
    payload = io.BytesIO(b'[{"id": "001", "val": 10}, {"id": "002", "val": 20}]')
    df = load_json(payload)
    assert len(df) == 2
    assert list(df.columns) == ["id", "val"]
