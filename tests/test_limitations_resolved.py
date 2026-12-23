"""Tests verifying resolution of all 5 remaining limitations, including >100k rows and >2,000 audit entries."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest

from modules.clean import (
    apply_cleaning_plan,
    export_audit_log_csv,
    export_audit_log_excel,
    load_full_audit_log,
    propose_cleaning_plan,
)
from modules.profile import profile_dataset
from modules.validation import parse_flexible_number, parse_number_words, validate_dataset, validate_date_series


def test_word_numbers_decimals_negatives_and_mixed_currency() -> None:
    cases = {
        "thirty": 30.0,
        "five": 5.0,
        "twenty five": 25.0,
        "one hundred": 100.0,
        "two hundred fifty": 250.0,
        "one thousand": 1000.0,
        "negative five": -5.0,
        "zero": 0.0,
        "twenty-one": 21.0,
        "three point five": 3.5,
        "₹1,200": 1200.0,
        "50,000": 50000.0,
        "45%": 45.0,
    }
    for raw, expected in cases.items():
        assert parse_flexible_number(raw) == expected

    # Ordinary text must NOT parse as number
    assert parse_number_words("thirty apples") is None
    assert parse_flexible_number("Indore") is None

    # Column-level parsing + post-parse age validation
    df = pd.DataFrame({
        "age": ["thirty", "twenty five", "negative five", "twenty-one"],
        "salary": ["₹1,200", "50,000", "one thousand", "two hundred fifty"],
        "city": ["Indore", "Bhopal", "Delhi", "Mumbai"],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    cleaned, log = apply_cleaning_plan(df, plan)

    assert list(cleaned["age"]) == [30.0, 25.0, -5.0, 21.0]
    assert list(cleaned["salary"]) == [1200.0, 50000.0, 1000.0, 250.0]
    assert list(cleaned["city"]) == ["Indore", "Bhopal", "Delhi", "Mumbai"]
    # Negative age flagged for manual review after conversion
    assert any(m.get("column") == "age" for m in log["manual_review_items"])


def test_ambiguous_date_inference_and_manual_override() -> None:
    # 1. DMY inferred from 15/04/2024
    s_dmy = pd.Series(["15/04/2024", "03/04/2024"])
    v_dmy = validate_date_series(s_dmy)
    assert v_dmy["inferred_format"] == "DMY"
    assert v_dmy["ambiguous_count"] == 0

    df_dmy = pd.DataFrame({"order_date": s_dmy, "val": [1, 2]})
    prof_dmy = profile_dataset(df_dmy, include_llm_summary=False)
    cleaned_dmy, _ = apply_cleaning_plan(df_dmy, propose_cleaning_plan(df_dmy, prof_dmy))
    assert cleaned_dmy.loc[1, "order_date"] == pd.Timestamp("2024-04-03")

    # 2. MDY inferred from 04/15/2024
    s_mdy = pd.Series(["04/15/2024", "03/04/2024"])
    v_mdy = validate_date_series(s_mdy)
    assert v_mdy["inferred_format"] == "MDY"
    assert v_mdy["ambiguous_count"] == 0

    df_mdy = pd.DataFrame({"order_date": s_mdy, "val": [1, 2]})
    prof_mdy = profile_dataset(df_mdy, include_llm_summary=False)
    cleaned_mdy, _ = apply_cleaning_plan(df_mdy, propose_cleaning_plan(df_mdy, prof_mdy))
    assert cleaned_mdy.loc[1, "order_date"] == pd.Timestamp("2024-03-04")

    # 3. Purely ambiguous -> never guessed, user can override to parse_dmy
    df_amb = pd.DataFrame({"order_date": ["03/04/2024", "05/06/2024"], "val": [1, 2]})
    prof_amb = profile_dataset(df_amb, include_llm_summary=False)
    plan_amb = propose_cleaning_plan(df_amb, prof_amb)
    assert plan_amb[0].approved is False
    # Simulate user selecting parse_dmy and approving
    plan_amb[0].method = "parse_dmy"
    plan_amb[0].approved = True
    cleaned_override, _ = apply_cleaning_plan(df_amb, plan_amb)
    assert cleaned_override.loc[0, "order_date"] == pd.Timestamp("2024-04-03")


def test_duplicate_pk_resolution_options() -> None:
    df = pd.DataFrame({
        "order_id": ["ORD-1", "ORD-1", "ORD-2", "ORD-3"],
        "updated_at": pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-02", "2024-01-03"]),
        "amount": [100.0, 150.0, 200.0, 300.0],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    pk_step = next(s for s in plan if s.action == "resolve_duplicate_pk")
    assert pk_step.approved is False  # Conflicting amounts -> not auto-deleted

    # User chooses keep_latest
    pk_step.method = "keep_latest"
    pk_step.approved = True
    cleaned_latest, log_latest = apply_cleaning_plan(df, plan)
    assert len(cleaned_latest) == 3
    assert float(cleaned_latest.loc[cleaned_latest["order_id"] == "ORD-1", "amount"].iloc[0]) == 150.0
    assert log_latest["audit_log_count"] >= 1


def test_cross_column_discrepancy_details_for_marketing_and_sports() -> None:
    mkt = pd.DataFrame({"impressions": [1000, 500], "clicks": [50, 25], "ctr": [5.0, 20.0]})
    val_mkt = validate_dataset(mkt)
    ctr_issue = next(i for i in val_mkt["issues"] if i["column"] == "ctr")
    assert ctr_issue["discrepancy_samples"][0]["expected"] == 5.0
    assert ctr_issue["discrepancy_samples"][0]["actual"] == 20.0

    sports = pd.DataFrame({
        "team": ["A", "B"],
        "player": ["P1", "P2"],
        "team_score": [3, 1],
        "opponent_score": [1, 2],
        "match_result": ["Loss", "Loss"],
    })
    val_sp = validate_dataset(sports)
    sp_issue = next(i for i in val_sp["issues"] if i["column"] == "match_result")
    assert sp_issue["discrepancy_samples"][0]["expected"] == "Win"
    assert sp_issue["discrepancy_samples"][0]["actual"] == "Loss"


def test_large_100k_rows_uncapped_streaming_audit_log_and_exports() -> None:
    n = 105_000
    df = pd.DataFrame({
        "record_id": [f"REC-{i:06d}" for i in range(n)],
        "city": ["  indore " if i % 10 == 0 else "Bhopal" for i in range(n)],  # 10,500 modifications!
        "value": np.arange(n, dtype=float),
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    cleaned, log = apply_cleaning_plan(df, plan)

    assert len(cleaned) == n
    assert log["audit_log_count"] >= 10_500
    full_entries = load_full_audit_log(log)
    assert len(full_entries) == log["audit_log_count"]

    csv_bytes = export_audit_log_csv(log)
    assert len(csv_bytes.splitlines()) == log["audit_log_count"] + 1  # header + all entries

    # Verify Excel export works on a >2,000 entry slice
    xlsx_bytes = export_audit_log_excel({
        "audit_log": full_entries[:2500],
    })
    parsed_xl = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name="Audit_Log")
    assert len(parsed_xl) == 2500


def test_currency_with_missing_values_does_not_crash_fill_missing() -> None:
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "revenue": ["₹1,200", "50,000", None, "200"],
    })
    prof = profile_dataset(df, include_llm_summary=False)
    plan = propose_cleaning_plan(df, prof)
    # Must propose fill_missing_numeric (not fill_missing_text) for parsed numeric column
    assert not any(s.action == "fill_missing_text" and s.column == "revenue" for s in plan)
    for s in plan:
        s.approved = True
    cleaned, _ = apply_cleaning_plan(df, plan)
    assert pd.api.types.is_numeric_dtype(cleaned["revenue"])
    assert cleaned["revenue"].isna().sum() == 0
