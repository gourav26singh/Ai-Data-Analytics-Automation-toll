"""Phase 2 tests: profiling, problem brief, approval-gated cleaning, multi-sheet Excel, and joins."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from modules.brief import AnalysisBrief, build_analysis_brief, suggest_problem_statements
from modules.clean import apply_cleaning_plan, propose_cleaning_plan, replay_cleaning_plan
from modules.ingest import join_tables, load_uploaded_tables
from modules.profile import profile_dataset

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class _FakeUpload(io.BytesIO):
    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name


@pytest.mark.parametrize("filename", ["sales.csv", "hr.csv", "messy.csv"])
def test_profile_and_brief_across_all_datasets(filename: str) -> None:
    df = pd.read_csv(SAMPLE_DIR / filename)
    prof = profile_dataset(df, include_llm_summary=False)

    assert prof["rows"] == len(df)
    assert prof["columns"] == df.shape[1]
    assert 0.0 <= prof["quality_score"] <= 100.0
    assert isinstance(prof["plain_language_summary"], str) and len(prof["plain_language_summary"]) > 20
    assert len(prof["column_profiles"]) == df.shape[1]

    suggestions = suggest_problem_statements(prof, df=None)
    assert 3 <= len(suggestions) <= 5

    brief = build_analysis_brief(
        problem_statement=suggestions[0],
        business_goal="Improve operational performance",
        kpis=["Revenue", "Count"],
        audience="Leadership",
        time_period="2024-2025",
        profile=prof,
        approved=True,
    )
    assert isinstance(brief, AnalysisBrief)
    assert brief.approved is True


def test_profile_detects_messy_anomalies_and_ignores_updated_by() -> None:
    messy_df = pd.read_csv(SAMPLE_DIR / "messy.csv")
    prof = profile_dataset(messy_df, include_llm_summary=False)

    assert prof["duplicate_rows"] == 5
    assert prof["total_invalid_dates"] > 0
    assert prof["total_outliers"] >= 1
    assert prof["inconsistent_category_columns"] >= 1

    col_map = {c["column"]: c for c in prof["column_profiles"]}
    assert col_map["signup_date"]["inferred_role"] == "datetime"
    assert col_map["signup_date"]["invalid_dates_count"] > 0
    assert col_map["Updated By"]["inferred_role"] != "datetime"
    assert col_map["amount"]["outlier_count"] >= 1


def test_approval_gated_cleaning_flags_outliers_and_respects_rejections() -> None:
    messy_df = pd.read_csv(SAMPLE_DIR / "messy.csv")
    raw_snapshot = messy_df.copy(deep=True)
    prof = profile_dataset(messy_df, include_llm_summary=False)
    plan = propose_cleaning_plan(messy_df, prof)

    assert len(plan) > 0
    outlier_steps = [s for s in plan if s.action == "flag_outliers"]
    assert len(outlier_steps) >= 1

    # Reject duplicate removal, approve everything else
    for step in plan:
        if step.action == "remove_duplicates":
            step.approved = False

    cleaned, log = apply_cleaning_plan(messy_df, plan)

    # Raw data untouched
    pd.testing.assert_frame_equal(messy_df, raw_snapshot)

    # Duplicates were NOT removed because we rejected that step
    assert log["rows_after"] == len(messy_df)
    assert len(log["skipped_steps"]) >= 1

    # Outliers were flagged, not deleted
    assert "amount_is_outlier" in cleaned.columns
    assert cleaned["amount_is_outlier"].sum() >= 1

    # Replayable on a fresh slice
    replayed_df, replay_log = replay_cleaning_plan(messy_df.head(35), log["replayable_plan"])
    assert "amount_is_outlier" in replayed_df.columns
    assert replay_log["rows_after"] == 35


def test_multi_sheet_excel_and_table_join(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "workbook.xlsx"
    orders = pd.DataFrame({"order_id": [1, 2, 3], "cust_id": [10, 20, 30], "amount": [100, 200, 300]})
    customers = pd.DataFrame({"cust_id": [10, 20], "segment": ["SMB", "Enterprise"]})

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        orders.to_excel(writer, sheet_name="Orders", index=False)
        customers.to_excel(writer, sheet_name="Customers", index=False)

    upload = _FakeUpload("workbook.xlsx", xlsx_path.read_bytes())
    tables = load_uploaded_tables([upload])
    assert set(tables.keys()) == {"workbook.xlsx :: Orders", "workbook.xlsx :: Customers"}

    joined, meta = join_tables(
        tables["workbook.xlsx :: Orders"],
        tables["workbook.xlsx :: Customers"],
        left_on="cust_id",
        right_on="cust_id",
        how="left",
    )
    assert meta["joined_rows"] == 3
    assert "segment" in joined.columns
