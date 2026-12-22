"""Phase 1 tests covering bug fixes, ingestion, cleaning, LLM safety, and charting across 3 datasets."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel

from modules.clean import clean_data, is_text_series
from modules.ingest import (
    ReadOnlySQLError,
    load_csv,
    load_excel_sheets,
    load_sqlite,
    load_sqlite_database,
    load_uploaded_files,
    validate_readonly_sql,
)
from modules.insights import (
    _aggregation_from_query,
    _deterministic_chart_plan,
    _sort_direction,
    build_chart,
    chat_with_data,
    explain_chart,
    generate_ai_chart,
    generate_ai_insights,
)
from modules.llm import (
    LLMClient,
    LLMError,
    LLMValidationError,
    build_full_dataset_summary,
    mask_pii_dataframe,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class _FakeUpload:
    def __init__(self, path: Path) -> None:
        self.name = path.name
        self._buf = io.BytesIO(path.read_bytes())

    def seek(self, pos: int) -> None:
        self._buf.seek(pos)

    def read(self, *args, **kwargs):
        return self._buf.read(*args, **kwargs)


@pytest.mark.parametrize("filename", ["sales.csv", "hr.csv", "messy.csv"])
def test_clean_data_preserves_raw_and_handles_all_datasets(filename: str) -> None:
    df_raw = pd.read_csv(SAMPLE_DIR / filename)
    raw_snapshot = df_raw.copy(deep=True)

    cleaned, report = clean_data(df_raw, remove_duplicates=True)

    # Raw DataFrame must remain untouched
    pd.testing.assert_frame_equal(df_raw, raw_snapshot)
    assert report["rows_before"] == len(df_raw)
    assert report["missing_after"] <= report["missing_before"]
    assert report["duplicates_after"] == 0
    assert isinstance(report["steps"], list)


def test_clean_preserves_gender_variants_and_non_date_columns_with_date_in_name() -> None:
    hr_df = pd.read_csv(SAMPLE_DIR / "hr.csv")
    cleaned, _ = clean_data(hr_df)

    # Bug fix: "male" and "F" must NOT be turned into "Unknown"
    genders = set(cleaned["gender"].dropna().unique())
    assert "male" in genders
    assert "F" in genders
    assert "Male" in genders

    # Bug fix: "Updated By" has "date" in its name ("updated_by"), must NOT become datetime64
    assert not pd.api.types.is_datetime64_any_dtype(cleaned["updated_by"])
    assert "Admin_Alice" in set(cleaned["updated_by"].unique())

    # Genuine date column IS parsed as datetime
    assert pd.api.types.is_datetime64_any_dtype(cleaned["hire_date"])


def test_clean_works_with_pandas_string_dtype() -> None:
    # Simulate pandas 3.0 StringDtype / string[python] columns
    df = pd.DataFrame(
        {
            "category": pd.Series(["  Alpha ", pd.NA, "Beta"], dtype="string"),
            "Updated By": pd.Series(["Alice", "Bob", None], dtype="string"),
            "amount": pd.Series([10.0, None, 30.0], dtype="float64"),
        }
    )
    assert is_text_series(df["category"])
    cleaned, report = clean_data(df)
    assert cleaned["category"].isna().sum() == 0
    assert cleaned.loc[0, "category"] == "Alpha"
    assert cleaned.loc[1, "category"] == "Unknown"
    assert cleaned.loc[1, "amount"] == 20.0
    assert report["missing_after"] == 0


def test_keyword_matching_uses_word_boundaries() -> None:
    # Bug fix: "minutes" must NOT trigger "min" sort or aggregation
    assert _sort_direction("average duration_minutes by region") is None
    assert _aggregation_from_query("average duration_minutes by region") == "mean"
    assert _aggregation_from_query("total wait_minutes by category") == "sum"

    # Explicit "min" still works
    assert _sort_direction("min revenue by region") == "asc"
    assert _aggregation_from_query("min revenue by region") == "min"


def test_full_dataset_summary_uses_all_rows_and_masks_pii() -> None:
    sales_df = pd.read_csv(SAMPLE_DIR / "sales.csv")
    assert len(sales_df) == 120

    summary = build_full_dataset_summary(sales_df, sample_rows=5)
    assert summary["rows"] == 120

    # Verify numeric aggregate matches full 120-row sum (not just head(50))
    full_sum = round(float(sales_df["revenue"].sum()), 4)
    head50_sum = round(float(sales_df.head(50)["revenue"].sum()), 4)
    assert summary["column_aggregates"]["revenue"]["stats"]["sum"] == full_sum
    assert full_sum != head50_sum

    # Verify PII masking in sample rows
    masked = mask_pii_dataframe(sales_df, max_rows=5)
    assert all(val == "[MASKED]" for val in masked["customer_name"])
    assert all(val == "***@***.***" for val in masked["customer_email"])
    assert all(val == "[MASKED]" for val in masked["order_id"])


def test_sql_readonly_validation_and_sqlite_readonly_mode(tmp_path: Path) -> None:
    # Reject destructive or multi-statement queries
    for bad_sql in [
        "DELETE FROM items",
        "DROP TABLE items",
        "UPDATE items SET x = 1",
        "INSERT INTO items VALUES (1)",
        "SELECT * FROM items; DROP TABLE items;",
        "PRAGMA writable_schema = ON",
        "",
    ]:
        with pytest.raises(ReadOnlySQLError):
            validate_readonly_sql(bad_sql)

    # Allow read-only SELECT / WITH
    assert validate_readonly_sql("SELECT * FROM items LIMIT 10").startswith("SELECT")
    assert validate_readonly_sql("WITH cte AS (SELECT 1) SELECT * FROM cte").startswith("WITH")

    # Test actual SQLite read-only connection
    db_file = tmp_path / "test.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE sales (id INTEGER, revenue REAL)")
        conn.execute("INSERT INTO sales VALUES (1, 100.5), (2, 200.0)")
        conn.commit()

    df = load_sqlite(str(db_file), "SELECT * FROM sales")
    assert len(df) == 2
    tables = load_sqlite_database(str(db_file))
    assert "sales" in tables and len(tables["sales"]) == 2


def test_ingest_uploaded_files_and_excel_sheets(tmp_path: Path) -> None:
    # Multi-CSV upload
    uploads = [_FakeUpload(SAMPLE_DIR / "sales.csv"), _FakeUpload(SAMPLE_DIR / "hr.csv")]
    combined = load_uploaded_files(uploads)
    assert "source_file" in combined.columns
    assert len(combined) == 220

    # Single CSV
    df_csv = load_csv(SAMPLE_DIR / "messy.csv")
    assert len(df_csv) == 80

    # Multi-sheet Excel
    xlsx_path = tmp_path / "multi.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.read_csv(SAMPLE_DIR / "sales.csv").head(10).to_excel(writer, sheet_name="Sales", index=False)
        pd.read_csv(SAMPLE_DIR / "hr.csv").head(10).to_excel(writer, sheet_name="HR", index=False)

    sheets = load_excel_sheets(xlsx_path)
    assert set(sheets.keys()) == {"Sales", "HR"}


@pytest.mark.parametrize("filename,query", [
    ("sales.csv", "top 5 revenue by region"),
    ("hr.csv", "average salary by department"),
    ("messy.csv", "total amount by category"),
])
def test_chart_building_and_offline_insights_across_datasets(filename: str, query: str) -> None:
    raw = pd.read_csv(SAMPLE_DIR / filename)
    cleaned, _ = clean_data(raw)

    fig, plan = generate_ai_chart(cleaned, query, return_config=True)
    assert plan is not None
    assert fig is not None
    assert build_chart(cleaned, plan) is not None

    # Offline fallback works even without API key
    insights_text = generate_ai_insights(cleaned)
    assert isinstance(insights_text, str) and len(insights_text) > 0

    chat_text = chat_with_data(cleaned, "What is the total row count?")
    assert isinstance(chat_text, str) and len(chat_text) > 0

    exp_text = explain_chart(cleaned, query, plan)
    assert isinstance(exp_text, str) and len(exp_text) > 0


def test_llm_client_json_validation_and_missing_key_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = LLMClient(api_key="")
    with pytest.raises(LLMError):
        client.call_text("hello")

    class _DemoSchema(BaseModel):
        answer: int

    # Mock call_text to test schema validation
    monkeypatch.setattr(client, "call_text", lambda *args, **kwargs: '```json\n{"answer": 42}\n```')
    parsed = client.call_json("give 42", _DemoSchema)
    assert parsed.answer == 42

    monkeypatch.setattr(client, "call_text", lambda *args, **kwargs: '{"answer": "not_an_int"}')
    with pytest.raises(LLMValidationError):
        client.call_json("bad", _DemoSchema)


def test_chart_plan_for_minutes_query_uses_mean_not_min() -> None:
    sales_df = clean_data(pd.read_csv(SAMPLE_DIR / "sales.csv"))[0]
    plan = _deterministic_chart_plan(sales_df, "average duration_minutes by region")
    assert plan is not None
    assert plan["aggregation"] == "mean"
    assert plan["sort"] is None
    assert plan["y"] == "duration_minutes"
