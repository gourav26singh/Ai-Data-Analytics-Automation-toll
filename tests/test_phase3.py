"""Phase 3 tests: ETL/Transform, star schema, EDA recommendations/runs, and impact-ranked insights."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from modules.clean import clean_data
from modules.eda import recommend_eda_analyses, run_eda_analyses
from modules.insights import RankedInsight, generate_ranked_insights
from modules.transform import (
    TransformStep,
    apply_transform_pipeline,
    build_star_schema,
    export_to_excel_bytes,
    export_to_sqlite,
    replay_transform_pipeline,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def test_transform_pipeline_replay_and_exports(tmp_path: Path) -> None:
    sales_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "sales.csv"))

    steps = [
        TransformStep(
            id="t1",
            operation="derived_arithmetic",
            params={"new_column": "rev_per_min", "left_column": "revenue", "operator": "divide", "right_column": "duration_minutes"},
            reason="Revenue per minute",
        ),
        TransformStep(
            id="t2",
            operation="extract_date_part",
            params={"source_column": "order_date", "part": "month"},
            reason="Month extraction",
        ),
        TransformStep(
            id="t3",
            operation="filter_rows",
            params={"column": "units_sold", "operator": ">=", "value": 5},
            reason="Keep orders >= 5 units",
        ),
    ]

    t_df, log = apply_transform_pipeline(sales_df, steps)
    assert "rev_per_min" in t_df.columns
    assert "order_date_month" in t_df.columns
    assert (t_df["units_sold"] >= 5).all()
    assert len(log["executed_steps"]) == 3

    # Replayable on new slice
    replayed_df, _ = replay_transform_pipeline(sales_df.head(30), log["replayable_pipeline"])
    assert "rev_per_min" in replayed_df.columns

    # Star schema
    ss = build_star_schema(t_df)
    assert "fact_main" in ss
    assert "dim_date" in ss["dimensions"]
    assert len(ss["relationships"]) >= 1

    # Excel & SQLite export
    xlsx_bytes = export_to_excel_bytes({"fact": ss["fact_main"], **ss["dimensions"]})
    assert len(xlsx_bytes) > 500

    db_path = tmp_path / "out.db"
    tbl = export_to_sqlite(t_df, db_path, "sales_transformed")
    with sqlite3.connect(db_path) as conn:
        cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    assert cnt == len(t_df)


@pytest.mark.parametrize("filename", ["sales.csv", "hr.csv", "messy.csv"])
def test_eda_and_ranked_insights_across_all_datasets(filename: str) -> None:
    cleaned, _ = clean_data(pd.read_csv(SAMPLE_DIR / filename))
    recs = recommend_eda_analyses(cleaned)
    assert len(recs) >= 4

    rfm_rec = next(r for r in recs if r["id"] == "cohort_rfm")
    if filename == "messy.csv":
        assert rfm_rec["available"] is False
    else:
        assert rfm_rec["available"] is True

    selected = [r["id"] for r in recs if r["recommended"]]
    results = run_eda_analyses(cleaned, selected)
    assert len(results) >= 3
    for res in results:
        assert res["chart"] is not None
        assert isinstance(res["key_numbers"], dict) and len(res["key_numbers"]) > 0
        assert isinstance(res["one_line_meaning"], str) and len(res["one_line_meaning"]) > 5

    ranked = generate_ranked_insights(cleaned, eda_results=results)
    assert len(ranked) >= 1
    assert all(isinstance(r, RankedInsight) for r in ranked)
    assert ranked[0].impact_rank == 1
    assert all(r.confidence in {"High", "Medium", "Low"} for r in ranked)
