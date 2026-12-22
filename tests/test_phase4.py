"""Phase 4 tests: multi-page dashboard generation, KPIs, global filters, drill-down, and NL chart editing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from modules.clean import clean_data
from modules.dashboard import (
    DashboardChartSpec,
    apply_chart_nl_command,
    apply_global_filters,
    compute_kpi_cards,
    generate_default_dashboard,
)
from modules.insights import build_chart

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.mark.parametrize("filename", ["sales.csv", "hr.csv", "messy.csv"])
def test_default_dashboard_kpis_and_filters_across_datasets(filename: str) -> None:
    cleaned, _ = clean_data(pd.read_csv(SAMPLE_DIR / filename))
    specs = generate_default_dashboard(cleaned)

    assert len(specs) >= 2
    assert all(isinstance(s, DashboardChartSpec) for s in specs)
    for spec in specs:
        fig = build_chart(cleaned, spec.model_dump())
        assert fig is not None

    cards = compute_kpi_cards(cleaned)
    assert len(cards) >= 2
    assert cards[0]["label"] == "Total Records"

    # Global filter + drill-down
    cat_cols = [c for c in cleaned.select_dtypes(exclude=["number", "datetime", "datetimetz"]).columns]
    if cat_cols:
        col = cat_cols[0]
        first_val = cleaned[col].dropna().iloc[0]
        filtered = apply_global_filters(cleaned, cat_filters={col: [first_val]})
        assert 0 < len(filtered) <= len(cleaned)
        drilled = apply_global_filters(cleaned, drill_col=col, drill_val=first_val)
        assert len(drilled) == len(filtered)


def test_nl_chart_add_edit_remove(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("modules.dashboard.is_llm_available", lambda: False)
    sales_df, _ = clean_data(pd.read_csv(SAMPLE_DIR / "sales.csv"))
    specs = generate_default_dashboard(sales_df)
    initial_count = len(specs)

    # Add
    specs, msg_add = apply_chart_nl_command(sales_df, "add pie chart of revenue by category", specs)
    assert len(specs) == initial_count + 1
    assert "Added" in msg_add

    # Edit
    specs, msg_edit = apply_chart_nl_command(sales_df, "edit chart 1 to bar chart of units_sold by category", specs)
    assert "Updated" in msg_edit
    assert specs[0].x == "category"

    # Remove
    specs, msg_rem = apply_chart_nl_command(sales_df, f"remove chart {len(specs)}", specs)
    assert len(specs) == initial_count
    assert "Removed" in msg_rem
