"""Power BI export: clean fact/dimension tables, relationships, DAX measures, and layout guide (no .pbix)."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pandas as pd

from modules.transform import build_star_schema


def generate_dax_measures(fact_df: pd.DataFrame, brief: Any | None = None) -> list[dict[str, str]]:
    """Generate domain-agnostic DAX measures for numeric metrics in fact_main."""
    measures: list[dict[str, str]] = [
        {
            "name": "Total Records",
            "dax": "Total Records = COUNTROWS('fact_main')",
        }
    ]
    num_cols = [
        c for c in fact_df.select_dtypes(include="number").columns
        if not c.endswith("_key") and not c.endswith("_is_outlier")
    ]
    has_date_key = "date_key" in fact_df.columns

    for col in num_cols[:5]:
        clean_name = col.replace("_", " ").title()
        measures.append(
            {
                "name": f"Total {clean_name}",
                "dax": f"Total {clean_name} = SUM('fact_main'[{col}])",
            }
        )
        measures.append(
            {
                "name": f"Average {clean_name}",
                "dax": f"Average {clean_name} = AVERAGE('fact_main'[{col}])",
            }
        )
        if has_date_key:
            measures.append(
                {
                    "name": f"{clean_name} YTD",
                    "dax": f"{clean_name} YTD = TOTALYTD([Total {clean_name}], 'dim_date'[date])",
                }
            )

    return measures


def generate_page_layout_guide(
    fact_df: pd.DataFrame,
    dimensions: dict[str, pd.DataFrame],
    relationships: list[dict[str, str]],
    measures: list[dict[str, str]],
    brief: Any | None = None,
) -> str:
    """Produce a Markdown layout and modeling guide for Power BI Desktop."""
    dim_list = ", ".join(dimensions.keys()) if dimensions else "None"
    lines = [
        "# Power BI Implementation Guide",
        "",
        "> Note: Load the CSV tables from this bundle into Power BI Desktop (`Get Data -> Text/CSV`).",
        "",
        "## 1. Data Model & Relationships",
        f"- **Fact table:** `fact_main` ({len(fact_df):,} rows)",
        f"- **Dimension tables:** {dim_list}",
        "",
        "| Fact Table | Fact Column | Dimension Table | Dimension Column | Cardinality |",
        "|---|---|---|---|---|",
    ]
    for rel in relationships:
        lines.append(
            f"| `{rel['fact_table']}` | `{rel['fact_column']}` | `{rel['dim_table']}` | `{rel['dim_column']}` | {rel['cardinality']} |"
        )

    lines.extend(["", "## 2. DAX Measures", "```dax"])
    for m in measures:
        lines.append(m["dax"])
    lines.extend(["```", "", "## 3. Recommended Report Pages"])
    lines.extend(
        [
            "1. **Executive Summary**: KPI Cards (`Total Records`, top `Total/Average` measures), Slicers from `dim_*`, and a Top-10 Bar Chart.",
            "2. **Trends**: Line/Area chart using `dim_date[date]` on Axis and primary KPI measures on Values.",
            "3. **Segments**: Matrix / Clustered Bar / Donut visuals slicing measures across dimension tables.",
            "4. **Detail Table**: Drill-through table visual showing record-level columns.",
        ]
    )
    return "\n".join(lines)


def build_powerbi_bundle(df: pd.DataFrame, brief: Any | None = None) -> dict[str, Any]:
    """Build fact/dim tables, relationships, DAX measures, layout guide, and downloadable ZIP bytes."""
    star = build_star_schema(df)
    fact_df = star["fact_main"]
    dimensions = star["dimensions"]
    relationships = star["relationships"]
    measures = generate_dax_measures(fact_df, brief=brief)
    guide_md = generate_page_layout_guide(fact_df, dimensions, relationships, measures, brief=brief)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tables/fact_main.csv", fact_df.to_csv(index=False))
        for dim_name, dim_df in dimensions.items():
            zf.writestr(f"tables/{dim_name}.csv", dim_df.to_csv(index=False))
        zf.writestr("relationships.json", json.dumps(relationships, indent=2))
        zf.writestr("dax_measures.dax", "\n\n".join(m["dax"] for m in measures))
        zf.writestr("powerbi_layout_guide.md", guide_md)

    buf.seek(0)
    return {
        "fact_main": fact_df,
        "dimensions": dimensions,
        "relationships": relationships,
        "dax_measures": measures,
        "layout_guide": guide_md,
        "zip_bytes": buf.getvalue(),
    }
