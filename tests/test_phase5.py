"""Phase 5 tests: DOCX/PDF business reports and Power BI export bundle across 3 datasets."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from docx import Document

from modules.brief import build_analysis_brief
from modules.clean import clean_data
from modules.eda import run_eda_analyses
from modules.insights import generate_ranked_insights
from modules.pbi_export import build_powerbi_bundle
from modules.profile import profile_dataset
from modules.report import generate_docx_report, generate_pdf_report

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.mark.parametrize("filename", ["sales.csv", "hr.csv", "messy.csv"])
def test_docx_pdf_report_and_powerbi_bundle_across_datasets(filename: str) -> None:
    raw = pd.read_csv(SAMPLE_DIR / filename)
    prof = profile_dataset(raw, include_llm_summary=False)
    cleaned, clog = clean_data(raw)
    brief = build_analysis_brief(
        problem_statement="Understand key performance drivers",
        business_goal="Improve outcomes",
        kpis=["Primary Metric"],
        audience="Executives",
        time_period="Full dataset",
        profile=prof,
        approved=True,
    )
    eda_res = run_eda_analyses(cleaned, ["univariate", "segmentation", "outlier"])
    ranked = generate_ranked_insights(cleaned, eda_results=eda_res, brief=brief)

    # 1. DOCX
    docx_bytes = generate_docx_report(
        cleaned,
        profile=prof,
        brief=brief,
        cleaning_log=clog,
        eda_results=eda_res,
        ranked_insights=ranked,
    )
    assert len(docx_bytes) > 1000
    parsed_doc = Document(io.BytesIO(docx_bytes))
    full_text = "\n".join(p.text for p in parsed_doc.paragraphs)
    assert "Problem Statement" in full_text
    assert "Cleaning Log" in full_text

    # 2. PDF
    pdf_bytes = generate_pdf_report(
        cleaned,
        profile=prof,
        brief=brief,
        cleaning_log=clog,
        eda_results=eda_res,
        ranked_insights=ranked,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000

    # 3. Power BI bundle (no .pbix)
    bundle = build_powerbi_bundle(cleaned, brief=brief)
    assert len(bundle["dax_measures"]) >= 2
    assert "DAX Measures" in bundle["layout_guide"]
    with zipfile.ZipFile(io.BytesIO(bundle["zip_bytes"]), "r") as zf:
        names = zf.namelist()
        assert "tables/fact_main.csv" in names
        assert "relationships.json" in names
        assert "dax_measures.dax" in names
        assert "powerbi_layout_guide.md" in names
        assert not any(n.endswith(".pbix") for n in names)
