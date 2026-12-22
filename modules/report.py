"""DOCX and PDF business report generation with embedded charts and full-dataset metrics."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches
from fpdf import FPDF


def _pdf_safe(text: Any) -> str:
    """Sanitize text for FPDF core Latin-1 fonts."""
    s = str(text or "")
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "✦": "*",
        "⋈": "JOIN",
        "…": "...",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _render_matplotlib_chart_png(df: pd.DataFrame, eda_item: dict[str, Any]) -> bytes | None:
    """Render a clean PNG chart for an EDA result using matplotlib."""
    try:
        fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=130)
        aid = eda_item.get("id")
        kn = eda_item.get("key_numbers", {})

        if aid == "univariate" and kn.get("column") in df.columns:
            col = kn["column"]
            df[col].dropna().plot(kind="hist", bins=20, ax=ax, color="#38bdf8", edgecolor="#0f172a")
            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)

        elif aid == "segmentation" and kn.get("dimension") in df.columns and kn.get("metric") in df.columns:
            dim, metric = kn["dimension"], kn["metric"]
            agg = df.groupby(dim, dropna=False)[metric].sum().sort_values(ascending=False).head(10)
            agg.plot(kind="bar", ax=ax, color="#38d5c8")
            ax.set_title(f"Total {metric} by {dim}")
            ax.tick_params(axis="x", rotation=30)

        elif aid == "time_trend":
            dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
            num_cols = [c for c in df.select_dtypes(include="number").columns if not c.endswith("_is_outlier")]
            if dt_cols and num_cols:
                ts = df[[dt_cols[0], num_cols[0]]].dropna().copy()
                ts["period"] = pd.to_datetime(ts[dt_cols[0]]).dt.to_period("M").dt.to_timestamp()
                agg = ts.groupby("period")[num_cols[0]].sum().sort_index()
                agg.plot(kind="line", marker="o", ax=ax, color="#a78bfa")
                ax.set_title(f"{num_cols[0]} Over Time")
            else:
                plt.close(fig)
                return None

        elif aid == "bivariate" and kn.get("x") in df.columns and kn.get("y") in df.columns:
            ax.scatter(df[kn["x"]], df[kn["y"]], alpha=0.6, color="#fb7185")
            ax.set_title(f"{kn['x']} vs {kn['y']}")
            ax.set_xlabel(kn["x"])
            ax.set_ylabel(kn["y"])

        elif aid == "outlier" and kn.get("column") in df.columns:
            df[kn["column"]].dropna().plot(kind="box", ax=ax)
            ax.set_title(f"Outlier Spread: {kn['column']}")

        else:
            plt.close(fig)
            return None

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()
    except Exception:
        plt.close("all")
        return None


def _collect_report_sections(
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    brief: Any | None = None,
    cleaning_log: dict[str, Any] | None = None,
    eda_results: list[dict[str, Any]] | None = None,
    ranked_insights: list[Any] | None = None,
) -> dict[str, Any]:
    brief_dict = brief.model_dump() if hasattr(brief, "model_dump") else (brief or {})
    return {
        "problem_statement": brief_dict.get("problem_statement", "Exploratory business analysis of the uploaded dataset."),
        "business_goal": brief_dict.get("business_goal", "Identify key drivers, trends, and actionable opportunities."),
        "kpis": brief_dict.get("kpis", []),
        "audience": brief_dict.get("audience", "Business Stakeholders"),
        "time_period": brief_dict.get("time_period", "Full available dataset"),
        "limitations": brief_dict.get("limitations", []),
        "profile": profile or {"rows": len(df), "columns": df.shape[1], "quality_score": "N/A"},
        "cleaning_log": cleaning_log or {},
        "eda_results": eda_results or [],
        "ranked_insights": ranked_insights or [],
    }


def generate_docx_report(
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    brief: Any | None = None,
    cleaning_log: dict[str, Any] | None = None,
    eda_results: list[dict[str, Any]] | None = None,
    ranked_insights: list[Any] | None = None,
) -> bytes:
    """Generate a downloadable DOCX business report."""
    sec = _collect_report_sections(df, profile, brief, cleaning_log, eda_results, ranked_insights)
    doc = Document()

    doc.add_heading("Business Analytics Report", level=0)

    # 1. Problem Statement
    doc.add_heading("1. Problem Statement & Scope", level=1)
    doc.add_paragraph(f"Problem Statement: {sec['problem_statement']}")
    doc.add_paragraph(f"Business Goal: {sec['business_goal']}")
    doc.add_paragraph(f"Audience: {sec['audience']} | Time Period: {sec['time_period']}")
    if sec["kpis"]:
        doc.add_paragraph(f"KPIs: {', '.join(str(k) for k in sec['kpis'])}")

    # 2. Data Quality
    doc.add_heading("2. Data Quality Summary", level=1)
    prof = sec["profile"]
    doc.add_paragraph(
        f"Rows: {prof.get('rows', len(df)):,} | Columns: {prof.get('columns', df.shape[1]):,} | "
        f"Quality Score: {prof.get('quality_score', 'N/A')}/100"
    )
    if prof.get("plain_language_summary"):
        doc.add_paragraph(str(prof["plain_language_summary"]))

    # 3. Cleaning Log
    doc.add_heading("3. Cleaning Log", level=1)
    clog = sec["cleaning_log"]
    if clog:
        doc.add_paragraph(
            f"Before: {clog.get('rows_before', '?')} rows, {clog.get('missing_before', '?')} missing cells | "
            f"After: {clog.get('rows_after', '?')} rows, {clog.get('missing_after', '?')} missing cells | "
            f"Outliers Flagged: {clog.get('outliers_flagged', 0)}"
        )
        for stp in clog.get("steps", []):
            doc.add_paragraph(
                f"- {stp.get('action')} ({stp.get('column')}): {stp.get('reason')} [rows: {stp.get('rows_affected')}]"
            )
    else:
        doc.add_paragraph("No cleaning steps recorded.")

    # 4. EDA & Charts
    doc.add_heading("4. Exploratory Data Analysis", level=1)
    if sec["eda_results"]:
        for item in sec["eda_results"]:
            doc.add_heading(str(item.get("title", "Analysis")), level=2)
            doc.add_paragraph(str(item.get("one_line_meaning", "")))
            doc.add_paragraph(f"Key numbers: {item.get('key_numbers', {})}")
            png = _render_matplotlib_chart_png(df, item)
            if png:
                doc.add_picture(io.BytesIO(png), width=Inches(5.8))
    else:
        doc.add_paragraph("No EDA analyses were run.")

    # 5. Insights & Recommendations
    doc.add_heading("5. Insights & Recommendations", level=1)
    if sec["ranked_insights"]:
        for ins in sec["ranked_insights"]:
            title = getattr(ins, "title", None) or ins.get("title", "Insight")
            rank = getattr(ins, "impact_rank", None) or ins.get("impact_rank", "-")
            conf = getattr(ins, "confidence", None) or ins.get("confidence", "Medium")
            finding = getattr(ins, "finding", None) or ins.get("finding", "")
            evidence = getattr(ins, "evidence", None) or ins.get("evidence", "")
            action = getattr(ins, "recommended_action", None) or ins.get("recommended_action", "")
            caveat = getattr(ins, "caveat", None) or ins.get("caveat", "")
            doc.add_heading(f"#{rank} {title} ({conf} Confidence)", level=2)
            doc.add_paragraph(f"Finding: {finding}")
            doc.add_paragraph(f"Evidence: {evidence}")
            doc.add_paragraph(f"Recommended Action: {action}")
            doc.add_paragraph(f"Caveat: {caveat}")
    else:
        doc.add_paragraph("No ranked insights generated.")

    # 6. Limitations
    doc.add_heading("6. Limitations", level=1)
    if sec["limitations"]:
        for lim in sec["limitations"]:
            doc.add_paragraph(f"- {lim}")
    else:
        doc.add_paragraph("Observational data only; associations do not imply causation.")

    out = io.BytesIO()
    doc.save(out)
    out.seek(0)
    return out.getvalue()


def generate_pdf_report(
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    brief: Any | None = None,
    cleaning_log: dict[str, Any] | None = None,
    eda_results: list[dict[str, Any]] | None = None,
    ranked_insights: list[Any] | None = None,
) -> bytes:
    """Generate a downloadable PDF business report."""
    sec = _collect_report_sections(df, profile, brief, cleaning_log, eda_results, ranked_insights)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def _h1(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 14)
        pdf.ln(4)
        pdf.multi_cell(pdf.epw, 8, _pdf_safe(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)

    def _p(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(pdf.epw, 6, _pdf_safe(text), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(pdf.epw, 10, "Business Analytics Report", new_x="LMARGIN", new_y="NEXT")

    _h1("1. Problem Statement & Scope")
    _p(f"Problem Statement: {sec['problem_statement']}")
    _p(f"Business Goal: {sec['business_goal']}")
    _p(f"Audience: {sec['audience']} | Time Period: {sec['time_period']}")
    if sec["kpis"]:
        _p(f"KPIs: {', '.join(str(k) for k in sec['kpis'])}")

    _h1("2. Data Quality Summary")
    prof = sec["profile"]
    _p(
        f"Rows: {prof.get('rows', len(df)):,} | Columns: {prof.get('columns', df.shape[1]):,} | "
        f"Quality Score: {prof.get('quality_score', 'N/A')}/100"
    )
    if prof.get("plain_language_summary"):
        _p(str(prof["plain_language_summary"]))

    _h1("3. Cleaning Log")
    clog = sec["cleaning_log"]
    if clog:
        _p(
            f"Before: {clog.get('rows_before', '?')} rows, {clog.get('missing_before', '?')} missing | "
            f"After: {clog.get('rows_after', '?')} rows, {clog.get('missing_after', '?')} missing | "
            f"Outliers Flagged: {clog.get('outliers_flagged', 0)}"
        )
        for stp in clog.get("steps", [])[:15]:
            _p(f"* {stp.get('action')} ({stp.get('column')}): {stp.get('reason')}")
    else:
        _p("No cleaning steps recorded.")

    _h1("4. Exploratory Data Analysis")
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, item in enumerate(sec["eda_results"]):
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(pdf.epw, 7, _pdf_safe(str(item.get("title", "Analysis"))), new_x="LMARGIN", new_y="NEXT")
            _p(str(item.get("one_line_meaning", "")))
            _p(f"Key numbers: {item.get('key_numbers', {})}")
            png = _render_matplotlib_chart_png(df, item)
            if png:
                img_path = Path(tmpdir) / f"chart_{idx}.png"
                img_path.write_bytes(png)
                pdf.image(str(img_path), w=165)
                pdf.ln(3)

    _h1("5. Insights & Recommendations")
    for ins in sec["ranked_insights"]:
        title = getattr(ins, "title", None) or ins.get("title", "Insight")
        rank = getattr(ins, "impact_rank", None) or ins.get("impact_rank", "-")
        conf = getattr(ins, "confidence", None) or ins.get("confidence", "Medium")
        finding = getattr(ins, "finding", None) or ins.get("finding", "")
        evidence = getattr(ins, "evidence", None) or ins.get("evidence", "")
        action = getattr(ins, "recommended_action", None) or ins.get("recommended_action", "")
        caveat = getattr(ins, "caveat", None) or ins.get("caveat", "")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(pdf.epw, 7, _pdf_safe(f"#{rank} {title} ({conf} Confidence)"), new_x="LMARGIN", new_y="NEXT")
        _p(f"Finding: {finding}")
        _p(f"Evidence: {evidence}")
        _p(f"Recommended Action: {action}")
        _p(f"Caveat: {caveat}")

    _h1("6. Limitations")
    if sec["limitations"]:
        for lim in sec["limitations"]:
            _p(f"* {lim}")
    else:
        _p("Observational data only; associations do not imply causation.")

    return bytes(pdf.output())
