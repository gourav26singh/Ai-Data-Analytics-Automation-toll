import hashlib
import json

import pandas as pd
import streamlit as st

from modules.brief import build_analysis_brief, suggest_problem_statements
from modules.clean import (
    CleaningStep,
    apply_cleaning_plan,
    export_audit_log_csv,
    export_audit_log_excel,
    propose_cleaning_plan,
)
from modules.dashboard import (
    apply_chart_nl_command,
    apply_global_filters,
    compute_kpi_cards,
    generate_default_dashboard,
)
from modules.eda import recommend_eda_analyses, run_eda_analyses
from modules.ingest import (
    ReadOnlySQLError,
    join_tables,
    load_mysql,
    load_mysql_database,
    load_postgres,
    load_postgres_database,
    load_sqlite,
    load_sqlite_database,
    load_uploaded_tables,
)
from modules.insights import (
    build_chart,
    chat_with_data,
    explain_chart,
    generate_ai_chart,
    generate_ai_insights,
    generate_ranked_insights,
)
from modules.ml import assess_ml_applicability, train_and_evaluate_ml
from modules.pbi_export import build_powerbi_bundle
from modules.profile import profile_dataset
from modules.report import generate_docx_report, generate_pdf_report
from modules.transform import (
    TransformStep,
    apply_transform_pipeline,
    build_star_schema,
    export_to_excel_bytes,
    export_to_sqlite,
)


st.set_page_config(page_title="AI Data Analyst Tool", layout="wide")


def inject_styles():
    # Google Fonts - must be a separate st.markdown call
    st.markdown(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <style>
        /* ══════════════════════════════════════════════
           🎨 DESIGN TOKENS
           ══════════════════════════════════════════════ */
        :root {
            --app-bg: #06090f;
            --panel-bg: rgba(13, 20, 33, 0.82);
            --panel-solid: #0d1421;
            --glass: rgba(15, 23, 42, 0.55);
            --glass-border: rgba(56, 213, 200, 0.12);
            --border: rgba(39, 50, 68, 0.6);
            --border-hover: rgba(56, 213, 200, 0.4);
            --text-primary: #f1f5f9;
            --text-soft: #94a3b8;
            --text-muted: #64748b;
            --accent: #38d5c8;
            --accent-glow: rgba(56, 213, 200, 0.35);
            --accent-2: #a78bfa;
            --accent-2-glow: rgba(167, 139, 250, 0.3);
            --accent-3: #fb7185;
            --accent-3-glow: rgba(251, 113, 133, 0.3);
            --accent-4: #38bdf8;
            --success: #34d399;
            --warning: #fbbf24;
            --radius: 14px;
            --radius-sm: 10px;
            --shadow-glow: 0 0 60px -12px rgba(56, 213, 200, 0.15);
            --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'JetBrains Mono', 'Fira Code', monospace;
        }

        /* ══════════════════════════════════════════════
           🌌 ANIMATED AURORA BACKGROUND
           ══════════════════════════════════════════════ */
        @keyframes aurora {
            0%, 100% {
                background-position: 0% 50%, 100% 50%, 50% 0%;
            }
            25% {
                background-position: 100% 0%, 0% 100%, 80% 20%;
            }
            50% {
                background-position: 50% 100%, 50% 0%, 20% 80%;
            }
            75% {
                background-position: 0% 0%, 100% 100%, 50% 50%;
            }
        }

        .stApp {
            font-family: var(--font-sans) !important;
            background:
                radial-gradient(ellipse 80% 60% at 10% 5%, rgba(56, 213, 200, 0.10), transparent),
                radial-gradient(ellipse 60% 50% at 90% 10%, rgba(167, 139, 250, 0.08), transparent),
                radial-gradient(ellipse 70% 50% at 50% 90%, rgba(251, 113, 133, 0.06), transparent),
                var(--app-bg) !important;
            background-size: 200% 200%, 200% 200%, 200% 200%, 100% 100%;
            animation: aurora 25s ease-in-out infinite;
        }

        /* ══════════════════════════════════════════════
           📐 LAYOUT
           ══════════════════════════════════════════════ */
        .block-container {
            max-width: 1220px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }

        /* ══════════════════════════════════════════════
           ✨ TYPOGRAPHY
           ══════════════════════════════════════════════ */
        h1 {
            font-family: var(--font-sans) !important;
            font-size: clamp(2rem, 4.5vw, 3rem) !important;
            font-weight: 800 !important;
            line-height: 1.1 !important;
            letter-spacing: -0.03em !important;
            margin-bottom: 0.2rem !important;
            background: linear-gradient(135deg, var(--accent) 0%, var(--accent-2) 50%, var(--accent-3) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        h2 {
            font-family: var(--font-sans) !important;
            font-weight: 700 !important;
            font-size: 1.35rem !important;
            letter-spacing: -0.02em !important;
            color: var(--text-primary) !important;
        }

        h3 {
            font-family: var(--font-sans) !important;
            font-weight: 600 !important;
            font-size: 1.1rem !important;
            letter-spacing: -0.01em !important;
            color: var(--text-soft) !important;
        }

        p, label, li {
            font-family: var(--font-sans) !important;
        }

        code, pre, .stCode {
            font-family: var(--font-mono) !important;
        }

        /* ══════════════════════════════════════════════
           📊 METRIC CARDS — glowing accent borders
           ══════════════════════════════════════════════ */
        [data-testid="stMetric"] {
            background: var(--panel-bg) !important;
            backdrop-filter: blur(16px) saturate(1.4);
            -webkit-backdrop-filter: blur(16px) saturate(1.4);
            border: 1px solid var(--glass-border) !important;
            border-radius: var(--radius) !important;
            padding: 1.2rem 1.3rem !important;
            box-shadow:
                0 8px 32px rgba(0, 0, 0, 0.3),
                var(--shadow-glow);
            transition: transform 0.3s cubic-bezier(.4,0,.2,1), box-shadow 0.3s ease;
            position: relative;
            overflow: hidden;
        }

        [data-testid="stMetric"]:hover {
            transform: translateY(-3px) scale(1.01);
            box-shadow:
                0 16px 48px rgba(0, 0, 0, 0.35),
                0 0 40px -8px rgba(56, 213, 200, 0.2);
        }

        [data-testid="stMetric"]::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 3px;
            background: linear-gradient(90deg, var(--accent), var(--accent-2), var(--accent-3));
            border-radius: var(--radius) var(--radius) 0 0;
        }

        [data-testid="stMetricValue"] {
            font-family: var(--font-sans) !important;
            font-weight: 800 !important;
            font-size: 1.9rem !important;
            background: linear-gradient(135deg, #ffffff 30%, var(--accent));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        [data-testid="stMetricLabel"] {
            color: var(--text-muted) !important;
            font-weight: 500 !important;
            text-transform: uppercase;
            font-size: 0.7rem !important;
            letter-spacing: 0.08em !important;
        }

        /* ══════════════════════════════════════════════
           📋 DATA TABLES — frosted glass
           ══════════════════════════════════════════════ */
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"] {
            border: 1px solid var(--glass-border) !important;
            border-radius: var(--radius) !important;
            overflow: hidden;
            box-shadow:
                0 20px 50px rgba(0, 0, 0, 0.25),
                inset 0 1px 0 rgba(255,255,255,0.03);
            backdrop-filter: blur(8px);
        }

        /* ══════════════════════════════════════════════
           🔘 BUTTONS — gradient glow + micro-animation
           ══════════════════════════════════════════════ */
        .stButton > button,
        .stDownloadButton > button {
            font-family: var(--font-sans) !important;
            border-radius: var(--radius-sm) !important;
            border: 1px solid rgba(56, 213, 200, 0.25) !important;
            background: linear-gradient(135deg, rgba(56, 213, 200, 0.12), rgba(167, 139, 250, 0.08)) !important;
            color: var(--text-primary) !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            min-height: 2.8rem;
            padding: 0.5rem 1.5rem !important;
            box-shadow:
                0 4px 16px rgba(0, 0, 0, 0.2),
                0 0 20px -8px rgba(56, 213, 200, 0.15);
            transition: all 0.3s cubic-bezier(.4,0,.2,1) !important;
            position: relative;
            overflow: hidden;
            letter-spacing: 0.01em !important;
        }

        .stButton > button::before,
        .stDownloadButton > button::before {
            content: '';
            position: absolute;
            top: 0; left: -100%;
            width: 100%; height: 100%;
            background: linear-gradient(90deg, transparent, rgba(56, 213, 200, 0.08), transparent);
            transition: left 0.5s ease;
        }

        .stButton > button:hover::before,
        .stDownloadButton > button:hover::before {
            left: 100%;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: rgba(56, 213, 200, 0.6) !important;
            transform: translateY(-2px);
            box-shadow:
                0 8px 32px rgba(0, 0, 0, 0.25),
                0 0 30px -4px rgba(56, 213, 200, 0.2) !important;
        }

        .stButton > button:active,
        .stDownloadButton > button:active {
            transform: translateY(0px) scale(0.98);
        }

        /* Primary button special treatment */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, rgba(56, 213, 200, 0.25), rgba(167, 139, 250, 0.15)) !important;
            border: 1px solid rgba(56, 213, 200, 0.35) !important;
            box-shadow:
                0 4px 20px rgba(56, 213, 200, 0.15),
                0 0 40px -12px rgba(56, 213, 200, 0.2);
        }

        /* ══════════════════════════════════════════════
           📁 FILE UPLOADER — animated dashed border
           ══════════════════════════════════════════════ */
        @keyframes dash-rotate {
            to { background-position: 100% 0; }
        }

        [data-testid="stFileUploader"] section {
            background: var(--panel-bg) !important;
            backdrop-filter: blur(12px);
            border: 2px dashed rgba(56, 213, 200, 0.2) !important;
            border-radius: var(--radius) !important;
            transition: all 0.4s ease;
            padding: 1.5rem !important;
        }

        [data-testid="stFileUploader"] section:hover {
            border-color: rgba(56, 213, 200, 0.5) !important;
            box-shadow: 0 0 30px -8px rgba(56, 213, 200, 0.15);
            background: rgba(13, 20, 33, 0.9) !important;
        }

        /* ══════════════════════════════════════════════
           📝 INPUTS — glass morphism
           ══════════════════════════════════════════════ */
        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            font-family: var(--font-sans) !important;
            border-radius: var(--radius-sm) !important;
            border: 1px solid var(--border) !important;
            background: rgba(13, 20, 33, 0.7) !important;
            backdrop-filter: blur(8px);
            color: var(--text-primary) !important;
            transition: all 0.3s ease !important;
            padding: 0.6rem 0.9rem !important;
        }

        .stTextInput input:focus,
        .stTextArea textarea:focus,
        .stNumberInput input:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(56, 213, 200, 0.1), 0 0 20px -4px rgba(56, 213, 200, 0.15) !important;
        }

        .stSelectbox div[role="combobox"] {
            border-radius: var(--radius-sm) !important;
            border: 1px solid var(--border) !important;
            transition: border-color 0.3s ease;
        }

        .stSelectbox div[role="combobox"]:hover {
            border-color: var(--border-hover) !important;
        }

        /* ══════════════════════════════════════════════
           ⚠️ ALERTS — themed
           ══════════════════════════════════════════════ */
        [data-testid="stAlert"] {
            border-radius: var(--radius-sm) !important;
            border: 1px solid rgba(56, 213, 200, 0.12) !important;
            backdrop-filter: blur(8px);
        }

        /* ══════════════════════════════════════════════
           📂 EXPANDER — glass panel
           ══════════════════════════════════════════════ */
        div[data-testid="stExpander"] {
            border: 1px solid var(--glass-border) !important;
            border-radius: var(--radius) !important;
            background: var(--panel-bg) !important;
            backdrop-filter: blur(12px);
            transition: border-color 0.3s ease;
        }

        div[data-testid="stExpander"]:hover {
            border-color: rgba(56, 213, 200, 0.25) !important;
        }

        /* ══════════════════════════════════════════════
           ➖ DIVIDER
           ══════════════════════════════════════════════ */
        hr {
            border: none !important;
            height: 1px !important;
            background: linear-gradient(90deg, transparent, rgba(56, 213, 200, 0.2), rgba(167, 139, 250, 0.15), transparent) !important;
            margin: 2.5rem 0 !important;
        }

        /* ══════════════════════════════════════════════
           🔘 RADIO — pill style
           ══════════════════════════════════════════════ */
        .stRadio [role="radiogroup"] {
            gap: 0.6rem;
        }

        .stRadio [role="radiogroup"] label {
            border-radius: 50px !important;
            padding: 0.45rem 1.2rem !important;
            border: 1px solid var(--border) !important;
            transition: all 0.3s ease !important;
            font-weight: 500 !important;
        }

        .stRadio [role="radiogroup"] label:hover {
            border-color: var(--border-hover) !important;
            background: rgba(56, 213, 200, 0.05) !important;
        }

        /* ══════════════════════════════════════════════
           ☑️ CHECKBOX
           ══════════════════════════════════════════════ */
        .stCheckbox label {
            font-weight: 500 !important;
            transition: color 0.2s ease;
        }

        /* ══════════════════════════════════════════════
           🔄 SPINNER
           ══════════════════════════════════════════════ */
        .stSpinner > div {
            border-top-color: var(--accent) !important;
        }

        /* ══════════════════════════════════════════════
           📜 SCROLLBAR — slim & themed
           ══════════════════════════════════════════════ */
        ::-webkit-scrollbar {
            width: 6px;
            height: 6px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(56, 213, 200, 0.15);
            border-radius: 10px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(56, 213, 200, 0.3);
        }

        /* ══════════════════════════════════════════════
           📊 JSON — themed
           ══════════════════════════════════════════════ */
        .stJson {
            background: var(--panel-bg) !important;
            border: 1px solid var(--glass-border) !important;
            border-radius: var(--radius-sm) !important;
            backdrop-filter: blur(8px);
        }

        /* ══════════════════════════════════════════════
           🏷️ CAPTION
           ══════════════════════════════════════════════ */
        .stCaption, [data-testid="stCaptionContainer"] {
            color: var(--text-muted) !important;
            font-size: 0.78rem !important;
            letter-spacing: 0.02em;
        }

        /* ══════════════════════════════════════════════
           ✨ PLOTLY CHARTS — glass frame
           ══════════════════════════════════════════════ */
        [data-testid="stPlotlyChart"] {
            border: 1px solid var(--glass-border);
            border-radius: var(--radius);
            overflow: hidden;
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25);
        }

        /* ══════════════════════════════════════════════
           🎭 SIDEBAR (if used later)
           ══════════════════════════════════════════════ */
        [data-testid="stSidebar"] {
            background: rgba(6, 9, 15, 0.95) !important;
            border-right: 1px solid var(--glass-border) !important;
        }

        /* ══════════════════════════════════════════════
           💫 GLOBAL SMOOTH TRANSITIONS
           ══════════════════════════════════════════════ */
        * {
            scroll-behavior: smooth;
        }

        /* Fade-in animation for content blocks */
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(12px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        .element-container {
            animation: fadeUp 0.5s ease-out both;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    defaults = {
        "raw_df": None,
        "database_tables": None,
        "selected_table": None,
        "cleaned_df": None,
        "report": None,
        "source_label": None,
        "source_signature": None,
        "data_profile": None,
        "problem_suggestions": [],
        "analysis_brief": None,
        "proposed_plan": None,
        "cleaning_log": None,
        "transformed_df": None,
        "transform_steps": [],
        "transform_log": None,
        "star_schema": None,
        "eda_results": [],
        "ranked_insights": [],
        "dashboard_charts": None,
        "ml_result": None,
        "ai_insights": None,
        "chat_results": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_downstream_state():
    st.session_state.cleaned_df = None
    st.session_state.report = None
    st.session_state.data_profile = None
    st.session_state.problem_suggestions = []
    st.session_state.analysis_brief = None
    st.session_state.proposed_plan = None
    st.session_state.cleaning_log = None
    st.session_state.transformed_df = None
    st.session_state.transform_steps = []
    st.session_state.transform_log = None
    st.session_state.star_schema = None
    st.session_state.eda_results = []
    st.session_state.ranked_insights = []
    st.session_state.dashboard_charts = None
    st.session_state.ml_result = None
    st.session_state.ai_insights = None
    st.session_state.chat_results = []


def set_dataset(df, label, signature):
    if st.session_state.source_signature != signature:
        _reset_downstream_state()

    st.session_state.raw_df = df
    st.session_state.database_tables = None
    st.session_state.selected_table = None
    st.session_state.source_label = label
    st.session_state.source_signature = signature


def set_database_tables(tables, label, signature):
    if st.session_state.source_signature != signature:
        _reset_downstream_state()

    st.session_state.database_tables = tables
    st.session_state.source_label = label
    st.session_state.source_signature = signature

    first_table = next(iter(tables), None)
    # Prefer the first real data table over metadata/Read_Me sheets
    for tname, tdf in tables.items():
        is_meta = any(tok in tname.lower() for tok in ("read_me", "readme", "notes", "info", "metadata"))
        if not is_meta and tdf.shape[1] >= 2:
            first_table = tname
            break
    if first_table and st.session_state.selected_table not in tables:
        st.session_state.selected_table = first_table

    st.session_state.raw_df = tables.get(st.session_state.selected_table) if first_table else None


def upload_signature(files):
    details = []

    for file in files:
        details.append((file.name, getattr(file, "size", None)))

    return ("files", tuple(details))


def db_signature(db_type, host, port, database, mode, value="", row_limit=0):
    value_hash = hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    return ("database", db_type, host, port, database, mode, value_hash, int(row_limit or 0))


def show_dataframe(title, df, key):
    st.subheader(title)
    show_full = st.checkbox(f"Show full {title.lower()}", key=key)
    visible_df = df if show_full else df.head(100)
    st.dataframe(visible_df, use_container_width=True)


def show_summary(df):
    st.subheader("Summary")

    if df.empty:
        st.info("The selected dataset is empty.")
        return

    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)


def render_upload_source():
    uploaded_files = st.file_uploader(
        "Upload one or more data files",
        type=["csv", "xlsx", "xls", "json"],
        accept_multiple_files=True,
        help="CSV, Excel (all sheets), and JSON are supported.",
    )

    if not uploaded_files:
        st.info("Upload one or more CSV files to begin. Excel is supported when the required pandas engine is installed.")
        return

    try:
        with st.spinner("Reading uploaded files..."):
            tables = load_uploaded_tables(uploaded_files)

        label = ", ".join(file.name for file in uploaded_files)
        if len(tables) == 1:
            only_df = next(iter(tables.values()))
            set_dataset(only_df, f"Uploaded file: {label}", upload_signature(uploaded_files))
            st.success(f"Loaded {only_df.shape[0]:,} rows, {only_df.shape[1]:,} columns.")
        else:
            set_database_tables(tables, f"Uploaded tables/sheets: {label}", upload_signature(uploaded_files))
            st.success(f"Loaded {len(tables)} tables/sheets from {len(uploaded_files)} file(s).")

    except Exception as e:
        st.error(f"Could not load uploaded files: {e}")


def render_database_source():
    db_type = st.selectbox("Database type", ["SQLite", "MySQL", "PostgreSQL"])
    load_mode = st.radio(
        "Load mode",
        ["Load Whole Database", "Run SQL Query"],
        horizontal=True,
        help="Whole database loads every user table and shows them in the UI. SQL query loads one custom result.",
    )
    row_limit = 0

    if load_mode == "Load Whole Database":
        row_limit = st.number_input(
            "Max rows per table",
            min_value=0,
            value=0,
            step=100,
            help="Use 0 to load all rows. Set a limit for very large databases.",
        )
    else:
        query = st.text_area(
            "SQL query",
            value="SELECT * FROM your_table LIMIT 1000",
            height=130,
        )

    if db_type == "SQLite":
        db_path = st.text_input("SQLite database path", placeholder="D:/data/my_database.db")

        if load_mode == "Load Whole Database":
            if st.button("Load Whole SQLite Database"):
                if not db_path.strip():
                    st.warning("Enter SQLite database path.")
                    return

                try:
                    with st.spinner("Loading all SQLite tables..."):
                        tables = load_sqlite_database(db_path.strip(), row_limit=row_limit)

                    if not tables:
                        st.warning("No user tables were found in this SQLite database.")
                        return

                    set_database_tables(
                        tables,
                        f"SQLite database: {db_path.strip()}",
                        db_signature("sqlite", db_path.strip(), "", db_path.strip(), "whole", row_limit=row_limit),
                    )
                    st.success(f"Loaded {len(tables)} table(s) from the database.")

                except Exception as e:
                    st.error(f"SQLite database load failed: {e}")

                return

            return

        if st.button("Run SQLite Query"):
            if not db_path.strip() or not query.strip():
                st.warning("Enter both database path and SQL query.")
                return

            try:
                with st.spinner("Querying SQLite database..."):
                    df = load_sqlite(db_path.strip(), query.strip())

                set_dataset(
                    df,
                    f"SQLite: {db_path.strip()}",
                    db_signature("sqlite", db_path.strip(), "", db_path.strip(), "query", query.strip()),
                )
                st.success(f"Loaded {df.shape[0]:,} rows and {df.shape[1]:,} columns.")

            except Exception as e:
                st.error(f"SQLite load failed: {e}")

        return

    col1, col2 = st.columns([3, 1])

    with col1:
        host = st.text_input("Host", value="localhost")

    with col2:
        default_port = 3306 if db_type == "MySQL" else 5432
        port = st.number_input("Port", min_value=1, max_value=65535, value=default_port)

    col3, col4 = st.columns(2)

    with col3:
        user = st.text_input("User")
        database = st.text_input("Database")

    with col4:
        password = st.text_input("Password", type="password")

    if load_mode == "Load Whole Database":
        button_label = f"Load Whole {db_type} Database"
    else:
        button_label = f"Run {db_type} Query"

    if st.button(button_label):
        required = [host, user, database]
        if load_mode == "Run SQL Query":
            required.append(query)

        if not all(str(value).strip() for value in required):
            st.warning("Enter host, user, database, and required query details.")
            return

        try:
            if load_mode == "Load Whole Database":
                with st.spinner(f"Loading all {db_type} tables..."):
                    if db_type == "MySQL":
                        tables = load_mysql_database(
                            host=host.strip(),
                            port=port,
                            user=user.strip(),
                            password=password,
                            database=database.strip(),
                            row_limit=row_limit,
                        )
                    else:
                        tables = load_postgres_database(
                            host=host.strip(),
                            port=port,
                            user=user.strip(),
                            password=password,
                            database=database.strip(),
                            row_limit=row_limit,
                        )

                if not tables:
                    st.warning(f"No user tables were found in {database.strip()}.")
                    return

                set_database_tables(
                    tables,
                    f"{db_type} database: {database.strip()}",
                    db_signature(db_type.lower(), host.strip(), port, database.strip(), "whole", row_limit=row_limit),
                )
                st.success(f"Loaded {len(tables)} table(s) from {database.strip()}.")

            else:
                with st.spinner(f"Querying {db_type} database..."):
                    if db_type == "MySQL":
                        df = load_mysql(
                            host=host.strip(),
                            port=port,
                            user=user.strip(),
                            password=password,
                            database=database.strip(),
                            query=query.strip(),
                        )
                    else:
                        df = load_postgres(
                            host=host.strip(),
                            port=port,
                            user=user.strip(),
                            password=password,
                            database=database.strip(),
                            query=query.strip(),
                        )

                set_dataset(
                    df,
                    f"{db_type}: {database.strip()}",
                    db_signature(db_type.lower(), host.strip(), port, database.strip(), "query", query.strip()),
                )
                st.success(f"Loaded {df.shape[0]:,} rows and {df.shape[1]:,} columns.")

        except Exception as e:
            st.error(f"{db_type} load failed: {e}")


def render_database_overview():
    tables = st.session_state.database_tables

    if not tables:
        return

    st.subheader("Database Overview")

    total_rows = sum(frame.shape[0] for frame in tables.values())
    total_columns = sum(frame.shape[1] for frame in tables.values())
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Tables", f"{len(tables):,}")
    metric2.metric("Loaded Rows", f"{total_rows:,}")
    metric3.metric("Loaded Columns", f"{total_columns:,}")

    overview = []
    for table_name, frame in tables.items():
        overview.append(
            {
                "table": table_name,
                "rows_loaded": frame.shape[0],
                "columns": frame.shape[1],
                "missing_cells": int(frame.isna().sum().sum()),
            }
        )

    st.dataframe(overview, use_container_width=True)

    table_names = list(tables.keys())
    selected_table = st.selectbox(
        "Choose table for cleaning, insights, chat, and charts",
        table_names,
        index=table_names.index(st.session_state.selected_table)
        if st.session_state.selected_table in table_names
        else 0,
    )

    if selected_table != st.session_state.selected_table:
        st.session_state.selected_table = selected_table
        st.session_state.raw_df = tables[selected_table]
        _reset_downstream_state()

    st.session_state.raw_df = tables[st.session_state.selected_table]

    if len(tables) >= 2:
        with st.expander("Join Tables (Optional)", expanded=False):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                left_tbl = st.selectbox("Left table", table_names, key="join_left_tbl")
            with col_b:
                right_tbl = st.selectbox("Right table", table_names, index=min(1, len(table_names) - 1), key="join_right_tbl")
            with col_c:
                how = st.selectbox("Join type", ["inner", "left", "right", "outer"], key="join_how")

            col_d, col_e = st.columns(2)
            with col_d:
                left_on = st.selectbox("Left key", list(tables[left_tbl].columns), key="join_left_key")
            with col_e:
                right_on = st.selectbox("Right key", list(tables[right_tbl].columns), key="join_right_key")

            if st.button("Join Selected Tables"):
                try:
                    joined_df, join_meta = join_tables(tables[left_tbl], tables[right_tbl], left_on, right_on, how=how)
                    joined_name = f"{left_tbl} ⋈ {right_tbl}"
                    tables[joined_name] = joined_df
                    st.session_state.selected_table = joined_name
                    st.session_state.raw_df = joined_df
                    _reset_downstream_state()
                    st.success(f"Joined '{left_tbl}' and '{right_tbl}': {join_meta['joined_rows']:,} rows.")
                except Exception as exc:
                    st.error(f"Join failed: {exc}")

    with st.expander("Preview all loaded tables", expanded=False):
        for table_name, frame in tables.items():
            st.markdown(f"**{table_name}**")
            st.dataframe(frame.head(20), use_container_width=True)


def render_page_ingest_and_profile():
    st.header("1. Ingest & Profile")
    source_choice = st.radio(
        "Choose data source",
        ["Upload Files", "Database"],
        horizontal=True,
    )

    if source_choice == "Upload Files":
        render_upload_source()
    else:
        render_database_source()

    df = st.session_state.raw_df
    if df is None:
        st.info("Upload a file or connect a database to begin.")
        return

    st.divider()
    st.caption(st.session_state.source_label)
    render_database_overview()
    df = st.session_state.raw_df

    if st.session_state.data_profile is None:
        with st.spinner("Profiling dataset..."):
            st.session_state.data_profile = profile_dataset(df)

    profile = st.session_state.data_profile
    dom_info = profile.get("domain_info", {})
    detected_domains = ", ".join(dom_info.get("detected_domains", ["General Dataset"]))
    st.info(f"**Detected Domain(s):** {detected_domains}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Quality Score", f"{profile['quality_score']}/100")
    m2.metric("Rows", f"{profile['rows']:,}")
    m3.metric("Columns", f"{profile['columns']:,}")
    m4.metric("Missing Cells", f"{profile['missing_cells']:,}")
    m5.metric("Duplicates", f"{profile['duplicate_rows']:,}")

    st.subheader("What This Data Appears To Be About")
    st.info(profile["plain_language_summary"])

    st.subheader("Column Profile")
    col_table = pd.DataFrame(
        [
            {
                "column": cp["column"],
                "dtype": cp["dtype"],
                "semantic_type": cp.get("semantic_type", cp["inferred_role"]),
                "role": cp["inferred_role"],
                "meaning": cp["meaning"],
                "missing": f"{cp['missing_count']} ({cp['missing_pct']}%)",
                "unique": cp["unique_count"],
                "outliers": cp["outlier_count"],
                "invalid_dates": cp["invalid_dates_count"],
                "ambiguous_dates": cp.get("ambiguous_dates_count", 0),
                "inconsistent_groups": len(cp["inconsistent_categories"]),
            }
            for cp in profile["column_profiles"]
        ]
    )
    st.dataframe(col_table, use_container_width=True)
    show_dataframe("Raw Dataset Preview", df, "show_raw_dataset")


def render_page_brief():
    st.header("2. Understand the Problem")
    df = st.session_state.raw_df
    profile = st.session_state.data_profile
    if df is None or profile is None:
        st.warning("Load and profile a dataset on Page 1 first.")
        return

    if st.button("Suggest 3–5 Problem Statements from Profile"):
        with st.spinner("Generating problem statement ideas..."):
            st.session_state.problem_suggestions = suggest_problem_statements(profile, df)

    if st.session_state.problem_suggestions:
        st.subheader("Suggested Problem Statements")
        for idx, sug in enumerate(st.session_state.problem_suggestions, 1):
            st.markdown(f"{idx}. {sug}")

    existing = st.session_state.analysis_brief
    default_ps = existing.problem_statement if existing else (
        st.session_state.problem_suggestions[0] if st.session_state.problem_suggestions else ""
    )

    with st.form("analysis_brief_form"):
        problem_statement = st.text_area("Problem Statement", value=default_ps, height=90)
        business_goal = st.text_input(
            "Business Goal",
            value=existing.business_goal if existing else "",
            placeholder="e.g., Increase regional margin by 10% or reduce attrition",
        )
        kpis = st.text_input(
            "Key KPIs (comma-separated)",
            value=", ".join(existing.kpis) if existing else "",
            placeholder="e.g., Total Revenue, Average Salary, Churn Rate",
        )
        col1, col2 = st.columns(2)
        with col1:
            audience = st.text_input(
                "Target Audience",
                value=existing.audience if existing else "Executive Leadership",
            )
        with col2:
            time_period = st.text_input(
                "Time Period",
                value=existing.time_period if existing else "Full available dataset",
            )
        submitted = st.form_submit_button("Generate & Approve Analysis Brief", type="primary")

    if submitted:
        if not problem_statement.strip():
            st.warning("Please enter or pick a problem statement.")
        else:
            brief = build_analysis_brief(
                problem_statement=problem_statement,
                business_goal=business_goal,
                kpis=kpis,
                audience=audience,
                time_period=time_period,
                profile=profile,
                approved=True,
            )
            st.session_state.analysis_brief = brief
            st.success("Analysis Brief approved.")

    if st.session_state.analysis_brief:
        st.subheader("Approved Analysis Brief")
        st.json(st.session_state.analysis_brief.model_dump())


def render_page_clean():
    st.header("3. Clean Data (Universal 3-Tier Engine)")
    df = st.session_state.raw_df
    profile = st.session_state.data_profile
    if df is None or profile is None:
        st.warning("Load and profile a dataset on Page 1 first.")
        return

    val_before = profile.get("validation_before", {})
    with st.expander("Before Cleaning Snapshot", expanded=True):
        bc1, bc2, bc3, bc4, bc5 = st.columns(5)
        bc1.metric("Original Rows", f"{profile['rows']:,}")
        bc2.metric("Original Cols", f"{profile['columns']:,}")
        bc3.metric("Missing Values", f"{profile['missing_cells']:,}")
        bc4.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")
        bc5.metric("Initial Quality", f"{profile['quality_score']}/100")

    if st.button("Propose Cleaning Plan", type="primary") or st.session_state.proposed_plan is None:
        st.session_state.proposed_plan = propose_cleaning_plan(
            df, profile, st.session_state.analysis_brief
        )

    plan: list[CleaningStep] = st.session_state.proposed_plan or []
    if not plan:
        st.success("No cleaning issues detected in the current dataset.")
    else:
        st.subheader("Proposed Cleaning Steps (Category A: Safe | Category B: Conditional | Category C: Manual Review)")
        updated_plan: list[CleaningStep] = []
        method_options = {
            "fill_missing_numeric": ["median", "mean", "zero", "drop_rows"],
            "fill_missing_text": ["unknown", "mode", "drop_rows"],
            "parse_datetime": ["manual_review", "parse_dmy", "parse_mdy", "coerce_nat"],
            "resolve_duplicate_pk": ["manual_review", "keep_first", "keep_latest", "merge_non_null", "remove_confirmed_exact"],
        }
        for idx, step in enumerate(plan):
            c1, c2, c3, c4 = st.columns([1, 2, 2, 4])
            with c1:
                approved = st.checkbox("Approve", value=step.approved, key=f"clean_app_{step.id}_{idx}")
            with c2:
                st.markdown(f"**{step.action}**\n`{step.column}`")
                st.caption(f"{step.tier} · {step.confidence}")
            with c3:
                if step.action in method_options:
                    opts = method_options[step.action]
                    method = st.selectbox(
                        "Method",
                        opts,
                        index=opts.index(step.method) if step.method in opts else 0,
                        key=f"clean_meth_{step.id}_{idx}",
                    )
                else:
                    method = step.method
                    st.caption(f"Method: `{method}`\nRows affected: {step.rows_affected:,}")
            with c4:
                st.write(step.reason)
                if step.action in method_options:
                    st.caption(f"Rows affected: {step.rows_affected:,}")
            updated_plan.append(step.model_copy(update={"approved": approved, "method": method}))

        st.session_state.proposed_plan = updated_plan

        if st.button("Apply Approved Steps", type="primary"):
            with st.spinner("Validating, applying approved steps, and re-validating..."):
                cleaned_df, log = apply_cleaning_plan(df, updated_plan)
            st.session_state.cleaned_df = cleaned_df
            st.session_state.cleaning_log = log
            st.session_state.report = log
            st.session_state.ai_insights = None
            st.session_state.chat_results = []
            st.success("Cleaning complete. Raw data remains untouched.")

    if st.session_state.cleaned_df is not None and st.session_state.cleaning_log is not None:
        log = st.session_state.cleaning_log
        st.divider()
        st.subheader("After Cleaning & Validation Report")
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Final Quality", f"{log['final_quality_score']}/100", delta=round(log["final_quality_score"] - log["original_quality_score"], 1))
        b2.metric("Checks Passed", f"{log['validation_checks_passed_pct']}%")
        b3.metric("Issues Resolved", f"{log['issues_resolved_pct']}%")
        b4.metric("Rows Modified", f"{log.get('rows_modified', 0):,}")
        b5.metric("Rows Removed", f"{log.get('rows_removed', 0):,}")

        if log.get("is_100_percent_clean"):
            st.success("All applicable validation checks passed with zero unresolved critical issues.")
        else:
            st.warning(
                f"Dataset is NOT 100% clean: {len(log.get('unresolved_issues', []))} unresolved issue group(s) remain under the validation policy."
            )

        t_prev, t_corr, t_unres, t_audit = st.tabs(
            ["Cleaned vs Original", "Successfully Corrected", "Unresolved & Manual Review", "Audit Log"]
        )
        with t_prev:
            show_dataframe("Cleaned Data Preview", st.session_state.cleaned_df, "show_cleaned_dataset")
            show_dataframe("Original Data Preview", df, "show_orig_compare")
        with t_corr:
            st.json(log.get("steps", []))
        with t_unres:
            st.markdown("**Unresolved Issues (Post-Cleaning Validation)**")
            unres_rows = [
                {k: (json.dumps(v, default=str) if isinstance(v, (list, dict)) else v) for k, v in item.items()}
                for item in log.get("unresolved_issues", [])
            ]
            st.dataframe(unres_rows, use_container_width=True)
            st.markdown("**Records / Rules Requiring Manual Review**")
            rev_rows = [
                {k: (json.dumps(v, default=str) if isinstance(v, (list, dict)) else v) for k, v in item.items()}
                for item in log.get("manual_review_items", [])
            ]
            st.dataframe(rev_rows, use_container_width=True)
        with t_audit:
            st.caption(f"Total recorded audit entries: {log.get('audit_log_count', len(log.get('audit_log', []))):,}")
            audit_df = pd.DataFrame(log.get("audit_log", [])[:1000])
            st.dataframe(audit_df, use_container_width=True)

        dl1, dl2, dl3, dl4, dl5 = st.columns(5)
        with dl1:
            st.download_button(
                "Cleaned CSV",
                data=st.session_state.cleaned_df.to_csv(index=False),
                file_name="cleaned_data.csv",
                mime="text/csv",
            )
        with dl2:
            st.download_button(
                "Cleaned Excel",
                data=export_to_excel_bytes({"cleaned_data": st.session_state.cleaned_df}),
                file_name="cleaned_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with dl3:
            st.download_button(
                "Audit Log (CSV)",
                data=export_audit_log_csv(log),
                file_name="cleaning_audit_log.csv",
                mime="text/csv",
            )
        with dl4:
            st.download_button(
                "Audit Log (Excel)",
                data=export_audit_log_excel(log),
                file_name="cleaning_audit_log.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with dl5:
            st.download_button(
                "Audit Report (JSON)",
                data=json.dumps({k: v for k, v in log.items() if k != "validation_after"}, indent=2, default=str),
                file_name="cleaning_audit_report.json",
                mime="application/json",
            )


def _active_analysis_df():
    if st.session_state.transformed_df is not None:
        return st.session_state.transformed_df
    if st.session_state.cleaned_df is not None:
        return st.session_state.cleaned_df
    return st.session_state.raw_df


def render_page_transform():
    st.header("4. Transform & ETL")
    base_df = st.session_state.cleaned_df if st.session_state.cleaned_df is not None else st.session_state.raw_df
    if base_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    num_cols = base_df.select_dtypes(include="number").columns.tolist()
    all_cols = base_df.columns.tolist()
    dt_cols = base_df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    with st.expander("Add Derived Column (Arithmetic)", expanded=False):
        if len(num_cols) >= 1:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                new_col = st.text_input("New column name", value="derived_metric", key="etl_new_col")
            with c2:
                left_col = st.selectbox("Left column", num_cols, key="etl_left")
            with c3:
                op = st.selectbox("Operator", ["divide", "multiply", "add", "subtract"], key="etl_op")
            with c4:
                right_col = st.selectbox("Right column", num_cols, index=min(1, len(num_cols) - 1), key="etl_right")
            if st.button("Add Arithmetic Step"):
                step = TransformStep(
                    id=f"etl_{len(st.session_state.transform_steps) + 1}",
                    operation="derived_arithmetic",
                    params={"new_column": new_col, "left_column": left_col, "operator": op, "right_column": right_col},
                    reason=f"Compute {new_col} = {left_col} {op} {right_col}",
                )
                st.session_state.transform_steps.append(step)
                st.success(f"Added step: {step.reason}")

    if dt_cols:
        with st.expander("Extract Date Part", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                src_dt = st.selectbox("Datetime column", dt_cols, key="etl_dt_col")
            with c2:
                part = st.selectbox("Part", ["year", "month", "quarter", "day_of_week"], key="etl_dt_part")
            if st.button("Add Date Part Step"):
                step = TransformStep(
                    id=f"etl_{len(st.session_state.transform_steps) + 1}",
                    operation="extract_date_part",
                    params={"source_column": src_dt, "part": part},
                    reason=f"Extract {part} from {src_dt}",
                )
                st.session_state.transform_steps.append(step)
                st.success(f"Added step: {step.reason}")

    with st.expander("Filter Rows", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            f_col = st.selectbox("Column", all_cols, key="etl_flt_col")
        with c2:
            f_op = st.selectbox("Condition", ["==", "!=", ">", ">=", "<", "<=", "contains"], key="etl_flt_op")
        with c3:
            f_val = st.text_input("Value", key="etl_flt_val")
        if st.button("Add Filter Step"):
            step = TransformStep(
                id=f"etl_{len(st.session_state.transform_steps) + 1}",
                operation="filter_rows",
                params={"column": f_col, "operator": f_op, "value": f_val},
                reason=f"Filter {f_col} {f_op} {f_val}",
            )
            st.session_state.transform_steps.append(step)
            st.success(f"Added step: {step.reason}")

    if st.session_state.transform_steps:
        st.subheader("Queued Transform Pipeline")
        for idx, s in enumerate(st.session_state.transform_steps):
            s.approved = st.checkbox(f"{s.id}: {s.reason}", value=s.approved, key=f"etl_chk_{s.id}_{idx}")

    col_run, col_star = st.columns(2)
    with col_run:
        if st.button("Run Transform Pipeline", type="primary"):
            try:
                t_df, t_log = apply_transform_pipeline(base_df, st.session_state.transform_steps)
                st.session_state.transformed_df = t_df
                st.session_state.transform_log = t_log
                st.success(f"Pipeline applied: {t_df.shape[0]:,} rows, {t_df.shape[1]:,} columns.")
            except Exception as exc:
                st.error(f"Transform failed: {exc}")
    with col_star:
        if st.button("Build Fact & Dimension Model"):
            active = _active_analysis_df()
            st.session_state.star_schema = build_star_schema(active)
            st.success("Star schema built.")

    active = _active_analysis_df()
    show_dataframe("Active Transformed Data", active, "show_transformed_dataset")

    if st.session_state.star_schema:
        ss = st.session_state.star_schema
        st.subheader("Fact & Dimension Model")
        st.write("Relationships:", ss["relationships"])
        st.caption(f"Fact rows: {len(ss['fact_main']):,} | Dimensions: {', '.join(ss['dimensions'].keys()) or 'None'}")

    st.subheader("Export Data & Pipeline")
    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        st.download_button(
            "Export CSV",
            data=active.to_csv(index=False),
            file_name="transformed_data.csv",
            mime="text/csv",
        )
    with ex2:
        tables_to_export = (
            {"fact_main": st.session_state.star_schema["fact_main"], **st.session_state.star_schema["dimensions"]}
            if st.session_state.star_schema
            else {"data": active}
        )
        st.download_button(
            "Export Excel (.xlsx)",
            data=export_to_excel_bytes(tables_to_export),
            file_name="analytics_export.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with ex3:
        if st.session_state.transform_log:
            st.download_button(
                "Save Pipeline (JSON)",
                data=json.dumps(st.session_state.transform_log["replayable_pipeline"], indent=2),
                file_name="etl_pipeline.json",
                mime="application/json",
            )

    with st.expander("Export to SQLite Database Table", expanded=False):
        db_out = st.text_input("SQLite output path", value="exports/analytics.db", key="etl_sqlite_path")
        tbl_out = st.text_input("Table name", value="cleaned_analytics", key="etl_sqlite_table")
        if st.button("Write to SQLite"):
            try:
                written = export_to_sqlite(active, db_out, tbl_out)
                st.success(f"Exported {len(active):,} rows to `{db_out}` table `{written}`.")
            except Exception as exc:
                st.error(f"SQLite export failed: {exc}")


def render_page_eda():
    st.header("5. Exploratory Data Analysis (EDA)")
    active_df = _active_analysis_df()
    if active_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    recs = recommend_eda_analyses(active_df, st.session_state.data_profile, st.session_state.analysis_brief)
    st.subheader("Recommended & Available Analyses")

    selected_ids: list[str] = []
    for rec in recs:
        disabled = rec.get("available") is False
        checked = st.checkbox(
            f"**{rec['label']}** — {rec['reason']}",
            value=rec["recommended"] and not disabled,
            disabled=disabled,
            key=f"eda_sel_{rec['id']}",
        )
        if checked and not disabled:
            selected_ids.append(rec["id"])

    if st.button("Run Selected EDA Analyses", type="primary"):
        if not selected_ids:
            st.warning(
                "No EDA analyses selected or available for the active table/sheet "
                "(for example, a 'Read_Me' sheet with no numeric/categorical metrics). "
                "Please select a data table on Page 1 or check at least one analysis."
            )
        else:
            with st.spinner("Computing EDA on full dataset..."):
                st.session_state.eda_results = run_eda_analyses(active_df, selected_ids)

    for idx, res in enumerate(st.session_state.eda_results):
        st.subheader(res["title"])
        st.info(res["one_line_meaning"])
        st.plotly_chart(res["chart"], use_container_width=True, key=f"eda_chart_{idx}")
        st.json(res["key_numbers"])
        st.divider()


def render_page_insights_and_chat():
    st.header("6. Insights & Chat")
    active_df = _active_analysis_df()
    if active_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    if st.button("Generate Business-Impact Ranked Insights", type="primary"):
        with st.spinner("Ranking findings by business impact..."):
            st.session_state.ranked_insights = generate_ranked_insights(
                active_df,
                eda_results=st.session_state.eda_results,
                brief=st.session_state.analysis_brief,
            )

    if st.session_state.ranked_insights:
        st.subheader("Impact-Ranked Business Insights")
        for ins in st.session_state.ranked_insights:
            with st.expander(f"#{ins.impact_rank} · {ins.title} ({ins.confidence} Confidence)", expanded=True):
                st.markdown(f"**Finding:** {ins.finding}")
                st.markdown(f"**Evidence:** {ins.evidence}")
                st.markdown(f"**Recommended Action:** {ins.recommended_action}")
                st.caption(f"Caveat: {ins.caveat}")

    st.divider()
    if st.button("Generate Narrative AI Summary"):
        with st.spinner("Generating insights..."):
            st.session_state.ai_insights = generate_ai_insights(active_df)

    if st.session_state.ai_insights:
        st.subheader("Narrative Summary")
        st.write(st.session_state.ai_insights)

    st.subheader("Chat with Data")
    query = st.text_input(
        "Ask a question or request a chart",
        placeholder="Example: top 10 highest revenue based on region",
        key="chat_query_input",
    )

    if st.button("Ask"):
        if not query.strip():
            st.warning("Enter a question first.")
        else:
            q = query.strip()
            with st.spinner("Choosing the best answer format..."):
                fig, chart_config = generate_ai_chart(active_df, q, return_config=True)

            if fig is not None:
                with st.spinner("Explaining chart..."):
                    explanation = explain_chart(active_df, q, chart_config)
                st.session_state.chat_results.append(
                    {
                        "query": q,
                        "type": "chart",
                        "fig": fig,
                        "chart_config": chart_config,
                        "explanation": explanation,
                    }
                )
            else:
                with st.spinner("Answering from data..."):
                    answer = chat_with_data(active_df, q)
                st.session_state.chat_results.append(
                    {
                        "query": q,
                        "type": "text",
                        "answer": answer,
                    }
                )

    for idx, item in enumerate(reversed(st.session_state.chat_results)):
        st.markdown(f"**Q:** {item['query']}")
        if item["type"] == "chart":
            if item.get("chart_config") and item["chart_config"].get("reason"):
                st.caption(item["chart_config"]["reason"])
            st.plotly_chart(item["fig"], use_container_width=True, key=f"chat_chart_{idx}")
            st.subheader("Insight")
            st.write(item["explanation"])
        else:
            st.subheader("Answer")
            st.write(item["answer"])
        st.divider()


def render_page_dashboard():
    st.header("7. Interactive Dashboard")
    active_df = _active_analysis_df()
    if active_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    if st.session_state.dashboard_charts is None:
        st.session_state.dashboard_charts = generate_default_dashboard(
            active_df, st.session_state.analysis_brief
        )

    # Global filters & drill-down
    dt_cols = active_df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    cat_cols = [
        c for c in active_df.select_dtypes(exclude=["number", "datetime", "datetimetz"]).columns
        if not c.endswith("_is_outlier") and active_df[c].nunique(dropna=True) <= 40
    ]

    with st.expander("Global Filters & Drill-Down", expanded=True):
        cat_filters = {}
        filter_cols = cat_cols[:3]
        if filter_cols:
            f_cols = st.columns(len(filter_cols))
            for i, col in enumerate(filter_cols):
                with f_cols[i]:
                    opts = sorted(active_df[col].dropna().astype(str).unique().tolist())
                    sel = st.multiselect(f"Filter {col}", opts, key=f"dash_flt_{col}")
                    if sel:
                        cat_filters[col] = sel

        date_col = dt_cols[0] if dt_cols else None
        date_range = None
        if date_col:
            valid_dates = pd.to_datetime(active_df[date_col], errors="coerce").dropna()
            if not valid_dates.empty:
                min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
                picked = st.date_input(f"Date Range ({date_col})", value=(min_d, max_d), key="dash_date_rng")
                if isinstance(picked, (tuple, list)) and len(picked) == 2:
                    date_range = picked

        drill_col, drill_val = None, None
        if cat_cols:
            d1, d2 = st.columns(2)
            with d1:
                drill_col = st.selectbox("Drill-down Dimension", ["(None)"] + cat_cols, key="dash_drill_col")
            with d2:
                if drill_col != "(None)":
                    d_opts = ["(All)"] + sorted(active_df[drill_col].dropna().astype(str).unique().tolist())
                    drill_val = st.selectbox(f"Drill-down Value ({drill_col})", d_opts, key="dash_drill_val")

    filtered_df = apply_global_filters(
        active_df,
        cat_filters=cat_filters,
        date_col=date_col,
        date_range=date_range,
        drill_col=None if drill_col == "(None)" else drill_col,
        drill_val=drill_val,
    )

    # Plain-language chart editor
    with st.expander("Add, Edit, or Remove Charts in Plain Language", expanded=False):
        nl_cmd = st.text_input(
            "Describe chart change",
            placeholder="e.g., 'add pie chart of revenue by category' or 'remove chart 2'",
            key="dash_nl_cmd",
        )
        c_apply, c_reset = st.columns([1, 1])
        with c_apply:
            if st.button("Apply Chart Change") and nl_cmd.strip():
                updated_charts, msg = apply_chart_nl_command(
                    filtered_df, nl_cmd.strip(), st.session_state.dashboard_charts
                )
                st.session_state.dashboard_charts = updated_charts
                st.info(msg)
        with c_reset:
            if st.button("Reset Default Dashboard"):
                st.session_state.dashboard_charts = generate_default_dashboard(
                    active_df, st.session_state.analysis_brief
                )

    tab_exec, tab_trends, tab_segs, tab_detail = st.tabs(
        ["Executive Summary", "Trends", "Segments", "Detail Table"]
    )

    def _render_tab_charts(tab_name: str):
        charts = [
            (i, spec)
            for i, spec in enumerate(st.session_state.dashboard_charts)
            if spec.page == tab_name
        ]
        if not charts:
            st.info(f"No charts assigned to {tab_name} yet.")
            return
        for idx, spec in charts:
            fig = build_chart(filtered_df, spec.model_dump())
            if fig is not None:
                st.caption(f"Chart #{idx + 1}: {spec.reason}")
                st.plotly_chart(fig, use_container_width=True, key=f"dash_{tab_name}_{spec.id}_{idx}")

    with tab_exec:
        kpis = compute_kpi_cards(filtered_df, st.session_state.analysis_brief)
        cols = st.columns(len(kpis))
        for i, card in enumerate(kpis):
            cols[i].metric(card["label"], card["value"])
        _render_tab_charts("Executive Summary")

    with tab_trends:
        _render_tab_charts("Trends")

    with tab_segs:
        _render_tab_charts("Segments")

    with tab_detail:
        st.caption(f"Showing {len(filtered_df):,} filtered records.")
        show_dataframe("Filtered Detail Table", filtered_df, "dash_detail_tbl")
        st.download_button(
            "Download Filtered Data (CSV)",
            data=filtered_df.to_csv(index=False),
            file_name="dashboard_filtered.csv",
            mime="text/csv",
        )


def render_page_report():
    st.header("8. Business Report (DOCX & PDF)")
    active_df = _active_analysis_df()
    if active_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    st.write(
        "Download a complete business report containing the problem statement, data quality summary, "
        "cleaning log, EDA charts, impact-ranked insights, recommendations, and limitations."
    )

    c1, c2 = st.columns(2)
    with c1:
        docx_bytes = generate_docx_report(
            active_df,
            profile=st.session_state.data_profile,
            brief=st.session_state.analysis_brief,
            cleaning_log=st.session_state.cleaning_log,
            eda_results=st.session_state.eda_results,
            ranked_insights=st.session_state.ranked_insights,
        )
        st.download_button(
            "Download Report (.docx)",
            data=docx_bytes,
            file_name="business_analytics_report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary",
        )

    with c2:
        pdf_bytes = generate_pdf_report(
            active_df,
            profile=st.session_state.data_profile,
            brief=st.session_state.analysis_brief,
            cleaning_log=st.session_state.cleaning_log,
            eda_results=st.session_state.eda_results,
            ranked_insights=st.session_state.ranked_insights,
        )
        st.download_button(
            "Download Report (.pdf)",
            data=pdf_bytes,
            file_name="business_analytics_report.pdf",
            mime="application/pdf",
            type="primary",
        )


def render_page_powerbi():
    st.header("9. Power BI Export")
    active_df = _active_analysis_df()
    if active_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    bundle = build_powerbi_bundle(active_df, brief=st.session_state.analysis_brief)

    st.download_button(
        "Download Power BI Bundle (.zip: Clean Fact/Dim CSVs + DAX + Layout Guide)",
        data=bundle["zip_bytes"],
        file_name="powerbi_export_bundle.zip",
        mime="application/zip",
        type="primary",
    )

    st.subheader("Suggested Relationships")
    if bundle["relationships"]:
        st.dataframe(bundle["relationships"], use_container_width=True)
    else:
        st.info("No dimension relationships detected; export contains `fact_main`.")

    st.subheader("DAX Measures")
    st.code("\n\n".join(m["dax"] for m in bundle["dax_measures"]), language="dax")

    st.subheader("Page Layout Guide")
    st.markdown(bundle["layout_guide"])


def render_page_ml():
    st.header("10. Machine Learning (Optional)")
    active_df = _active_analysis_df()
    if active_df is None:
        st.warning("Load a dataset on Page 1 first.")
        return

    check = assess_ml_applicability(active_df, st.session_state.analysis_brief)
    if check["needed"]:
        st.success(f"Recommended ML Task: **{check['suggested_task']}** — {check['reason']}")
    else:
        st.info(f"ML Not Required by Brief: {check['reason']} You can still run an optional experiment below.")

    if check["size_warning"]:
        st.warning(check["size_warning"])

    if check["too_small"]:
        st.error("Dataset has fewer than 30 rows; ML training is disabled to avoid misleading results.")
        return

    task_options = ["regression", "classification", "forecasting", "clustering"]
    default_idx = task_options.index(check["suggested_task"]) if check["suggested_task"] in task_options else 0
    task = st.selectbox("ML Task", task_options, index=default_idx, key="ml_task_sel")

    target_col = None
    date_col = None
    if task != "clustering":
        if task == "classification":
            candidates = active_df.select_dtypes(exclude=["number", "datetime", "datetimetz"]).columns.tolist()
        else:
            candidates = [c for c in active_df.select_dtypes(include="number").columns if not c.endswith("_is_outlier")]
        if candidates:
            target_col = st.selectbox("Target Column", candidates, key="ml_target_sel")

    if task == "forecasting":
        dt_cols = active_df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
        if dt_cols:
            date_col = st.selectbox("Date Column", dt_cols, key="ml_date_sel")

    if st.button("Train & Compare with Baseline", type="primary"):
        try:
            with st.spinner("Training scikit-learn model and checking for data leakage..."):
                st.session_state.ml_result = train_and_evaluate_ml(
                    active_df, task=task, target_col=target_col, date_col=date_col
                )
        except Exception as exc:
            st.error(f"ML training failed: {exc}")

    if st.session_state.ml_result:
        res = st.session_state.ml_result
        st.subheader(f"Results: {res['model_name']}")
        st.info(res["baseline_comparison"])
        st.json(res["metrics"])
        if res["leakage_warnings"]:
            st.subheader("Data Leakage & Feature Checks")
            for w in res["leakage_warnings"]:
                st.warning(w)


init_state()
inject_styles()

with st.sidebar:
    st.markdown("### Workflow Stages")
    page = st.radio(
        "Navigate",
        [
            "1. Ingest & Profile",
            "2. Understand Problem",
            "3. Clean Data",
            "4. Transform & ETL",
            "5. EDA",
            "6. Insights & Chat",
            "7. Dashboard",
            "8. Report",
            "9. Power BI Export",
            "10. ML (Optional)",
        ],
        label_visibility="collapsed",
    )
    if st.session_state.raw_df is not None:
        st.divider()
        st.caption(f"Active rows: {len(st.session_state.raw_df):,}")
        if st.session_state.analysis_brief:
            st.success("Brief: Approved")
        if st.session_state.cleaned_df is not None:
            st.success("Data: Cleaned")

st.markdown(
    """
    <div style="text-align:center; padding: 1.2rem 0 0.4rem;">
        <div style="
            display:inline-block;
            font-size:0.65rem;
            font-weight:700;
            letter-spacing:0.18em;
            text-transform:uppercase;
            color:#38d5c8;
            background:rgba(56,213,200,0.08);
            border:1px solid rgba(56,213,200,0.18);
            border-radius:50px;
            padding:0.35rem 1.1rem;
            margin-bottom:1rem;
        ">✦ AI-Powered Analytics</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("AI Data Analyst Tool v2")

if page == "1. Ingest & Profile":
    render_page_ingest_and_profile()
elif page == "2. Understand Problem":
    render_page_brief()
elif page == "3. Clean Data":
    render_page_clean()
elif page == "4. Transform & ETL":
    render_page_transform()
elif page == "5. EDA":
    render_page_eda()
elif page == "6. Insights & Chat":
    render_page_insights_and_chat()
elif page == "7. Dashboard":
    render_page_dashboard()
elif page == "8. Report":
    render_page_report()
elif page == "9. Power BI Export":
    render_page_powerbi()
else:
    render_page_ml()

# ── Footer ──
st.markdown(
    """
    <div style="
        text-align:center;
        padding:3rem 0 1.5rem;
        margin-top:3rem;
    ">
        <div style="
            width:60%;
            max-width:400px;
            height:1px;
            margin:0 auto 1.2rem;
            background:linear-gradient(90deg, transparent, rgba(56,213,200,0.2), rgba(167,139,250,0.15), transparent);
        "></div>
        <p style="
            color:#475569;
            font-size:0.75rem;
            font-weight:500;
            letter-spacing:0.04em;
        ">
            Built with ✦ AI Data Analyst Tool
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
