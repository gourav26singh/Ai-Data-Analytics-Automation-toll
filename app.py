import hashlib

import streamlit as st

from modules.data_cleaning import clean_data
from modules.data_loader import (
    load_mysql,
    load_mysql_database,
    load_postgres,
    load_postgres_database,
    load_sqlite,
    load_sqlite_database,
    load_uploaded_files,
)
from modules.insights import (
    chat_with_data,
    explain_chart,
    generate_ai_chart,
    generate_ai_insights,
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
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_dataset(df, label, signature):
    if st.session_state.source_signature != signature:
        st.session_state.cleaned_df = None
        st.session_state.report = None

    st.session_state.raw_df = df
    st.session_state.database_tables = None
    st.session_state.selected_table = None
    st.session_state.source_label = label
    st.session_state.source_signature = signature


def set_database_tables(tables, label, signature):
    if st.session_state.source_signature != signature:
        st.session_state.cleaned_df = None
        st.session_state.report = None

    st.session_state.database_tables = tables
    st.session_state.source_label = label
    st.session_state.source_signature = signature

    first_table = next(iter(tables), None)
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
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
        help="Files are combined row-wise. A source_file column is added when you upload more than one file.",
    )

    if not uploaded_files:
        st.info("Upload one or more CSV files to begin. Excel is supported when the required pandas engine is installed.")
        return

    try:
        with st.spinner("Reading uploaded files..."):
            df = load_uploaded_files(uploaded_files)

        label = ", ".join(file.name for file in uploaded_files)
        set_dataset(df, f"Uploaded files: {label}", upload_signature(uploaded_files))
        st.success(f"Loaded {len(uploaded_files)} file(s), {df.shape[0]:,} rows, {df.shape[1]:,} columns.")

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
        st.session_state.cleaned_df = None
        st.session_state.report = None

    st.session_state.raw_df = tables[st.session_state.selected_table]

    with st.expander("Preview all loaded tables", expanded=False):
        for table_name, frame in tables.items():
            st.markdown(f"**{table_name}**")
            st.dataframe(frame.head(20), use_container_width=True)


def render_loaded_dataset():
    df = st.session_state.raw_df

    if df is None:
        st.info("Choose a file upload or database connection to start.")
        return

    st.divider()

    st.caption(st.session_state.source_label)
    render_database_overview()
    df = st.session_state.raw_df

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Rows", f"{df.shape[0]:,}")
    metric2.metric("Columns", f"{df.shape[1]:,}")
    metric3.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")

    show_dataframe("Dataset Preview", df, "show_raw_dataset")
    show_summary(df)

    # Ask user whether to remove duplicate rows before cleaning
    remove_dups = st.checkbox("Remove duplicate rows before cleaning", value=True)

    if st.button("Clean Data", type="primary"):
        with st.spinner("Cleaning dataset..."):
            cleaned_df, report = clean_data(df, remove_duplicates=remove_dups)

        st.session_state.cleaned_df = cleaned_df
        st.session_state.report = report
        st.success("Data cleaned successfully.")


def render_cleaned_dataset():
    cleaned_df = st.session_state.cleaned_df

    if cleaned_df is None:
        return

    st.divider()
    st.subheader("Cleaning Report")
    st.json(st.session_state.report)

    show_dataframe("Cleaned Data", cleaned_df, "show_cleaned_dataset")

    st.download_button(
        "Download Cleaned Data",
        data=cleaned_df.to_csv(index=False),
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

    st.divider()

    if st.button("Generate AI Insights"):
        with st.spinner("Generating insights..."):
            result = generate_ai_insights(cleaned_df)

        st.subheader("AI Insights")
        st.write(result)

    st.subheader("Chat with Data")
    query = st.text_input(
        "Ask a question or request a chart",
        placeholder="Example: top 10 highest runs based on ground",
    )

    if st.button("Ask"):
        if not query.strip():
            st.warning("Enter a question first.")
            return

        with st.spinner("Choosing the best answer format..."):
            fig, chart_config = generate_ai_chart(cleaned_df, query.strip(), return_config=True)

        if fig is not None:
            st.subheader("Generated Chart")

            if chart_config and chart_config.get("reason"):
                st.caption(chart_config["reason"])

            st.plotly_chart(fig, use_container_width=True)

            with st.spinner("Explaining chart..."):
                explanation = explain_chart(cleaned_df, query.strip(), chart_config)

            st.subheader("Insight")
            st.write(explanation)
            return

        with st.spinner("Answering from data..."):
            answer = chat_with_data(cleaned_df, query.strip())

        st.subheader("Answer")
        st.write(answer)


init_state()
inject_styles()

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

st.title("AI Data Analyst Automation Tool")

st.markdown(
    """
    <p style="
        text-align:center;
        color:#94a3b8;
        font-size:1.05rem;
        font-weight:400;
        margin-top:-0.5rem;
        margin-bottom:0.8rem;
        line-height:1.6;
    ">
        Upload files or connect a database · Clean & transform · Generate insights & charts with AI
    </p>
    <div style="text-align:center; margin-bottom:1.8rem;">
        <span style="display:inline-block; font-size:0.72rem; font-weight:600; color:#a78bfa;
            background:rgba(167,139,250,0.08); border:1px solid rgba(167,139,250,0.15);
            border-radius:50px; padding:0.25rem 0.8rem; margin:0 0.25rem;">📊 Smart Cleaning</span>
        <span style="display:inline-block; font-size:0.72rem; font-weight:600; color:#38d5c8;
            background:rgba(56,213,200,0.08); border:1px solid rgba(56,213,200,0.15);
            border-radius:50px; padding:0.25rem 0.8rem; margin:0 0.25rem;">💬 Chat with Data</span>
        <span style="display:inline-block; font-size:0.72rem; font-weight:600; color:#fb7185;
            background:rgba(251,113,133,0.08); border:1px solid rgba(251,113,133,0.15);
            border-radius:50px; padding:0.25rem 0.8rem; margin:0 0.25rem;">📈 AI Visualizations</span>
    </div>
    """,
    unsafe_allow_html=True,
)

source_choice = st.radio(
    "Choose data source",
    ["Upload Files", "Database"],
    horizontal=True,
)

if source_choice == "Upload Files":
    render_upload_source()
else:
    render_database_source()

render_loaded_dataset()
render_cleaned_dataset()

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
