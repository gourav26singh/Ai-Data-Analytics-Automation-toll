"""Data ingestion module for CSV, Excel, and read-only SQL database access."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
import pymysql


class ReadOnlySQLError(ValueError):
    """Raised when a SQL query is not strictly read-only."""


_ALLOWED_SQL_START = {"SELECT", "WITH", "EXPLAIN", "SHOW", "DESCRIBE", "DESC"}
_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|DETACH|"
    r"GRANT|REVOKE|MERGE|CALL|EXEC|EXECUTE|VACUUM|REINDEX|PRAGMA|COPY|INTO\s+OUTFILE)\b",
    re.IGNORECASE,
)


def _strip_sql_comments_and_literals(sql: str) -> str:
    """Remove SQL comments and single-quoted string literals for safe keyword inspection."""
    no_block_comments = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line_comments = re.sub(r"--[^\r\n]*", " ", no_block_comments)
    no_literals = re.sub(r"'(?:''|[^'])*'", " '' ", no_line_comments)
    return no_literals.strip()


def validate_readonly_sql(query: str) -> str:
    """Validate that a SQL query is a single read-only statement.

    Raises ReadOnlySQLError if the query is empty, contains multiple statements,
    starts with a non-read keyword, or contains destructive/write keywords.
    """
    if not query or not str(query).strip():
        raise ReadOnlySQLError("SQL query cannot be empty.")

    cleaned = _strip_sql_comments_and_literals(str(query))
    if not cleaned:
        raise ReadOnlySQLError("SQL query contains no executable statement.")

    without_trailing_semi = cleaned.rstrip(";").strip()
    if ";" in without_trailing_semi:
        raise ReadOnlySQLError("Multiple SQL statements are not allowed.")

    first_token_match = re.match(r"^\(*\s*([A-Za-z]+)", without_trailing_semi)
    if not first_token_match:
        raise ReadOnlySQLError("Could not parse SQL statement type.")

    first_keyword = first_token_match.group(1).upper()
    if first_keyword not in _ALLOWED_SQL_START:
        raise ReadOnlySQLError(
            f"Only read-only queries ({', '.join(sorted(_ALLOWED_SQL_START))}) are allowed; got '{first_keyword}'."
        )

    forbidden_match = _FORBIDDEN_SQL_KEYWORDS.search(without_trailing_semi)
    if forbidden_match:
        raise ReadOnlySQLError(
            f"Destructive or write SQL keyword '{forbidden_match.group(0).upper()}' is not allowed."
        )

    return str(query).strip()


def load_csv(file: Any) -> pd.DataFrame:
    """Load a CSV file-like object or path into a DataFrame."""
    if hasattr(file, "seek"):
        file.seek(0)
    return pd.read_csv(file)


def load_json(file: Any) -> pd.DataFrame:
    """Load a JSON file-like object or path into a DataFrame."""
    if hasattr(file, "seek"):
        file.seek(0)
    try:
        return pd.read_json(file)
    except ValueError:
        if hasattr(file, "seek"):
            file.seek(0)
        return pd.read_json(file, lines=True)


def load_excel(file: Any) -> pd.DataFrame:
    """Load the first sheet of an Excel file-like object or path into a DataFrame."""
    if hasattr(file, "seek"):
        file.seek(0)
    return pd.read_excel(file)


def load_excel_sheets(file: Any) -> dict[str, pd.DataFrame]:
    """Load all sheets of an Excel workbook into a dictionary of DataFrames."""
    if hasattr(file, "seek"):
        file.seek(0)
    sheets = pd.read_excel(file, sheet_name=None)
    return {str(name): frame for name, frame in sheets.items()}


def load_uploaded_file(file: Any) -> pd.DataFrame:
    """Load a single uploaded CSV or Excel file."""
    name = file.name.lower()

    if name.endswith(".csv"):
        return load_csv(file)

    if name.endswith(".json"):
        return load_json(file)

    if name.endswith((".xlsx", ".xls")):
        return load_excel(file)

    raise ValueError(f"Unsupported file type: {file.name}")


def load_uploaded_files(files: list[Any]) -> pd.DataFrame:
    """Load and concatenate multiple uploaded CSV/Excel files row-wise."""
    frames = []

    for file in files:
        frame = load_uploaded_file(file)

        if len(files) > 1:
            frame = frame.copy()
            frame.insert(0, "source_file", file.name)

        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True, sort=False)


def load_uploaded_tables(files: list[Any]) -> dict[str, pd.DataFrame]:
    """Load uploaded CSVs and all sheets of Excel workbooks into a table dictionary."""
    tables: dict[str, pd.DataFrame] = {}

    for file in files:
        name = file.name
        lower = name.lower()
        if lower.endswith(".csv"):
            tables[name] = load_csv(file)
        elif lower.endswith(".json"):
            tables[name] = load_json(file)
        elif lower.endswith((".xlsx", ".xls")):
            sheets = load_excel_sheets(file)
            for sheet_name, frame in sheets.items():
                key = f"{name} :: {sheet_name}" if len(files) > 1 or len(sheets) > 1 else name
                tables[key] = frame
        else:
            raise ValueError(f"Unsupported file type: {name}")

    return tables


def join_tables(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: str,
    right_on: str,
    how: str = "inner",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join two DataFrames safely and return (joined_df, join_metadata)."""
    valid_how = {"inner", "left", "right", "outer"}
    if how not in valid_how:
        raise ValueError(f"Invalid join type '{how}'. Choose from {sorted(valid_how)}.")
    if left_on not in left_df.columns:
        raise ValueError(f"Left join column '{left_on}' not found.")
    if right_on not in right_df.columns:
        raise ValueError(f"Right join column '{right_on}' not found.")

    joined = pd.merge(
        left_df,
        right_df,
        left_on=left_on,
        right_on=right_on,
        how=how,
        suffixes=("_left", "_right"),
    )
    meta = {
        "how": how,
        "left_on": left_on,
        "right_on": right_on,
        "left_rows": int(len(left_df)),
        "right_rows": int(len(right_df)),
        "joined_rows": int(len(joined)),
        "joined_columns": int(joined.shape[1]),
    }
    return joined, meta


def _limit_clause(row_limit: int) -> str:
    row_limit = int(row_limit or 0)
    return f" LIMIT {row_limit}" if row_limit > 0 else ""


def _quote_sqlite_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _quote_mysql_identifier(name: str) -> str:
    return "`" + str(name).replace("`", "``") + "`"


def _quote_postgres_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _connect_sqlite_readonly(db_path: str) -> sqlite3.Connection:
    if db_path == ":memory:":
        return sqlite3.connect(":memory:")
    resolved = Path(db_path).expanduser().resolve()
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = resolved.as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def load_sqlite(db_path: str, query: str) -> pd.DataFrame:
    """Execute a read-only SQL query against a SQLite database."""
    safe_query = validate_readonly_sql(query)
    with _connect_sqlite_readonly(db_path) as conn:
        return pd.read_sql_query(safe_query, conn)


def list_sqlite_tables(db_path: str) -> list[str]:
    """List user tables in a SQLite database."""
    query = """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name
    """

    with _connect_sqlite_readonly(db_path) as conn:
        rows = conn.execute(query).fetchall()

    return [row[0] for row in rows]


def load_sqlite_database(db_path: str, row_limit: int = 0) -> dict[str, pd.DataFrame]:
    """Load all user tables from a SQLite database in read-only mode."""
    tables: dict[str, pd.DataFrame] = {}

    with _connect_sqlite_readonly(db_path) as conn:
        for table_name in list_sqlite_tables(db_path):
            quoted_table = _quote_sqlite_identifier(table_name)
            query = f"SELECT * FROM {quoted_table}{_limit_clause(row_limit)}"
            tables[table_name] = pd.read_sql_query(query, conn)

    return tables


def load_mysql(
    host: str,
    user: str,
    password: str,
    database: str,
    query: str,
    port: int = 3306,
) -> pd.DataFrame:
    """Execute a read-only SQL query against a MySQL database."""
    safe_query = validate_readonly_sql(query)
    conn = pymysql.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=database,
        charset="utf8mb4",
    )

    try:
        with conn.cursor() as cursor:
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
        return pd.read_sql_query(safe_query, conn)
    finally:
        conn.close()


def list_mysql_tables(
    host: str,
    user: str,
    password: str,
    database: str,
    port: int = 3306,
) -> list[str]:
    """List base tables in a MySQL database."""
    conn = pymysql.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=database,
        charset="utf8mb4",
    )

    try:
        query = """
            SELECT TABLE_NAME
            FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = %s
              AND TABLE_TYPE = 'BASE TABLE'
            ORDER BY TABLE_NAME
        """
        with conn.cursor() as cursor:
            cursor.execute(query, (database,))
            rows = cursor.fetchall()

        return [row[0] for row in rows]
    finally:
        conn.close()


def load_mysql_database(
    host: str,
    user: str,
    password: str,
    database: str,
    port: int = 3306,
    row_limit: int = 0,
) -> dict[str, pd.DataFrame]:
    """Load all base tables from a MySQL database."""
    conn = pymysql.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=database,
        charset="utf8mb4",
    )

    try:
        with conn.cursor() as cursor:
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
        tables: dict[str, pd.DataFrame] = {}
        for table_name in list_mysql_tables(host, user, password, database, port):
            quoted_table = _quote_mysql_identifier(table_name)
            query = f"SELECT * FROM {quoted_table}{_limit_clause(row_limit)}"
            tables[table_name] = pd.read_sql_query(query, conn)

        return tables
    finally:
        conn.close()


def load_postgres(
    host: str,
    user: str,
    password: str,
    database: str,
    query: str,
    port: int = 5432,
) -> pd.DataFrame:
    """Execute a read-only SQL query against a PostgreSQL database."""
    safe_query = validate_readonly_sql(query)
    conn = psycopg2.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=database,
    )

    try:
        conn.set_session(readonly=True)
        return pd.read_sql_query(safe_query, conn)
    finally:
        conn.close()


def list_postgres_tables(
    host: str,
    user: str,
    password: str,
    database: str,
    port: int = 5432,
) -> list[tuple[str, str]]:
    """List non-system base tables in a PostgreSQL database."""
    conn = psycopg2.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=database,
    )

    try:
        conn.set_session(readonly=True)
        query = """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_type = 'BASE TABLE'
              AND table_schema NOT IN ('pg_catalog', 'information_schema')
            ORDER BY table_schema, table_name
        """
        with conn.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()

        return [(schema, table) for schema, table in rows]
    finally:
        conn.close()


def load_postgres_database(
    host: str,
    user: str,
    password: str,
    database: str,
    port: int = 5432,
    row_limit: int = 0,
) -> dict[str, pd.DataFrame]:
    """Load all non-system base tables from a PostgreSQL database."""
    conn = psycopg2.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=database,
    )

    try:
        conn.set_session(readonly=True)
        tables: dict[str, pd.DataFrame] = {}
        for schema_name, table_name in list_postgres_tables(host, user, password, database, port):
            quoted_schema = _quote_postgres_identifier(schema_name)
            quoted_table = _quote_postgres_identifier(table_name)
            display_name = f"{schema_name}.{table_name}"
            query = f"SELECT * FROM {quoted_schema}.{quoted_table}{_limit_clause(row_limit)}"
            tables[display_name] = pd.read_sql_query(query, conn)

        return tables
    finally:
        conn.close()
