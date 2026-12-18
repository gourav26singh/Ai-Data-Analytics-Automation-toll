import sqlite3

import pandas as pd
import psycopg2
import pymysql


def load_csv(file):
    file.seek(0)
    return pd.read_csv(file)


def load_excel(file):
    file.seek(0)
    return pd.read_excel(file)


def load_uploaded_file(file):
    name = file.name.lower()

    if name.endswith(".csv"):
        return load_csv(file)

    if name.endswith((".xlsx", ".xls")):
        return load_excel(file)

    raise ValueError(f"Unsupported file type: {file.name}")


def load_uploaded_files(files):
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


def load_sqlite(db_path, query):
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def _limit_clause(row_limit):
    row_limit = int(row_limit or 0)
    return f" LIMIT {row_limit}" if row_limit > 0 else ""


def _quote_sqlite_identifier(name):
    return '"' + str(name).replace('"', '""') + '"'


def _quote_mysql_identifier(name):
    return "`" + str(name).replace("`", "``") + "`"


def _quote_postgres_identifier(name):
    return '"' + str(name).replace('"', '""') + '"'


def list_sqlite_tables(db_path):
    query = """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name
    """

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query).fetchall()

    return [row[0] for row in rows]


def load_sqlite_database(db_path, row_limit=0):
    tables = {}

    with sqlite3.connect(db_path) as conn:
        for table_name in list_sqlite_tables(db_path):
            quoted_table = _quote_sqlite_identifier(table_name)
            query = f"SELECT * FROM {quoted_table}{_limit_clause(row_limit)}"
            tables[table_name] = pd.read_sql_query(query, conn)

    return tables


def load_mysql(host, user, password, database, query, port=3306):
    conn = pymysql.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=database,
        charset="utf8mb4",
    )

    try:
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def list_mysql_tables(host, user, password, database, port=3306):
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


def load_mysql_database(host, user, password, database, port=3306, row_limit=0):
    conn = pymysql.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=database,
        charset="utf8mb4",
    )

    try:
        tables = {}
        for table_name in list_mysql_tables(host, user, password, database, port):
            quoted_table = _quote_mysql_identifier(table_name)
            query = f"SELECT * FROM {quoted_table}{_limit_clause(row_limit)}"
            tables[table_name] = pd.read_sql_query(query, conn)

        return tables
    finally:
        conn.close()


def load_postgres(host, user, password, database, query, port=5432):
    conn = psycopg2.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=database,
    )

    try:
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def list_postgres_tables(host, user, password, database, port=5432):
    conn = psycopg2.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=database,
    )

    try:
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


def load_postgres_database(host, user, password, database, port=5432, row_limit=0):
    conn = psycopg2.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=database,
    )

    try:
        tables = {}
        for schema_name, table_name in list_postgres_tables(host, user, password, database, port):
            quoted_schema = _quote_postgres_identifier(schema_name)
            quoted_table = _quote_postgres_identifier(table_name)
            display_name = f"{schema_name}.{table_name}"
            query = f"SELECT * FROM {quoted_schema}.{quoted_table}{_limit_clause(row_limit)}"
            tables[display_name] = pd.read_sql_query(query, conn)

        return tables
    finally:
        conn.close()
