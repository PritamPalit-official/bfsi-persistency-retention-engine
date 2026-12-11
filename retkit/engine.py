"""DuckDB storage and analytical SQL view execution."""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import duckdb
import pandas as pd

SQL_PATH = Path(__file__).resolve().parent.parent / "sql" / "views.sql"


def build_duckdb_warehouse(
    tables: Dict[str, pd.DataFrame],
    db_path: str = ":memory:",
    sql_path: Path = SQL_PATH,
) -> duckdb.DuckDBPyConnection:
    """Register Star Schema tables in DuckDB and materialize SQL cohort & early-warning views."""
    con = duckdb.connect(db_path)
    for name, df in tables.items():
        con.register(f"df_{name}", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df_{name}")
        con.unregister(f"df_{name}")

    sql_text = Path(sql_path).read_text(encoding="utf-8")
    con.execute(sql_text)
    return con


def fetch_view(con: duckdb.DuckDBPyConnection, view_name: str) -> pd.DataFrame:
    """Return a materialized view or table as a Pandas DataFrame."""
    return con.execute(f"SELECT * FROM {view_name}").df()
