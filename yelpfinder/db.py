"""Connection helpers. Configure with DATABASE_URL (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "postgresql://yelp:yelp@localhost:5432/yelpfinder"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


def connect(autocommit: bool = False, vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(database_url(), autocommit=autocommit)
    if vector:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            pass  # extension not created yet (first run of init)
    return conn


def run_sql_file(conn: psycopg.Connection, path: str | Path) -> None:
    sql = Path(path).read_text()
    with conn.cursor() as cur:
        cur.execute(sql)
