"""Create (or with --reset, drop and recreate) the YelpFinder schema.

    python etl/init_db.py [--reset]
Runs sql/00_extensions.sql .. sql/03_views.sql. Indexes (sql/04_indexes.sql)
are created AFTER the bulk load by `python etl/create_indexes.py`, because
building indexes once on loaded data is much faster than maintaining them
row-by-row during COPY.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder.db import ROOT, connect, run_sql_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reset", action="store_true", help="DROP all YelpFinder objects first")
args = ap.parse_args()
with connect(autocommit=True, vector=False) as conn:
    if args.reset:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    for f in ["00_extensions.sql", "01_schema.sql", "02_triggers.sql", "03_views.sql"]:
        run_sql_file(conn, ROOT / "sql" / f)
        print("ran", f)
