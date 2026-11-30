"""Apply the final, workload-driven physical design (sql/04_indexes.sql)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder.db import ROOT, connect, run_sql_file  # noqa: E402

t = time.time()
with connect(autocommit=True) as conn:
    run_sql_file(conn, ROOT / "sql" / "04_indexes.sql")
    conn.execute("ANALYZE")
print(f"indexes built in {time.time() - t:.1f}s")
