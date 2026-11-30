"""The query workload: loads sql/queries/*.sql and supplies demo parameters."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .db import ROOT

QDIR = ROOT / "sql" / "queries"
QUERIES = {p.stem.split("_", 1)[0].upper(): p for p in sorted(QDIR.glob("q*.sql"))}
TITLES = {
    "Q01": "Structured search (category + open now + price + rating)",
    "Q02": "Filter on JSON attributes",
    "Q03": "Semantic search over reviews",
    "Q04": "Hybrid search (filter first, then exact distance)",
    "Q05": "Restaurant page: latest reviews",
    "Q06": "Category analytics (GROUP BY / HAVING)",
    "Q07": "Hidden gems (CTEs + correlated subquery)",
    "Q08": "Declining restaurants (CASE + HAVING)",
    "Q09": "Similar restaurants (vector centroids)",
    "Q10": "Data-quality / consistency checks",
}


@lru_cache(maxsize=None)
def sql(qid: str) -> str:
    return QUERIES[qid].read_text()


def default_params(conn, embedder=None, query_text="romantic candlelit dinner for our anniversary") -> dict:
    """Representative parameter values used by the demo, tests and benchmarks."""
    busiest = conn.execute(
        "SELECT business_id FROM business_review_stats ORDER BY n_reviews DESC LIMIT 1").fetchone()[0]
    p = {
        "Q01": dict(category="Italian", max_price=2, min_stars=4.0, dow=4, t="19:30"),
        "Q02": dict(wifi="free", outdoor="true", kids="true", max_price=2),
        "Q05": dict(business_id=busiest),
        "Q06": dict(min_biz=50),
        "Q07": dict(min_avg=4.2, min_reviews=5),
        "Q08": dict(months=12, drop=1.0),
        "Q09": dict(business_id=busiest),
        "Q10": dict(),
    }
    if embedder is not None:
        q = embedder.encode([query_text])[0]
        p["Q03"] = dict(qvec=q, k_reviews=200)
        p["Q04"] = dict(qvec=q, k_reviews=100, category="Italian", max_price=4, min_stars=3.5)
    return p


def run(conn, qid: str, params: dict):
    cur = conn.execute(sql(qid), params)
    cols = [d.name for d in cur.description]
    return cols, cur.fetchall()
