"""
Physical-design experiments for YelpFinder.

    python eval/run_experiments.py            # all experiments (~10-15 min)
    python eval/run_experiments.py E1 E4      # a subset

Method: every timing is the server-side "Planning Time + Execution Time"
reported by EXPLAIN (ANALYZE, BUFFERS) -- no client/network overhead.
Warm cache: 3 warm-up runs, then REPS measured runs; we report the median and
the 95th percentile. One representative plan per configuration is saved to
results/plans/. Outputs: results/*.csv and results/summary.json.
The final physical design (sql/04_indexes.sql) is re-applied at the end.
"""
from __future__ import annotations

import csv
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder import workload as W  # noqa: E402
from yelpfinder.db import ROOT, connect, run_sql_file  # noqa: E402
from yelpfinder.embedder import get_embedder  # noqa: E402

RES = ROOT / "results"
PLANS = RES / "plans"
REPS, WARM = 15, 3
SUMMARY: dict = {}

QUERY_TEXTS = [
    "romantic candlelit dinner for our anniversary", "quiet cafe to study with free wifi",
    "family friendly place with a kids menu", "vegan and vegetarian options", "spicy food that is really hot",
    "open late after the bars close", "sit outside on a sunny patio", "cheap eats with huge portions",
    "loud lively place with music", "best soup dumplings", "authentic tacos al pastor", "fresh sushi and sashimi",
    "great brunch with mimosas", "philly cheesesteak wit whiz", "good pho on a cold day",
    "butter chicken and garlic naan", "date night with wine", "slow service and rude staff",
    "food was cold and bland", "great value for the money", "lobster roll and oysters", "laptop friendly coffee shop",
    "gluten free menu", "kid friendly pizza", "korean fried chicken", "falafel and hummus",
    "pad thai and green curry", "amazing tiramisu dessert", "anniversary dinner with my partner",
    "late night munchies",
]


# ---------------------------------------------------------------- helpers
def conn_ac():
    c = connect(autocommit=True)
    # IMPORTANT: psycopg auto-prepares a statement after 5 executions; a prepared
    # statement keeps the plan chosen under the planner settings in force when it
    # was planned, which silently masks later SET enable_*/hnsw.* changes.
    c.prepare_threshold = None
    # Parallel workers off: plans then show only the classic operators
    # (Seq Scan, Index Scan, Sort, Nested Loop / Hash Join), as in class.
    c.execute("SET max_parallel_workers_per_gather = 0")
    return c


# Parameters are bound SERVER-SIDE, exactly as the application sends them.
# (Inlining them as literals can change the plan -- see E5 in the report.)
def explain(conn, sql, params, analyze=True):
    opts = "ANALYZE, BUFFERS, FORMAT JSON" if analyze else "FORMAT JSON"
    return conn.execute(f"EXPLAIN ({opts}) {sql}", params).fetchone()[0][0]


def plan_text(conn, sql, params):
    rows = conn.execute(f"EXPLAIN (ANALYZE, BUFFERS) {sql}", params).fetchall()
    return "\n".join(r[0] if len(r[0]) < 400 else r[0][:200] + " ...[vector literal truncated]" for r in rows)


def nodes(plan):
    out = [plan["Node Type"] + (f" [{plan['Index Name']}]" if "Index Name" in plan else "")]
    for p in plan.get("Plans", []):
        out += nodes(p)
    return out


def access_path(plan):
    """Short description of how the base tables were accessed."""
    keep = [n for n in nodes(plan) if any(k in n for k in ("Scan", "Sort"))]
    return " | ".join(dict.fromkeys(keep))


def measure(conn, sql, params, reps=REPS, warm=WARM):
    for _ in range(warm):
        explain(conn, sql, params)
    ts, last = [], None
    for _ in range(reps):
        j = explain(conn, sql, params)
        ts.append(j["Planning Time"] + j["Execution Time"])
        last = j
    ts.sort()
    return {"median_ms": round(statistics.median(ts), 3),
            "p95_ms": round(ts[min(len(ts) - 1, int(0.95 * len(ts)))], 3),
            "path": access_path(last["Plan"]),
            "shared_hit": last["Plan"].get("Shared Hit Blocks", 0) + last["Plan"].get("Shared Read Blocks", 0)}


def save_plan(name, conn, sql, params):
    PLANS.mkdir(parents=True, exist_ok=True)
    (PLANS / f"{name}.txt").write_text(plan_text(conn, sql, params))


def write_csv(name, rows):
    RES.mkdir(exist_ok=True)
    with (RES / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> results/{name}.csv")


def drop_secondary_indexes(conn):
    """Drop every index that is not backing a PK/UNIQUE constraint."""
    rows = conn.execute("""
        SELECT i.indexrelid::regclass::text FROM pg_index i
        JOIN pg_class t ON t.oid = i.indrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE n.nspname = 'public' AND t.relkind = 'r'
          AND NOT EXISTS (SELECT 1 FROM pg_constraint c WHERE c.conindid = i.indexrelid)""").fetchall()
    for (name,) in rows:
        conn.execute(f"DROP INDEX IF EXISTS {name}")
    conn.execute("ANALYZE")


def idx_size(conn, name):
    return conn.execute("SELECT pg_relation_size(%s::regclass)", (name,)).fetchone()[0]


def timed_ddl(conn, ddl):
    t = time.perf_counter()
    conn.execute(ddl)
    return round(time.perf_counter() - t, 2)


def env_info(conn):
    s = {k: conn.execute(f"SHOW {k}").fetchone()[0] for k in
         ("server_version", "shared_buffers", "work_mem", "maintenance_work_mem", "random_page_cost",
          "max_parallel_workers_per_gather")}
    s["pgvector"] = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
    s["cpu"] = platform.processor() or platform.machine()
    import os
    s["cpus"] = os.cpu_count()
    s["rows"] = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in
                 ("business", "business_category", "business_hours", "yelp_user", "review", "review_embedding")}
    s["sizes_mb"] = {t: round(conn.execute("SELECT pg_total_relation_size(%s)", (t,)).fetchone()[0] / 2**20, 1)
                     for t in ("business", "review", "review_embedding", "yelp_user")}
    s["embedder"] = conn.execute("SELECT name FROM embedding_model LIMIT 1").fetchone()[0]
    return s


# ---------------------------------------------------------------- E1
def e1_latest_reviews(conn):
    """Q5: newest 10 reviews of a restaurant. FK columns are NOT indexed
    automatically in PostgreSQL -> baseline is a full scan + sort."""
    print("E1  Q5 latest reviews: no index vs hash vs B-tree (business_id) vs B-tree (business_id, review_date DESC)")
    sql = W.sql("Q05")
    # parameter sample: busiest, p90, median restaurant
    def at(pct):
        return conn.execute("""SELECT business_id, n_reviews FROM business_review_stats
            WHERE n_reviews >= (SELECT percentile_disc(%s) WITHIN GROUP (ORDER BY n_reviews) FROM business_review_stats)
            ORDER BY n_reviews LIMIT 1""", (pct,)).fetchone()
    targets = {"top": at(1.0), "p90": at(0.9), "median": at(0.5)}
    configs = [
        ("baseline (PK only)", None),
        ("Hash (business_id)", "CREATE INDEX e1_idx ON review USING hash (business_id)"),
        ("B-tree (business_id)", "CREATE INDEX e1_idx ON review (business_id)"),
        ("B-tree (business_id, review_date DESC)", "CREATE INDEX e1_idx ON review (business_id, review_date DESC)"),
    ]
    rows = []
    for label, ddl in configs:
        conn.execute("DROP INDEX IF EXISTS e1_idx")
        build = timed_ddl(conn, ddl) if ddl else 0
        conn.execute("ANALYZE review")
        size = idx_size(conn, "e1_idx") if ddl else 0
        for tname, (bid, n) in targets.items():
            m = measure(conn, sql, {"business_id": bid})
            rows.append({"config": label, "restaurant": f"{tname} ({n} reviews)", **m,
                         "build_s": build, "index_mb": round(size / 2**20, 2)})
        save_plan(f"E1_{len(rows)//3}_{label.split()[0]}_{label.count(',')}", conn, sql, {"business_id": targets["top"][0]})
    conn.execute("DROP INDEX IF EXISTS e1_idx")
    write_csv("E1_latest_reviews", rows)
    SUMMARY["E1"] = rows


# ---------------------------------------------------------------- E2
def e2_structured(conn):
    """Q1: category + open-at + price + rating. Tests (a) reversing the
    business_category PK column order, (b) a composite B+-tree on business
    on the filter columns."""
    print("E2  Q1 structured search")
    sql = W.sql("Q01")
    params = {"category": "Italian", "max_price": 2, "min_stars": 4.0, "dow": 4, "t": "19:30"}
    configs = [
        ("baseline (PKs only)", []),
        ("+ business_category(category_id, business_id)",
         ["CREATE INDEX e2_bc ON business_category (category_id, business_id)"]),
        ("+ business(price_range, yelp_stars)",
         ["CREATE INDEX e2_bc ON business_category (category_id, business_id)",
          "CREATE INDEX e2_b ON business (price_range, yelp_stars)"]),
    ]
    rows = []
    for i, (label, ddls) in enumerate(configs):
        for n in ("e2_bc", "e2_b"):
            conn.execute(f"DROP INDEX IF EXISTS {n}")
        for d in ddls:
            conn.execute(d)
        conn.execute("ANALYZE")
        m = measure(conn, sql, params)
        rows.append({"config": label, **m})
        save_plan(f"E2_{i}", conn, sql, params)
    # selectivity facts for the report
    sel = conn.execute("""SELECT
          (SELECT count(*) FROM business_category bc JOIN category c USING (category_id) WHERE c.name='Italian'),
          (SELECT count(*) FROM business WHERE is_open AND price_range <= 2 AND yelp_stars >= 4),
          (SELECT count(*) FROM business)""").fetchone()
    SUMMARY["E2_selectivity"] = {"italian": sel[0], "open_cheap_4star": sel[1], "business": sel[2]}
    for n in ("e2_bc", "e2_b"):
        conn.execute(f"DROP INDEX IF EXISTS {n}")
    write_csv("E2_structured_search", rows)
    SUMMARY["E2"] = rows


# ---------------------------------------------------------------- E3
def e3_jsonb(conn):
    """Q2 filter on JSON values (attributes ->> key = value): no index vs a
    B+-tree on the three extracted values, at real scale and on a 20x copy
    of the table (does table size change the answer?)."""
    print("E3  Q2 JSON attribute filter")
    p = {"wifi": "free", "outdoor": "true", "kids": "true"}
    probe = """SELECT count(*) FROM {t} WHERE attributes ->> 'WiFi' = %(wifi)s
               AND attributes ->> 'OutdoorSeating' = %(outdoor)s AND attributes ->> 'GoodForKids' = %(kids)s"""
    ddl = """CREATE INDEX e3_idx ON {t} ((attributes ->> 'WiFi'), (attributes ->> 'OutdoorSeating'),
             (attributes ->> 'GoodForKids'))"""
    conn.execute("DROP TABLE IF EXISTS business_scaled")
    conn.execute("""CREATE TABLE business_scaled AS
                    SELECT g, b.attributes FROM business b, generate_series(1, 20) g""")
    rows = []
    for table in ("business", "business_scaled"):
        n = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        hits = conn.execute(probe.format(t=table), p).fetchone()[0]
        for label, with_index in [("no index (seq scan)", False), ("B+-tree on the 3 JSON values", True)]:
            conn.execute("DROP INDEX IF EXISTS e3_idx")
            build = timed_ddl(conn, ddl.format(t=table)) if with_index else 0
            conn.execute(f"ANALYZE {table}")
            m = measure(conn, probe.format(t=table), p)
            rows.append({"table_rows": n, "matching_rows": hits, "config": label, **m, "build_s": build,
                         "index_mb": round(idx_size(conn, "e3_idx") / 2**20, 2) if with_index else 0})
            if table == "business":
                save_plan(f"E3_{'index' if with_index else 'none'}", conn, probe.format(t=table), p)
        conn.execute("DROP INDEX IF EXISTS e3_idx")
    conn.execute("DROP TABLE business_scaled")
    write_csv("E3_json", rows)
    SUMMARY["E3"] = rows


# ---------------------------------------------------------------- E4
def knn_sql(k):
    return f"SELECT review_id FROM review_embedding ORDER BY embedding <=> %(q)s LIMIT {k}"


def knn_dist_sql(k):
    return f"SELECT embedding <=> %(q)s FROM review_embedding ORDER BY embedding <=> %(q)s LIMIT {k}"


def tie_aware_recall(got_d, kth_true, k):
    """Fraction of the k slots filled with a result at least as close as the
    true k-th neighbour (robust to exact-distance ties)."""
    return min(k, sum(1 for d in got_d if d <= kth_true + 1e-6)) / k


def e4_vector(conn, emb):
    """Q3 core: k-NN over all review vectors. Exact scan vs the HNSW vector
    index at different ef_search: build time, size, latency and recall@k
    against the exact answer."""
    print("E4  vector k-NN: exact scan vs HNSW index")
    qv = emb.encode(QUERY_TEXTS)
    n = conn.execute("SELECT count(*) FROM review_embedding").fetchone()[0]
    for ix in ("review_embedding_hnsw", "e4_hnsw"):
        conn.execute(f"DROP INDEX IF EXISTS {ix}")
    truth = {}
    for k in (10, 100):   # distance of the true k-th neighbour, per query
        truth[k] = [conn.execute(knn_dist_sql(k), {"q": q}).fetchall()[-1][0] for q in qv]

    def run_config(label, setting_sql, ks=(10, 100), build=0.0, size=0):
        out = []
        for s in setting_sql:
            conn.execute(s)
        for k in ks:
            lat, rec, returned = [], [], []
            for i, q in enumerate(qv):
                got = [d for (d,) in conn.execute(knn_dist_sql(k), {"q": q})]
                rec.append(tie_aware_recall(got, truth[k][i], k))
                returned.append(len(got))
            for q in qv[:10]:  # latency on 10 queries x REPS/3
                m = measure(conn, knn_sql(k), {"q": q}, reps=5, warm=1)
                lat.append(m["median_ms"])
            out.append({"config": label, "k": k, "recall": round(statistics.mean(rec), 4),
                        "min_rows_returned": min(returned), "median_ms": round(statistics.median(lat), 3),
                        "path": m["path"], "build_s": build, "index_mb": round(size / 2**20, 1)})
            print(f"   {label:34s} k={k:3d} recall={out[-1]['recall']:.3f} {out[-1]['median_ms']:.2f}ms")
        return out

    rows = run_config("exact (seq scan)", [])
    save_plan("E4_exact", conn, knn_sql(10), {"q": qv[0]})
    build = timed_ddl(conn, "CREATE INDEX e4_hnsw ON review_embedding USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
    size = idx_size(conn, "e4_hnsw")
    conn.execute("ANALYZE review_embedding")
    for ef in (10, 20, 40, 100, 200):
        rows += run_config(f"HNSW m=16 efc=64 ef_search={ef}", [f"SET hnsw.ef_search = {ef}"], build=build, size=size)
    conn.execute("SET hnsw.ef_search = 40")
    save_plan("E4_hnsw", conn, knn_sql(10), {"q": qv[0]})
    conn.execute("RESET hnsw.ef_search")
    conn.execute("DROP INDEX e4_hnsw")
    write_csv("E4_vector_ann", rows)
    SUMMARY["E4"] = rows
    SUMMARY["E4_n_vectors"] = n


# ---------------------------------------------------------------- E5
FILTER = """SELECT b.business_id FROM business b
    JOIN business_category bc ON bc.business_id = b.business_id
    JOIN category c ON c.category_id = bc.category_id
    WHERE c.name = %(category)s AND b.is_open
      AND b.price_range <= %(max_price)s AND b.yelp_stars >= %(min_stars)s"""
# "index first, filter afterwards": the planner walks the HNSW index in distance order
# and drops rows that fail the filter
INDEX_FIRST = f"""SELECT e.embedding <=> %(q)s AS dist
FROM review_embedding e JOIN review r ON r.review_id = e.review_id
WHERE r.business_id IN ({FILTER})
ORDER BY e.embedding <=> %(q)s LIMIT 20"""
# "filter first": the shape of Q4 -- candidates first, exact distances for them only
FILTER_FIRST = f"""WITH candidates AS MATERIALIZED (
    SELECT r.review_id FROM review r WHERE r.business_id IN ({FILTER}))
SELECT e.embedding <=> %(q)s AS dist
FROM candidates cd JOIN review_embedding e ON e.review_id = cd.review_id
ORDER BY dist LIMIT 20"""


def e5_hybrid(conn, emb):
    """Q4 core: filtered top-20 k-NN for filters of different selectivity.
    Compares using the vector index first (then filtering) with filtering
    first (then computing exact distances). Filter-first is exact, so it is
    also the ground truth for recall."""
    print("E5  hybrid filtered k-NN vs filter selectivity")
    qv = emb.encode(QUERY_TEXTS[:15])
    conn.execute("CREATE INDEX IF NOT EXISTS e5_rev_biz ON review (business_id, review_date DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS e5_bc ON business_category (category_id, business_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS e5_hnsw ON review_embedding USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
    conn.execute("ANALYZE")
    total = conn.execute("SELECT count(*) FROM review_embedding").fetchone()[0]
    filters = {
        "broad": dict(category="Restaurants", max_price=4, min_stars=1.0),
        "medium": dict(category="Italian", max_price=4, min_stars=1.0),
        "narrow": dict(category="Italian", max_price=2, min_stars=4.5),
    }
    strategies = {
        "HNSW index first, then filter (ef_search=40, default)": (INDEX_FIRST, ["SET hnsw.ef_search = 40"]),
        "HNSW index first, then filter (ef_search=200)": (INDEX_FIRST, ["SET hnsw.ef_search = 200"]),
        "filter first, exact distance (Q4)": (FILTER_FIRST, []),
    }
    rows = []
    for fname, f in filters.items():
        cand = conn.execute(f"SELECT count(*) FROM review r WHERE r.business_id IN ({FILTER})", f).fetchone()[0]
        truth = [[d for (d,) in conn.execute(FILTER_FIRST, {**f, "q": q})] for q in qv]
        for sname, (sql, sets) in strategies.items():
            conn.execute("RESET hnsw.ef_search")
            for st in sets:
                conn.execute(st)
            rec, got_n, lat = [], [], []
            for i, q in enumerate(qv):
                got = [d for (d,) in conn.execute(sql, {**f, "q": q})]
                got_n.append(len(got))
                rec.append(tie_aware_recall(got, truth[i][-1], len(truth[i])))
            for q in qv[:5]:
                m = measure(conn, sql, {**f, "q": q}, reps=5, warm=1)
                lat.append(m["median_ms"])
            rows.append({"filter": fname, "candidate_reviews": cand,
                         "selectivity_pct": round(100 * cand / total, 2), "strategy": sname,
                         "recall@20": round(statistics.mean(rec), 3), "avg_rows_returned": round(statistics.mean(got_n), 1),
                         "median_ms": round(statistics.median(lat), 2), "path": m["path"]})
            print(f"   {fname:6s} {sname:52s} recall={rows[-1]['recall@20']:.3f} rows={rows[-1]['avg_rows_returned']:5.1f} {rows[-1]['median_ms']:.1f}ms")
            save_plan(f"E5_{fname}_{list(strategies).index(sname)}", conn, sql, {**f, "q": qv[0]})
    conn.execute("RESET hnsw.ef_search")
    for ix in ("e5_rev_biz", "e5_bc", "e5_hnsw"):
        conn.execute(f"DROP INDEX IF EXISTS {ix}")
    write_csv("E5_hybrid_filtered_knn", rows)
    SUMMARY["E5"] = rows


# ---------------------------------------------------------------- E6
def e6_write_cost(conn, emb):
    """Cost of the physical design on the write path: insert N reviews +
    embeddings under three index configurations. Done inside a transaction
    that is ROLLED BACK, so the database is unchanged afterwards."""
    print("E6  write cost of indexes")
    N = 3000
    rnd = random.Random(7)
    bids = [b for (b,) in conn.execute("SELECT business_id FROM business ORDER BY business_id")]
    uids = [u for (u,) in conn.execute("SELECT user_id FROM yelp_user WHERE yelping_since < '2015-01-01' ORDER BY user_id")]
    texts = [r for (r,) in conn.execute("SELECT review_text FROM review ORDER BY review_id LIMIT %s", (N,))]
    vecs = emb.encode(texts)
    model_id = conn.execute("SELECT model_id FROM embedding_model LIMIT 1").fetchone()[0]
    payload = [("w" + f"{i:021d}", rnd.choice(uids), rnd.choice(bids), rnd.randint(1, 5), texts[i], vecs[i])
               for i in range(N)]
    btrees = ["CREATE INDEX e6_a ON review (business_id, review_date DESC)", "CREATE INDEX e6_b ON review (user_id)",
              "CREATE INDEX e6_c ON business_category (category_id, business_id)"]
    hnsw = ["CREATE INDEX e6_h ON review_embedding USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"]
    rows = []
    for label, ddls in [("PK/FK only", []), ("+ final B-trees", btrees), ("+ final B-trees + HNSW", btrees + hnsw)]:
        for ix in ("e6_a", "e6_b", "e6_c", "e6_h"):
            conn.execute(f"DROP INDEX IF EXISTS {ix}")
        for d in ddls:
            conn.execute(d)
        tx = connect()
        t = time.perf_counter()
        with tx.cursor() as cur:
            for i in range(0, N, 100):  # 100 reviews per statement batch
                chunk = payload[i:i + 100]
                cur.executemany("""INSERT INTO review (review_id, user_id, business_id, stars, review_text, review_date)
                                   VALUES (%s,%s,%s,%s,%s, '2024-06-01')""", [c[:5] for c in chunk])
                cur.executemany("INSERT INTO review_embedding (review_id, model_id, embedding) VALUES (%s,%s,%s)",
                                [(c[0], model_id, c[5]) for c in chunk])
        dt = time.perf_counter() - t
        tx.rollback()
        tx.close()
        rows.append({"config": label, "reviews_inserted": N, "seconds": round(dt, 2),
                     "reviews_per_s": round(N / dt, 1), "ms_per_review": round(1000 * dt / N, 3)})
        print(f"   {label:26s} {rows[-1]['reviews_per_s']:8.1f} reviews/s")
    for ix in ("e6_a", "e6_b", "e6_c", "e6_h"):
        conn.execute(f"DROP INDEX IF EXISTS {ix}")
    write_csv("E6_write_cost", rows)
    SUMMARY["E6"] = rows


# ---------------------------------------------------------------- final
def final_design(conn):
    print("Applying final design (sql/04_indexes.sql) and measuring the whole workload")
    run_sql_file(conn, ROOT / "sql" / "04_indexes.sql")
    conn.execute("ANALYZE")
    emb = get_embedder("lsa" if "lsa" in SUMMARY["env"]["embedder"] else "minilm")
    P = W.default_params(conn, emb)
    # production session settings (same as the app): ef_search >= largest LIMIT
    conn.execute("SET hnsw.ef_search = 200")
    rows = []
    sizes = conn.execute("""SELECT c.relname, pg_relation_size(c.oid) FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relkind = 'i' ORDER BY 2 DESC""").fetchall()
    write_csv("index_sizes", [{"index": n, "mb": round(s / 2**20, 2)} for n, s in sizes])
    for q in W.QUERIES:
        m = measure(conn, W.sql(q), P[q], reps=10)
        rows.append({"query": q, "title": W.TITLES[q], **m})
        save_plan(f"final_{q}", conn, W.sql(q), P[q])
    write_csv("final_workload", rows)
    SUMMARY["final"] = rows


def baseline_workload(conn):
    print("Baseline: whole workload with PK/UNIQUE indexes only")
    emb = get_embedder("lsa" if "lsa" in SUMMARY["env"]["embedder"] else "minilm")
    P = W.default_params(conn, emb)
    rows = []
    for q in W.QUERIES:
        m = measure(conn, W.sql(q), P[q], reps=10)
        rows.append({"query": q, "title": W.TITLES[q], **m})
        save_plan(f"baseline_{q}", conn, W.sql(q), P[q])
    write_csv("baseline_workload", rows)
    SUMMARY["baseline"] = rows


def main():
    want = set(a.upper() for a in sys.argv[1:]) or {"BASE", "E1", "E2", "E3", "E4", "E5", "E6", "FINAL"}
    conn = conn_ac()
    SUMMARY["env"] = env_info(conn)
    emb = get_embedder("lsa" if "lsa" in SUMMARY["env"]["embedder"] else "minilm")
    print(json.dumps(SUMMARY["env"], indent=1))
    drop_secondary_indexes(conn)
    t0 = time.time()
    if "BASE" in want:
        baseline_workload(conn)
    if "E1" in want:
        e1_latest_reviews(conn)
    if "E2" in want:
        e2_structured(conn)
    if "E3" in want:
        e3_jsonb(conn)
    if "E4" in want:
        e4_vector(conn, emb)
    if "E5" in want:
        e5_hybrid(conn, emb)
    if "E6" in want:
        e6_write_cost(conn, emb)
    final_design(conn)
    SUMMARY["runtime_s"] = round(time.time() - t0)
    prev = json.loads((RES / "summary.json").read_text()) if (RES / "summary.json").exists() else {}
    prev.update(SUMMARY)
    (RES / "summary.json").write_text(json.dumps(prev, indent=1, default=str))
    print(f"all done in {SUMMARY['runtime_s']}s")


if __name__ == "__main__":
    main()
