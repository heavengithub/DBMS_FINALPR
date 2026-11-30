"""
System tests: constraints, triggers, transactions (commit/rollback),
concurrency, the open-at logic, the workload and least-privilege access.
Run against a loaded database:   pytest -q
Every test leaves the database unchanged (outer transaction rolled back, or
explicit cleanup for the multi-connection concurrency test).
"""
import sys
import threading
from pathlib import Path

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder import workload as W  # noqa: E402
from yelpfinder.db import connect  # noqa: E402
from yelpfinder.embedder import get_embedder  # noqa: E402
from yelpfinder.write_ops import edit_review_text, new_id, post_review  # noqa: E402


@pytest.fixture(scope="session")
def emb():
    with connect() as c:
        name = c.execute("SELECT name FROM embedding_model LIMIT 1").fetchone()[0]
    return get_embedder("lsa" if name.startswith("lsa") else "minilm")


@pytest.fixture
def conn():
    c = connect()          # non-autocommit: everything below is one transaction ...
    yield c
    c.rollback()           # ... that is always rolled back
    c.close()


def any_ids(conn):
    b = conn.execute("SELECT business_id FROM business_review_stats ORDER BY n_reviews DESC LIMIT 1").fetchone()[0]
    u = conn.execute("SELECT user_id FROM yelp_user WHERE yelping_since < '2010-01-01' LIMIT 1").fetchone()[0]
    return b, u


def stats(conn, b):
    return conn.execute("SELECT n_reviews, sum_stars FROM business_review_stats WHERE business_id=%s", (b,)).fetchone()


# ------------------------------------------------------------ constraints
@pytest.mark.parametrize("stars", [0, 6])
def test_check_constraint_stars(conn, stars):
    b, u = any_ids(conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("INSERT INTO review (review_id,user_id,business_id,stars,review_text,review_date) "
                     "VALUES (%s,%s,%s,%s,'ok','2020-01-01')", (new_id(), u, b, stars))


def test_foreign_key(conn):
    _, u = any_ids(conn)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute("INSERT INTO review (review_id,user_id,business_id,stars,review_text,review_date) "
                     "VALUES (%s,%s,'xxxxxxxxxxxxxxxxxxxxxx',3,'ok','2020-01-01')", (new_id(), u))


# ------------------------------------------------------------ triggers
@pytest.mark.parametrize("text,date", [("   ", "2020-01-01"), ("fine", "2099-01-01"), ("fine", "1990-01-01")])
def test_validate_trigger(conn, text, date):
    b, u = any_ids(conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("INSERT INTO review (review_id,user_id,business_id,stars,review_text,review_date) "
                     "VALUES (%s,%s,%s,3,%s,%s)", (new_id(), u, b, text, date))


def test_stats_trigger_insert_update_delete(conn):
    b, u = any_ids(conn)
    n0, s0 = stats(conn, b)
    rid = new_id()
    conn.execute("INSERT INTO review (review_id,user_id,business_id,stars,review_text,review_date) "
                 "VALUES (%s,%s,%s,2,'meh','2020-01-01')", (rid, u, b))
    assert stats(conn, b) == (n0 + 1, s0 + 2)
    conn.execute("UPDATE review SET stars = 5 WHERE review_id = %s", (rid,))
    assert stats(conn, b) == (n0 + 1, s0 + 5)
    conn.execute("DELETE FROM review WHERE review_id = %s", (rid,))
    assert stats(conn, b) == (n0, s0)


def test_embedding_invalidation_and_reembed(conn, emb):
    b, u = any_ids(conn)
    rid = post_review(conn, emb, u, b, 4, "great tacos")
    has = "SELECT count(*) FROM review_embedding WHERE review_id=%s"
    assert conn.execute(has, (rid,)).fetchone()[0] == 1
    conn.execute("UPDATE review SET review_text='now about sushi' WHERE review_id=%s", (rid,))
    assert conn.execute(has, (rid,)).fetchone()[0] == 0            # stale vector removed by trigger
    edit_review_text(conn, emb, rid, "back to tacos")
    assert conn.execute(has, (rid,)).fetchone()[0] == 1


# ------------------------------------------------------------ transactions
def test_post_review_commits_review_vector_and_stats(conn, emb):
    b, u = any_ids(conn)
    n0, s0 = stats(conn, b)
    rid = post_review(conn, emb, u, b, 5, "cozy date night spot")
    assert conn.execute("SELECT count(*) FROM review JOIN review_embedding USING (review_id) WHERE review_id=%s",
                        (rid,)).fetchone()[0] == 1
    assert stats(conn, b) == (n0 + 1, s0 + 5)


@pytest.mark.parametrize("stars,text", [(9, "valid text"), (3, "   ")])
def test_post_review_rolls_back_atomically(conn, emb, stars, text):
    b, u = any_ids(conn)
    before = (stats(conn, b), conn.execute("SELECT count(*) FROM review_embedding").fetchone()[0])
    with pytest.raises(psycopg.errors.CheckViolation):
        post_review(conn, emb, u, b, stars, text)
    after = (stats(conn, b), conn.execute("SELECT count(*) FROM review_embedding").fetchone()[0])
    assert before == after


def test_concurrent_posts_keep_stats_consistent(emb):
    """8 writers x 15 committed reviews on the SAME restaurant: the relative
    UPDATE in the trigger serialises on the stats row -> no lost updates."""
    with connect() as c:
        b, u = any_ids(c)
        n0, s0 = stats(c, b)
    ids, lock = [], threading.Lock()

    def worker():
        with connect() as c:
            for _ in range(15):
                rid = post_review(c, None, u, b, 4, "concurrency test review")
                c.commit()
                with lock:
                    ids.append(rid)
    ts = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    try:
        with connect() as c:
            assert stats(c, b) == (n0 + 120, s0 + 480)
            real = c.execute("SELECT count(*), sum(stars) FROM review WHERE business_id=%s", (b,)).fetchone()
            assert stats(c, b) == tuple(real)
    finally:
        with connect() as c:
            c.execute("DELETE FROM review WHERE review_id = ANY(%s)", (ids,))
            c.commit()
            assert stats(c, b) == (n0, s0)


# ------------------------------------------------------------ query logic
def test_open_at_handles_midnight_and_24h(conn):
    b = conn.execute("""SELECT b.business_id FROM business b JOIN business_category USING (business_id)
                        JOIN category c USING (category_id) WHERE c.name='Italian' LIMIT 1""").fetchone()[0]
    conn.execute("UPDATE business SET is_open=true, price_range=1, yelp_stars=5 WHERE business_id=%s", (b,))
    conn.execute("DELETE FROM business_hours WHERE business_id=%s", (b,))
    conn.execute("INSERT INTO business_hours VALUES (%s, 3, '18:00', '02:00')", (b,))   # Thu 18:00 -> Fri 02:00
    conn.execute("INSERT INTO business_hours VALUES (%s, 5, '00:00', '00:00')", (b,))   # Sat open 24h

    def found(dow, t):
        p = dict(category="Italian", max_price=4, min_stars=1.0, dow=dow, t=t)
        q = W.sql("Q01").replace("LIMIT 20", "LIMIT 100000")
        return b in {r[0] for r in conn.execute(q, p)}
    assert found(3, "23:00") and found(4, "01:30")          # same night, after midnight
    assert not found(4, "03:00") and not found(3, "17:00")
    assert found(5, "04:00")                                # 24h


def test_workload_runs(conn, emb):
    P = W.default_params(conn, emb)
    for q in W.QUERIES:
        cols, rows = W.run(conn, q, P[q])
        assert cols
        if q not in ("Q08",):
            assert rows, f"{q} returned no rows"


def test_consistency_monitor_clean(conn):
    res = dict(W.run(conn, "Q10", {})[1])
    assert res["stats_mismatch"] == 0
    assert res["reviews_missing_embedding"] == 0


def test_reader_role_is_least_privilege(conn):
    conn.execute("SET ROLE yelpfinder_reader")
    assert conn.execute("SELECT count(*) FROM v_public_review").fetchone()[0] > 0
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("SELECT * FROM yelp_user LIMIT 1")
