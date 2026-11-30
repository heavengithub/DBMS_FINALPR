"""
YelpFinder demo UI.   Run:  streamlit run app/streamlit_app.py

Tabs: Search (hybrid) | Restaurant | Analytics | Post a review (transactions)
      | Workload & plans | Data quality & lineage
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st
from psycopg import sql as S

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yelpfinder import workload as W  # noqa: E402
from yelpfinder.db import connect  # noqa: E402
from yelpfinder.embedder import get_embedder  # noqa: E402
from yelpfinder.write_ops import edit_review_text, post_review  # noqa: E402

st.set_page_config(page_title="YelpFinder", page_icon="🍽️", layout="wide")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ATTR_FILTERS = {  # UI label -> (JSON key, required value as text)
    "Good for kids": ("GoodForKids", "true"),
    "Outdoor seating": ("OutdoorSeating", "true"),
    "Free WiFi": ("WiFi", "free"),
    "Takes reservations": ("RestaurantsReservations", "true"),
    "Delivery": ("RestaurantsDelivery", "true"),
    "Full bar": ("Alcohol", "full_bar"),
}


@st.cache_resource
def get_conn():
    c = connect(autocommit=True)
    c.execute("SET hnsw.ef_search = 200")   # must be >= the largest LIMIT used on the HNSW index (E4)
    return c


@st.cache_resource
def get_emb():
    name = get_conn().execute("SELECT name FROM embedding_model ORDER BY created_at DESC LIMIT 1").fetchone()
    if not name:
        return None
    return get_embedder("lsa" if name[0].startswith("lsa") else "minilm")


def df(sql_text, params=None):
    cur = get_conn().execute(sql_text, params or {})
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


@st.cache_data(ttl=600)
def categories():
    return [r[0] for r in get_conn().execute(
        """SELECT c.name FROM category c JOIN business_category USING (category_id)
           WHERE c.name <> 'Restaurants' GROUP BY c.name HAVING count(*) >= 20 ORDER BY c.name""")]


def explain_text(q, params):
    cur = psycopg.ClientCursor(get_conn())
    cur.execute(S.SQL("EXPLAIN (ANALYZE, BUFFERS) ") + (q if isinstance(q, S.Composable) else S.SQL(q)), params)
    return "\n".join(r[0] for r in cur.fetchall())


# ---------------------------------------------------------------- search
def build_search(text, cat, max_price, min_stars, open_at, attrs, k):
    """Compose Q1/Q2/Q4 predicates safely (psycopg.sql, all values bound)."""
    where = [S.SQL("b.is_open"), S.SQL("coalesce(b.price_range, 1) <= %(max_price)s"),
             S.SQL("b.yelp_stars >= %(min_stars)s")]
    p = {"max_price": max_price, "min_stars": min_stars}
    if cat != "(any)":
        where.append(S.SQL("""EXISTS (SELECT 1 FROM business_category bc JOIN category c USING (category_id)
                              WHERE bc.business_id = b.business_id AND c.name = %(category)s)"""))
        p["category"] = cat
    for i, a in enumerate(attrs):   # one equality per attribute: attributes ->> key = value
        key, val = ATTR_FILTERS[a]
        where.append(S.SQL("b.attributes ->> {k} = {v}").format(k=S.Literal(key), v=S.Placeholder(f"attr{i}")))
        p[f"attr{i}"] = val
    if open_at:
        dow, t = open_at
        where.append(S.SQL("""EXISTS (SELECT 1 FROM business_hours h WHERE h.business_id = b.business_id AND (
              (h.dow = %(dow)s AND h.open_time < h.close_time AND %(t)s::time >= h.open_time AND %(t)s::time < h.close_time)
           OR (h.dow = %(dow)s AND h.open_time >= h.close_time AND %(t)s::time >= h.open_time)
           OR (h.dow = (%(dow)s + 6) %% 7 AND h.open_time >= h.close_time AND %(t)s::time < h.close_time)))"""))
        p.update(dow=dow, t=t)
    filt = S.SQL(" AND ").join(where)
    if not text.strip():
        q = S.SQL("""SELECT b.business_id, b.name, b.yelp_stars, b.price_range, s.n_reviews, s.avg_stars,
                            NULL::text AS best_snippet
                     FROM business b LEFT JOIN business_review_stats s USING (business_id)
                     WHERE {f} ORDER BY b.yelp_stars DESC, b.yelp_review_count DESC LIMIT 25""").format(f=filt)
        return q, p
    p["qvec"] = get_emb().encode([text])[0]
    p["k"] = k
    if cat != "(any)":
        # A cuisine is chosen: the filter is selective, so FILTER FIRST and compute
        # exact distances for the candidate reviews only (same plan as Q4; E5).
        hits = S.SQL("""
        WITH candidates AS MATERIALIZED (
            SELECT r.review_id, r.business_id, r.review_text FROM review r
            WHERE r.business_id IN (SELECT b.business_id FROM business b WHERE {f})),
        hits AS (
            SELECT cd.business_id, e.embedding <=> %(qvec)s AS dist, cd.review_text
            FROM candidates cd JOIN review_embedding e ON e.review_id = cd.review_id
            ORDER BY dist LIMIT %(k)s)""").format(f=filt)
    else:
        # No cuisine: the filter keeps most reviews, so let the HNSW index find the
        # nearest reviews quickly (same plan as Q3; E4/E5).
        hits = S.SQL("""
        WITH hits AS (
            SELECT r.business_id, e.embedding <=> %(qvec)s AS dist, r.review_text
            FROM review_embedding e JOIN review r USING (review_id)
            WHERE r.business_id IN (SELECT b.business_id FROM business b WHERE {f})
            ORDER BY e.embedding <=> %(qvec)s LIMIT %(k)s)""").format(f=filt)
    q = hits + S.SQL("""
        SELECT b.business_id, b.name, b.yelp_stars, b.price_range, count(*) AS matching_reviews,
               round(sum(1 - h.dist)::numeric, 3) AS score,
               (SELECT left(h2.review_text, 200) FROM hits h2
                 WHERE h2.business_id = b.business_id ORDER BY h2.dist LIMIT 1) AS best_snippet
        FROM hits h JOIN business b USING (business_id)
        GROUP BY b.business_id, b.name, b.yelp_stars, b.price_range
        ORDER BY score DESC LIMIT 15""")
    return q, p


def tab_search():
    st.subheader("Hybrid search: structured filters + JSON attributes + semantic ranking")
    text = st.text_input("Describe what you want (leave empty for a purely structured search)",
                         "romantic candlelit dinner for our anniversary")
    c1, c2, c3, c4 = st.columns(4)
    cat = c1.selectbox("Cuisine / category", ["(any)"] + categories())
    max_price = c2.select_slider("Max price", options=[1, 2, 3, 4], value=4, format_func=lambda v: "$" * v)
    min_stars = c3.slider("Min Yelp stars", 1.0, 5.0, 3.5, 0.5)
    k = c4.slider("Reviews retrieved (k)", 20, 200, 100, 20)
    c5, c6, c7 = st.columns([1, 1, 3])
    use_open = c5.checkbox("Open at …", value=False)
    now = datetime.now()
    day = c5.selectbox("Day", DAYS, index=now.weekday(), disabled=not use_open)
    t = c6.time_input("Time", value=now.time().replace(second=0, microsecond=0), disabled=not use_open)
    attrs = c7.multiselect("Must have (JSON attributes)", list(ATTR_FILTERS))
    q, p = build_search(text, cat, max_price, min_stars, (DAYS.index(day), t.strftime("%H:%M")) if use_open else None,
                        attrs, k)
    t0 = datetime.now()
    res = df(q, p)
    ms = (datetime.now() - t0).total_seconds() * 1000
    mode = ("relational only" if not text.strip() else
            "filter first, exact distances (cuisine chosen)" if cat != "(any)" else "HNSW vector index")
    st.caption(f"{len(res)} restaurants · {ms:.0f} ms round-trip · plan: {mode}")
    if res.empty:
        st.info("No restaurant matches all filters. Relax a filter.")
    else:
        res["price_range"] = res["price_range"].map(lambda v: "$" * int(v) if pd.notna(v) else "?")
        st.dataframe(res.drop(columns=["business_id"]), width="stretch", hide_index=True)
        pick = st.selectbox("Open restaurant page", res["business_id"],
                            format_func=lambda b: res.set_index("business_id").loc[b, "name"])
        if st.button("Go to restaurant tab"):
            st.session_state["business_id"] = pick
            st.success("Selected — open the 'Restaurant' tab.")
    with st.expander("SQL and EXPLAIN ANALYZE for this search"):
        st.code(q.as_string(get_conn()), language="sql")
        if st.button("Run EXPLAIN ANALYZE"):
            st.code(explain_text(q, p))


# ---------------------------------------------------------------- restaurant
def tab_restaurant():
    name = st.text_input("Find a restaurant by name", "")
    opts = df("""SELECT business_id, name || ' — ' || coalesce(address,'') AS label FROM business
                 WHERE name ILIKE %(n)s ORDER BY yelp_review_count DESC LIMIT 50""", {"n": f"%{name}%"})
    default = st.session_state.get("business_id")
    ids = list(opts["business_id"])
    if default and default not in ids:
        ids.insert(0, default)
    if not ids:
        st.info("No match.")
        return
    labels = dict(zip(opts["business_id"], opts["label"]))
    bid = st.selectbox("Restaurant", ids, format_func=lambda b: labels.get(b, b))
    card = df("SELECT * FROM v_restaurant WHERE business_id = %(b)s", {"b": bid}).iloc[0]
    st.subheader(card["name"])
    m = st.columns(5)
    m[0].metric("Yelp stars", f"{card['yelp_stars']}")
    m[1].metric("Local avg (trigger-maintained)", f"{card['local_avg_stars'] or '-'}")
    m[2].metric("Reviews in DB", int(card["local_review_count"] or 0))
    m[3].metric("Price", "$" * int(card["price_range"]) if pd.notna(card["price_range"]) else "?")
    m[4].metric("Status", "Open" if card["is_open"] else "Closed")
    st.caption(f"{card['address']}, {card['city']} {card['state']} · {card['categories']}")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Hours**")
        h = df("SELECT dow, open_time, close_time FROM business_hours WHERE business_id=%(b)s ORDER BY dow", {"b": bid})
        h["day"] = h["dow"].map(lambda d: DAYS[d])
        st.dataframe(h[["day", "open_time", "close_time"]], hide_index=True)
        st.markdown("**Attributes (JSON)**")
        st.json(card["attributes"], expanded=False)
    with c2:
        st.markdown("**Latest reviews (Q5)**")
        st.dataframe(df(W.sql("Q05"), {"business_id": bid}), hide_index=True, width="stretch")
        trend = df("""SELECT date_trunc('quarter', review_date)::date AS quarter, round(avg(stars),2) AS avg_stars
                      FROM review WHERE business_id=%(b)s GROUP BY 1 ORDER BY 1""", {"b": bid})
        if len(trend) > 1:
            st.markdown("**Average stars per quarter**")
            st.line_chart(trend.set_index("quarter").astype(float))
    st.markdown("**Similar restaurants (Q9 — review-embedding centroids)**")
    st.dataframe(df(W.sql("Q09"), {"business_id": bid}).drop(columns=["business_id"]), hide_index=True)


# ---------------------------------------------------------------- analytics
def tab_analytics():
    st.subheader("Category analytics (Q6)")
    q6 = df(W.sql("Q06"), {"min_biz": 50})
    st.bar_chart(q6.set_index("category")["avg_yelp_stars"].astype(float))
    st.dataframe(q6, hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Hidden gems (Q7)")
        st.dataframe(df(W.sql("Q07"), {"min_avg": 4.2, "min_reviews": 5}), hide_index=True)
    with c2:
        st.subheader("Declining restaurants (Q8)")
        st.dataframe(df(W.sql("Q08"), {"months": 12, "drop": 1.0}).drop(columns=["business_id"]), hide_index=True)


# ---------------------------------------------------------------- writes
def tab_write():
    st.subheader("Post a review — one ACID transaction")
    st.markdown("Inserts the review **and** its embedding together. Triggers fire inside the transaction: "
                "`review_validate` (BEFORE) and `review_stats` (AFTER). Any failure rolls back everything.")
    biz = df("SELECT business_id, name FROM business ORDER BY yelp_review_count DESC LIMIT 200")
    usr = df("SELECT user_id, coalesce(name,'?') || ' (' || user_id || ')' AS label FROM yelp_user ORDER BY fans DESC LIMIT 200")
    bid = st.selectbox("Restaurant", biz["business_id"], format_func=lambda b: biz.set_index("business_id").loc[b, "name"])
    uid = st.selectbox("As user", usr["user_id"], format_func=lambda u: usr.set_index("user_id").loc[u, "label"])
    stars = st.number_input("Stars (try 6 to see the CHECK constraint + rollback)", -1, 7, 5)
    text = st.text_area("Review text (try only spaces to see the trigger reject it)",
                        "Lovely quiet patio, perfect for a date night. The pasta was excellent.")
    stats_q = "SELECT n_reviews, sum_stars, avg_stars FROM business_review_stats WHERE business_id=%(b)s"
    before = df(stats_q, {"b": bid})
    if st.button("Submit review"):
        try:
            rid = post_review(get_conn(), get_emb(), uid, bid, int(stars), text)
            st.success(f"COMMIT — review {rid} stored with its embedding.")
            st.session_state["last_review"] = rid
        except psycopg.Error as e:
            st.error(f"ROLLBACK — {type(e).__name__}: {str(e).splitlines()[0]}")
        after = df(stats_q, {"b": bid})
        st.write("Aggregate before → after:")
        st.dataframe(pd.concat([before.assign(when="before"), after.assign(when="after")]), hide_index=True)
    if st.session_state.get("last_review"):
        st.markdown("---")
        st.markdown("**Edit your last review** — trigger `review_text_changed` invalidates the old vector; "
                    "it is re-embedded in the same transaction.")
        new = st.text_input("New text", "Changed my mind: loud, crowded and the food was cold.")
        if st.button("Update text"):
            edit_review_text(get_conn(), get_emb(), st.session_state["last_review"], new)
            st.success("COMMIT — text updated and embedding refreshed.")


# ---------------------------------------------------------------- workload
def tab_workload():
    st.subheader("The query workload (sql/queries/*.sql)")
    qid = st.selectbox("Query", list(W.QUERIES), format_func=lambda q: f"{q} — {W.TITLES[q]}")
    text = W.sql(qid)
    nl = "\n".join(l[3:] for l in text.splitlines() if l.startswith("--"))
    st.info(nl)
    st.code(text, language="sql")
    P = W.default_params(get_conn(), get_emb())
    shown = {k: (v if k != "qvec" else "<384-d query vector>") for k, v in P[qid].items()}
    st.caption(f"Parameters: {shown}")
    if st.button("Run"):
        cols, rows = W.run(get_conn(), qid, P[qid])
        st.dataframe(pd.DataFrame(rows, columns=cols), hide_index=True, width="stretch")
    if st.button("EXPLAIN (ANALYZE, BUFFERS)"):
        st.code(explain_text(text, P[qid]))


# ---------------------------------------------------------------- data quality
def tab_quality():
    st.subheader("Lineage: ingest runs")
    st.dataframe(df("""SELECT run_id, source_name, status, started_at, finished_at - started_at AS duration,
                              params->>'city' AS city, row_counts FROM ingest_run ORDER BY run_id DESC"""),
                 hide_index=True, width="stretch")
    st.subheader("Data-quality issues by rule")
    st.dataframe(df("SELECT * FROM v_data_quality_summary ORDER BY n_issues DESC"), hide_index=True)
    st.subheader("Consistency monitor (Q10) — 0 violations = healthy")
    st.dataframe(df(W.sql("Q10")), hide_index=True)
    with st.expander("Sample rejected records"):
        st.dataframe(df("""SELECT entity, entity_key, rule, action, detail FROM data_quality_issue
                           ORDER BY random() LIMIT 25"""), hide_index=True)


def main():
    st.title("🍽️ YelpFinder")
    try:
        n = get_conn().execute("SELECT count(*) FROM business").fetchone()[0]
    except psycopg.Error as e:
        st.error(f"Database not ready: {e}. Follow the README setup steps.")
        return
    st.caption(f"Hybrid restaurant search on PostgreSQL + pgvector · {n:,} restaurants · "
               f"embedder: {get_emb().name if get_emb() else 'none'}")
    tabs = st.tabs(["🔎 Search", "🍽️ Restaurant", "📊 Analytics", "✍️ Post a review",
                    "🧪 Workload & plans", "🛡️ Data quality & lineage"])
    for t, fn in zip(tabs, [tab_search, tab_restaurant, tab_analytics, tab_write, tab_workload, tab_quality]):
        with t:
            fn()


main()
