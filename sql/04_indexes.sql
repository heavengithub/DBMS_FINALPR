-- =====================================================================
-- Final physical design (workload-driven; evidence in results/ and report §6)
-- Created AFTER the bulk load. Every index names the queries it serves.
-- B+-tree is PostgreSQL's default index type ("CREATE INDEX" = B+-tree).
-- =====================================================================

-- Q5 (+ Q4, Q8): FK review.business_id is not indexed by PostgreSQL
-- automatically. Equality column first, then the ORDER BY column, so
-- "newest 10 reviews" is an index range scan with no sort (E1). A hash
-- index was rejected: it answers equality but cannot return rows in order.
CREATE INDEX IF NOT EXISTS review_business_date_idx ON review (business_id, review_date DESC);

-- FK review.user_id: makes ON DELETE CASCADE from yelp_user and the
-- trigger's per-user lookups index-driven instead of full scans.
CREATE INDEX IF NOT EXISTS review_user_idx ON review (user_id);

-- Q1, Q4, Q7: the PK (business_id, category_id) cannot answer
-- "businesses in category X" (wrong leading column) -> reversed index (E2).
CREATE INDEX IF NOT EXISTS business_category_cat_idx ON business_category (category_id, business_id);

-- Q2: B+-tree on three values extracted from the JSON attributes
-- (an index on expressions). Most selective key (WiFi) first (E3).
CREATE INDEX IF NOT EXISTS business_attr_idx ON business
    ((attributes ->> 'WiFi'), (attributes ->> 'OutdoorSeating'), (attributes ->> 'GoodForKids'));

-- Q3 (and the app's search without a cuisine): vector index for nearest-
-- neighbour search on review embeddings (E4). Query time: SET hnsw.ef_search
-- to at least the LIMIT.
CREATE INDEX IF NOT EXISTS review_embedding_hnsw ON review_embedding
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
