-- =====================================================================
-- Views
-- =====================================================================

-- V1. One row per restaurant with everything a result card needs.
CREATE OR REPLACE VIEW v_restaurant AS
SELECT b.business_id, b.name, b.address, b.city, b.state, b.postal_code,
       b.latitude, b.longitude, b.yelp_stars, b.yelp_review_count,
       b.is_open, b.price_range, b.attributes,
       s.n_reviews      AS local_review_count,
       s.avg_stars      AS local_avg_stars,
       s.last_review_at,
       (SELECT string_agg(c.name, ', ' ORDER BY c.name)
          FROM business_category bc JOIN category c USING (category_id)
         WHERE bc.business_id = b.business_id)  AS categories
FROM business b
LEFT JOIN business_review_stats s USING (business_id);

-- V2. Work queue for the embedding job (new reviews + invalidated ones).
CREATE OR REPLACE VIEW reviews_missing_embedding AS
SELECT r.review_id, r.review_text
FROM review r
WHERE NOT EXISTS (SELECT 1 FROM review_embedding e WHERE e.review_id = r.review_id);

-- V3. Data-quality summary per ingest run (lineage dashboard).
CREATE OR REPLACE VIEW v_data_quality_summary AS
SELECT i.run_id, i.source_name, i.started_at, i.status,
       q.entity, q.rule, q.action, count(*) AS n_issues
FROM ingest_run i
JOIN data_quality_issue q USING (run_id)
GROUP BY i.run_id, i.source_name, i.started_at, i.status, q.entity, q.rule, q.action;

-- V4. Public, PII-free review view: what the app / an AI agent is allowed to read.
CREATE OR REPLACE VIEW v_public_review AS
SELECT r.review_id, r.business_id, r.stars, r.useful, r.review_text, r.review_date
FROM review r;

-- Least-privilege role for the web app / an LLM agent: read the views only.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'yelpfinder_reader') THEN
        CREATE ROLE yelpfinder_reader NOLOGIN;
    END IF;
END $$;
GRANT USAGE ON SCHEMA public TO yelpfinder_reader;
GRANT SELECT ON v_restaurant, v_public_review, v_data_quality_summary TO yelpfinder_reader;

-- MV1. Restaurant "profile vector" = mean of its review embeddings.
-- Used by Q9 (similar restaurants). Refreshed by etl/embed_reviews.py.
CREATE MATERIALIZED VIEW IF NOT EXISTS mv_business_embedding AS
SELECT r.business_id, avg(e.embedding)::vector(384) AS centroid, count(*) AS n_vectors
FROM review_embedding e JOIN review r USING (review_id)
GROUP BY r.business_id
WITH NO DATA;
CREATE UNIQUE INDEX IF NOT EXISTS mv_business_embedding_pk ON mv_business_embedding (business_id);
