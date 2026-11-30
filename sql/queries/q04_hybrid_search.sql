-- Q4  Hybrid search = structured filters + semantic ranking ("filter first")
-- NL: "Open :category restaurants, at most :max_price, at least :min_stars,
--      whose reviews best match :query_text."
-- Plan: (1) apply the relational filters to get the candidate reviews,
--       (2) compute the exact cosine distance only for those candidates,
--       (3) keep the k closest and aggregate per restaurant.
-- MATERIALIZED tells PostgreSQL to compute the candidates first and keep them
-- as a temporary result, so step 2 only looks at those rows. The answer is
-- exact: it never loses rows the way "vector index first, filter afterwards"
-- can (E5).
WITH candidates AS MATERIALIZED (
    SELECT r.review_id, r.business_id, r.review_text
    FROM review r
    JOIN business b           ON b.business_id = r.business_id
    JOIN business_category bc ON bc.business_id = b.business_id
    JOIN category c           ON c.category_id = bc.category_id
    WHERE c.name = %(category)s AND b.is_open
      AND b.price_range <= %(max_price)s AND b.yelp_stars >= %(min_stars)s
),
hits AS (
    SELECT cd.business_id, cd.review_text, e.embedding <=> %(qvec)s AS dist
    FROM candidates cd
    JOIN review_embedding e ON e.review_id = cd.review_id
    ORDER BY dist
    LIMIT %(k_reviews)s
)
SELECT b.business_id, b.name, b.yelp_stars, b.price_range,
       count(*) AS matching_reviews, round(sum(1 - h.dist)::numeric, 3) AS score,
       (SELECT left(h2.review_text, 160) FROM hits h2
         WHERE h2.business_id = b.business_id ORDER BY h2.dist LIMIT 1) AS best_snippet
FROM hits h JOIN business b ON b.business_id = h.business_id
GROUP BY b.business_id, b.name, b.yelp_stars, b.price_range
ORDER BY score DESC
LIMIT 10;
