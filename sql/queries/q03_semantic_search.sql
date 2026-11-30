-- Q3  Semantic search over reviews (vector similarity, cosine distance <=>)
-- NL: "Which restaurants do reviewers describe like :query_text ?"
-- Step 1 (CTE nn): the :k_reviews review vectors closest to the query vector.
-- Step 2: group them per restaurant; score = sum of similarities (1 - distance);
--         a correlated subquery picks each restaurant's best-matching review.
WITH nn AS (
    SELECT e.review_id, e.embedding <=> %(qvec)s AS dist
    FROM review_embedding e
    ORDER BY e.embedding <=> %(qvec)s
    LIMIT %(k_reviews)s
)
SELECT b.business_id, b.name, b.yelp_stars, b.price_range,
       count(*)                            AS matching_reviews,
       round(sum(1 - nn.dist)::numeric, 3) AS score,
       (SELECT left(r2.review_text, 160)
          FROM nn n2 JOIN review r2 ON r2.review_id = n2.review_id
         WHERE r2.business_id = b.business_id
         ORDER BY n2.dist LIMIT 1)         AS best_snippet
FROM nn
JOIN review r   ON r.review_id   = nn.review_id
JOIN business b ON b.business_id = r.business_id
GROUP BY b.business_id, b.name, b.yelp_stars, b.price_range
ORDER BY score DESC
LIMIT 10;
