-- Q10 Data-quality / consistency monitor (each row = one invariant; 0 = healthy)
-- NL: "Check that the derived data is consistent with the base data."
SELECT 'stats_mismatch' AS check_name, count(*) AS violations
FROM business b
LEFT JOIN business_review_stats s ON s.business_id = b.business_id
LEFT JOIN (SELECT business_id, count(*) AS n, sum(stars) AS sm
           FROM review GROUP BY business_id) a ON a.business_id = b.business_id
WHERE s.business_id IS NULL                       -- stats row missing
   OR s.n_reviews <> coalesce(a.n, 0)             -- count differs from a recount
   OR s.sum_stars <> coalesce(a.sm, 0)
UNION ALL
SELECT 'reviews_missing_embedding', count(*) FROM reviews_missing_embedding
UNION ALL
SELECT 'restaurants_without_hours', count(*) FROM business b
WHERE NOT EXISTS (SELECT 1 FROM business_hours h WHERE h.business_id = b.business_id)
UNION ALL
SELECT 'restaurants_without_reviews', count(*) FROM business b
WHERE NOT EXISTS (SELECT 1 FROM review r WHERE r.business_id = b.business_id)
UNION ALL
SELECT 'yelp_vs_local_rating_gap_gt_1', count(*) FROM business b JOIN business_review_stats s USING (business_id)
WHERE s.n_reviews >= 10 AND abs(b.yelp_stars - s.avg_stars) > 1;
