-- Q9  "More like this" recommendation candidates (vector centroids)
-- NL: "Find 10 open restaurants whose reviews are most similar overall to
--      those of restaurant :business_id."
-- Uses materialised view mv_business_embedding (mean review vector per restaurant).
SELECT b.business_id, b.name, b.yelp_stars, b.price_range,
       round((1 - (m.centroid <=> t.centroid))::numeric, 3) AS similarity
FROM mv_business_embedding t
JOIN mv_business_embedding m ON m.business_id <> t.business_id
JOIN business b ON b.business_id = m.business_id
WHERE t.business_id = %(business_id)s AND b.is_open
ORDER BY m.centroid <=> t.centroid
LIMIT 10;
