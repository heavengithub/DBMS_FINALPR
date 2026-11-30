-- Q7  Hidden gems (CTEs + correlated subquery for "top 3 per group")
-- NL: "Per cuisine, the (up to) 3 best open restaurants with a local average
--      >= :min_avg (at least :min_reviews reviews) that have FEWER reviews than
--      the average restaurant of that cuisine, i.e. great but under-discovered."
WITH rated AS (
    SELECT c.name AS cuisine, b.business_id, b.name, s.avg_stars, s.n_reviews
    FROM business b
    JOIN business_review_stats s ON s.business_id = b.business_id
    JOIN business_category bc    ON bc.business_id = b.business_id
    JOIN category c              ON c.category_id = bc.category_id
    WHERE b.is_open AND c.name <> 'Restaurants'
),
cuisine_avg AS (
    SELECT cuisine, avg(n_reviews) AS avg_reviews
    FROM rated GROUP BY cuisine
),
gems AS (
    SELECT r.*, round(ca.avg_reviews, 1) AS cuisine_avg_reviews
    FROM rated r JOIN cuisine_avg ca ON ca.cuisine = r.cuisine
    WHERE r.avg_stars >= %(min_avg)s AND r.n_reviews >= %(min_reviews)s
      AND r.n_reviews < ca.avg_reviews
)
SELECT g.cuisine, g.name, g.avg_stars, g.n_reviews, g.cuisine_avg_reviews
FROM gems g
WHERE (SELECT count(*) FROM gems g2                       -- fewer than 3 gems of the same
        WHERE g2.cuisine = g.cuisine                      -- cuisine rank above this one
          AND (g2.avg_stars > g.avg_stars
               OR (g2.avg_stars = g.avg_stars AND g2.n_reviews > g.n_reviews))) < 3
ORDER BY g.cuisine, g.avg_stars DESC, g.n_reviews DESC;
