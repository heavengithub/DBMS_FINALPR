-- Q8  Declining restaurants (aggregation with CASE + GROUP BY / HAVING)
-- NL: "Open restaurants whose reviews in the last :months months of the data
--      average at least :drop stars below their earlier reviews
--      (at least 5 reviews in each period)."
WITH horizon AS (
    SELECT max(review_date) - make_interval(months => %(months)s) AS cutoff FROM review
),
split AS (
    SELECT r.business_id,
           avg(CASE WHEN r.review_date <  h.cutoff THEN r.stars END) AS before_avg,
           avg(CASE WHEN r.review_date >= h.cutoff THEN r.stars END) AS recent_avg,
           sum(CASE WHEN r.review_date <  h.cutoff THEN 1 ELSE 0 END) AS before_n,
           sum(CASE WHEN r.review_date >= h.cutoff THEN 1 ELSE 0 END) AS recent_n
    FROM review r CROSS JOIN horizon h
    GROUP BY r.business_id
    HAVING sum(CASE WHEN r.review_date <  h.cutoff THEN 1 ELSE 0 END) >= 5
       AND sum(CASE WHEN r.review_date >= h.cutoff THEN 1 ELSE 0 END) >= 5
)
SELECT b.business_id, b.name, round(s.before_avg, 2) AS before_avg,
       round(s.recent_avg, 2) AS recent_avg, s.recent_n
FROM split s JOIN business b ON b.business_id = s.business_id
WHERE b.is_open AND s.recent_avg <= s.before_avg - %(drop)s
ORDER BY s.recent_avg - s.before_avg
LIMIT 20;
